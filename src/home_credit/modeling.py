"""Full-development five-fold experiments and validation-locked evaluation."""
from pathlib import Path
import gc
import hashlib
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from .data import SEED, file_hash
from .preprocessing import RowFeatures, FoldPreprocessor, build_pipeline
from .evaluation import select_threshold, score_predictions, load_checkpoint


def candidate_models(smoke=False):
    trees,iterations = (8,15) if smoke else (60,160)
    common = dict(solver='lbfgs',max_iter=1500,tol=1e-4,random_state=SEED)
    candidates = [('OLS diagnostic','ols',LinearRegression(tol=1e-5)),
                  ('Logistic weak','logistic_weak',LogisticRegression(C=1e6,**common))]
    for c in ([.01] if smoke else [.01,1.]):
        for weight in ([None] if smoke else [None,'balanced']):
            candidates.append(('Logistic L2',f'l2_{c}_{weight}',LogisticRegression(C=c,class_weight=weight,**common)))
    for c in ([.01] if smoke else [.01,.1]):
        candidates.append(('Logistic L1',f'l1_{c}',LogisticRegression(C=c,penalty='l1',solver='liblinear',max_iter=1500,random_state=SEED)))
    for depth,weight in ([(4,None)] if smoke else [(4,None),(8,'balanced')]):
        candidates.append(('Decision Tree',f'tree_{depth}_{weight}',DecisionTreeClassifier(max_depth=depth,min_samples_leaf=50,random_state=SEED,class_weight=weight)))
    for weight in ([None] if smoke else [None,'balanced_subsample']):
        candidates.append(('Random Forest',f'forest_{weight}',RandomForestClassifier(n_estimators=trees,max_depth=12,min_samples_leaf=25,max_features='sqrt',class_weight=weight,n_jobs=4,random_state=SEED)))
    for weight in ([None] if smoke else [None,'balanced']):
        candidates.append(('Histogram Boosting',f'boosting_{weight}',HistGradientBoostingClassifier(max_iter=iterations,max_leaf_nodes=15,min_samples_leaf=50,learning_rate=.08,l2_regularization=5,class_weight=weight,early_stopping=True,random_state=SEED)))
    return candidates


def dense_array(X):
    return np.asarray(X.toarray() if sparse.issparse(X) else X,dtype=np.float32)


def model_input(model,X):
    return dense_array(X) if isinstance(model,HistGradientBoostingClassifier) else X


def probability(model,X):
    return model.predict_proba(X)[:,1] if hasattr(model,'predict_proba') else model.predict(X)


def _fingerprint(manifest,candidates,smoke):
    sources = {name:file_hash(Path(__file__).with_name(name)) for name in ['data.py','preprocessing.py','evaluation.py','modeling.py']}
    record = {'inputs':manifest['files'],'sources':sources,'seed':SEED,'folds':5,'smoke':smoke,
              'candidates':[(group,tag,model.get_params(deep=False)) for group,tag,model in candidates]}
    serialized = json.dumps(record,sort_keys=True,default=str)
    return hashlib.sha256(serialized.encode()).hexdigest(),record


def cross_validate_models(development,work_dir,manifest,smoke=False):
    work = Path(work_dir)
    checkpoints = work/'checkpoints'
    checkpoints.mkdir(parents=True,exist_ok=True)
    candidates = candidate_models(smoke)
    fingerprint,configuration = _fingerprint(manifest,candidates,smoke)
    (work/'experiment_configuration.json').write_text(json.dumps({'fingerprint':fingerprint,**configuration},indent=2,default=str),encoding='utf8')
    y = development.TARGET.to_numpy()
    X = development.drop(columns='TARGET')
    records = []
    folds = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(train_index,valid_index) in enumerate(folds.split(X,y),1):
        pending = []
        for group,tag,estimator in candidates:
            cached = load_checkpoint(checkpoints/f'{tag}_fold{fold}.json',fingerprint)
            if cached is not None:
                records.append(cached)
            else:
                pending.append((group,tag,estimator))
        if not pending:
            print(f'CV fold {fold}: all matching checkpoints available',flush=True)
            continue
        print(f'CV fold {fold}: preprocessing {len(train_index):,} training / {len(valid_index):,} validation rows',flush=True)
        transform = Pipeline([('features',RowFeatures()),('preprocess',FoldPreprocessor())])
        train_X = transform.fit_transform(X.iloc[train_index],y[train_index])
        valid_X = transform.transform(X.iloc[valid_index])
        for group,tag,estimator in pending:
            start = time.perf_counter()
            model = clone(estimator)
            print(f'  fitting {tag}',flush=True)
            with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=4):
                warnings.simplefilter('always')
                model.fit(model_input(model,train_X),y[train_index])
                predictions = probability(model,model_input(model,valid_X))
            row = {'fingerprint':fingerprint,'group':group,'candidate':tag,'fold':fold,
                   'train_rows':len(train_index),'validation_rows':len(valid_index),
                   'features':train_X.shape[1],'roc_auc':float(roc_auc_score(y[valid_index],predictions)),
                   'fit_seconds':time.perf_counter()-start,
                   'warnings':[f'{w.category.__name__}: {w.message}' for w in captured],
                   'iterations':np.asarray(getattr(model,'n_iter_',[])).tolist()}
            (checkpoints/f'{tag}_fold{fold}.json').write_text(json.dumps(row,indent=2),encoding='utf8')
            records.append(row)
            print(f"  {tag}: AUC={row['roc_auc']:.5f}, {row['fit_seconds']:.1f}s, warnings={len(row['warnings'])}",flush=True)
            del model
            gc.collect()
        del train_X,valid_X,transform
        gc.collect()
    scores = pd.DataFrame(records)
    summary = scores.groupby(['group','candidate'],sort=False).roc_auc.agg(cv_auc_mean='mean',cv_auc_std='std',folds='count').reset_index()
    if not (summary.folds==5).all():
        raise RuntimeError('Not all candidates completed five folds')
    selected = summary.sort_values(['cv_auc_mean','candidate'],ascending=[False,True]).groupby('group',sort=False).head(1)
    return candidates,scores,summary,selected,fingerprint


def fit_and_evaluate(parts,inference,work_dir,output_dir,manifest,smoke=False):
    work,output = Path(work_dir),Path(output_dir)
    tables = output/'tables'
    tables.mkdir(parents=True,exist_ok=True)
    (work/'models').mkdir(parents=True,exist_ok=True)
    candidates,scores,summary,selected,fingerprint = cross_validate_models(parts['development'],work,manifest,smoke)
    scores.assign(warnings=scores.warnings.map(json.dumps)).to_csv(tables/'cv_fold_scores.csv',index=False)
    summary.to_csv(tables/'cv_candidate_summary.csv',index=False)
    lookup = {tag:model for _,tag,model in candidates}
    models,validation,thresholds,final_warnings = {},{},{},{}
    development,valid,test = (parts[k] for k in ['development','validation','test'])
    for row in selected.itertuples(index=False):
        model = clone(lookup[row.candidate])
        pipe = build_pipeline(model)
        if isinstance(model,HistGradientBoostingClassifier):
            pipe.steps.insert(2,('dense',FunctionTransformer(dense_array,feature_names_out='one-to-one')))
        print(f'Final development fit: {row.group} ({row.candidate})',flush=True)
        with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=4):
            warnings.simplefilter('always')
            pipe.fit(development.drop(columns='TARGET'),development.TARGET)
            raw = probability(pipe,valid.drop(columns='TARGET'))
        p = np.clip(raw,0,1) if row.group=='OLS diagnostic' else raw
        thresholds[row.group] = select_threshold(valid.TARGET,p)
        validation[row.group] = {'roc_auc':float(roc_auc_score(valid.TARGET,raw)),
                                 'threshold':thresholds[row.group],**score_predictions(valid.TARGET,p,thresholds[row.group])}
        validation[row.group]['roc_auc'] = float(roc_auc_score(valid.TARGET,raw))
        models[row.group] = pipe
        final_warnings[row.group] = [f'{w.category.__name__}: {w.message}' for w in captured]
        joblib.dump(pipe,work/'models'/f'{row.candidate}.joblib',compress=3)
    eligible = [group for group in validation if group!='OLS diagnostic']
    winner = max(eligible,key=lambda group:validation[group]['roc_auc'])
    best_logistic = max([group for group in eligible if group.startswith('Logistic')],key=lambda group:validation[group]['roc_auc'])
    lock = {'fingerprint':fingerprint,'criterion':'maximum validation ROC-AUC, excluding OLS',
            'threshold_criterion':'maximum validation F1; ties use largest threshold',
            'winner':winner,'best_logistic':best_logistic,'validation':validation,
            'selected_candidates':selected.to_dict('records'),'test_consulted_for_selection':False}
    (output/'selection_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf8')
    print(f'Selection locked before test access: {winner}; logistic explanation: {best_logistic}',flush=True)
    leaderboard,predictions = [],{}
    for row in selected.itertuples(index=False):
        pipe = models[row.group]
        raw = probability(pipe,test.drop(columns='TARGET'))
        p = np.clip(raw,0,1) if row.group=='OLS diagnostic' else raw
        default = score_predictions(test.TARGET,p,.5)
        tuned = score_predictions(test.TARGET,p,thresholds[row.group])
        predictions[row.group] = raw
        record = {'model':row.group,'configuration':row.candidate,'cv_auc_mean':row.cv_auc_mean,'cv_auc_std':row.cv_auc_std,
                  'cv_folds':int(row.folds),'test_roc_auc':float(roc_auc_score(test.TARGET,raw)),
                  'test_average_precision':float(average_precision_score(test.TARGET,raw)),
                  'precision_050':default['precision'],'recall_050':default['recall'],'f1_050':default['f1'],
                  'threshold_tuned':thresholds[row.group],'precision_tuned':tuned['precision'],'recall_tuned':tuned['recall'],'f1_tuned':tuned['f1'],
                  'test_log_loss':default['log_loss'],'test_brier':default['brier'],
                  'validation_roc_auc':validation[row.group]['roc_auc'],
                  'probability_note':'OLS log-loss/Brier use clipping to [0,1]; AUC/AP use raw scores' if row.group=='OLS diagnostic' else 'native classifier probabilities'}
        leaderboard.append(record)
    leaderboard = pd.DataFrame(leaderboard).sort_values('validation_roc_auc',ascending=False)
    leaderboard.to_csv(tables/'leaderboard.csv',index=False)
    np.savez_compressed(work/'holdout_predictions.npz',y=test.TARGET.to_numpy(),ids=test.SK_ID_CURR.to_numpy(),
                        **{group.replace(' ','_'):p for group,p in predictions.items()})
    inference_probabilities = models[winner].predict_proba(inference)[:,1]
    pd.DataFrame({'SK_ID_CURR':inference.SK_ID_CURR,'TARGET':inference_probabilities}).to_csv(work/'inference_predictions.csv',index=False)
    (output/'model_warnings.json').write_text(json.dumps({'cv':scores[['candidate','fold','warnings']].to_dict('records'),'final_fit':final_warnings},indent=2),encoding='utf8')
    pre = models[winner].named_steps['preprocess']
    pd.DataFrame({'feature':pre.get_feature_names_out()}).to_csv(work/'transformed_feature_names.csv',index=False)
    for key,frame in parts.items():
        matrix = models[winner][:-1].transform(frame.drop(columns='TARGET'))
        sparse.save_npz(work/f'{key}_transformed.npz',sparse.csr_matrix(matrix))
        frame[['SK_ID_CURR','TARGET']].to_csv(work/f'{key}_labels.csv',index=False)
        del matrix
        gc.collect()
    from .diagnostics import create_diagnostics
    diagnostic_summary = create_diagnostics(models,parts,predictions,lock,output)
    return {'winner':winner,'best_logistic':best_logistic,'fingerprint':fingerprint,
            'leaderboard':leaderboard.to_dict('records'),'diagnostics':diagnostic_summary,
            'inference_rows':len(inference),'inference_model_training':'development only; no all-data refit',
            'selected_missingness_drops':pre.dropped_columns_,'transformed_feature_count':len(pre.get_feature_names_out()),
            'smoke':smoke,'cv_fold_records':len(scores)}
