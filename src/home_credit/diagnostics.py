"""Plots, OLS failure diagnostics and named coefficient interpretation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tools.tools import add_constant
from threadpoolctl import threadpool_limits
from .eda import plot_style,save_figure
from .preprocessing import RowFeatures,build_pipeline


def create_diagnostics(models,parts,predictions,lock,output):
    output = Path(output)
    tables,figures = output/'tables',output/'figures'
    plot_style()
    test,development,validation = (parts[k] for k in ['test','development','validation'])
    palette = sns.color_palette('colorblind',len(predictions))
    for kind in ['roc','pr']:
        fig,ax = plt.subplots(figsize=(9,6))
        for i,(name,p) in enumerate(predictions.items()):
            x,y,_ = roc_curve(test.TARGET,p) if kind=='roc' else precision_recall_curve(test.TARGET,p)
            if kind=='pr':
                x,y = y,x
            ax.plot(x,y,label=name,lw=1.8,color=palette[i],ls='--' if name=='OLS diagnostic' else '-')
        if kind=='roc':
            ax.plot([0,1],[0,1],color='gray',ls=':',label='Chance')
            ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC curves; model choice locked on validation')
        else:
            ax.axhline(test.TARGET.mean(),color='gray',ls=':',label=f'Prevalence baseline {test.TARGET.mean():.2%}')
            ax.set(xlabel='Recall (class 1)',ylabel='Precision (class 1)',title='Held-out precision-recall curves')
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8,loc='lower right' if kind=='roc' else 'upper right')
        save_figure(fig,figures/f'combined_{kind}.png')
    fig,ax = plt.subplots(figsize=(8,6))
    for i,(name,raw) in enumerate(predictions.items()):
        if name=='OLS diagnostic':
            continue
        true,predicted = calibration_curve(test.TARGET,raw,n_bins=10,strategy='quantile')
        ax.plot(predicted,true,marker='o',ms=4,label=name,color=palette[i])
    ax.plot([0,1],[0,1],color='gray',ls='--',label='Perfect calibration')
    ax.set(xlabel='Mean predicted probability (equal-count bins)',ylabel='Observed payment-difficulty fraction',
           title='Held-out calibration; class weighting may distort raw probabilities')
    ax.legend(fontsize=8)
    save_figure(fig,figures/'calibration.png')
    winner,best_logistic = lock['winner'],lock['best_logistic']
    threshold = lock['validation'][winner]['threshold']
    chosen = predictions[winner]>=threshold
    cm = confusion_matrix(test.TARGET,chosen,labels=[0,1])
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,t in zip(axes,[.5,threshold]):
        matrix = confusion_matrix(test.TARGET,predictions[winner]>=t,labels=[0,1])
        sns.heatmap(matrix,annot=True,fmt=',d',cmap='Blues',cbar=False,ax=ax)
        ax.set(xlabel='Predicted class',ylabel='Actual class',title=f'{winner}: threshold {t:.3f}')
    save_figure(fig,figures/'confusion_matrices.png')
    coefficients = {}
    for name in ['Logistic weak','Logistic L2','Logistic L1']:
        pipe = models[name]
        names = pipe.named_steps['preprocess'].get_feature_names_out()
        beta = pipe.named_steps['model'].coef_[0]
        table = pd.DataFrame({'feature':names,'coefficient':beta,'odds_ratio':np.exp(np.clip(beta,-30,30)),
                              'zeroed':np.abs(beta)<1e-8,'exponent_clipped':np.abs(beta)>30})
        table.to_csv(tables/(name.lower().replace(' ','_')+'_coefficients.csv'),index=False)
        coefficients[name] = table
    odds = coefficients[best_logistic].sort_values('coefficient')
    odds.to_csv(tables/'winning_logistic_odds_ratios.csv',index=False)
    top = pd.concat([odds.head(10),odds.tail(10)])
    fig,ax = plt.subplots(figsize=(10,7))
    ax.barh(top.feature,top.coefficient,color=['#176B87' if v<0 else '#D45B34' for v in top.coefficient])
    ax.axvline(0,color='black',lw=.7)
    ax.set(xlabel='Log-odds coefficient (numeric units after RobustScaler)',title=f'{best_logistic}: strongest signed coefficients')
    save_figure(fig,figures/'logistic_coefficients.png')
    shrinkage = pd.DataFrame({'feature':coefficients['Logistic weak'].feature,
                             'weak_coefficient':coefficients['Logistic weak'].coefficient,
                             'l2_coefficient':coefficients['Logistic L2'].coefficient,
                             'l1_coefficient':coefficients['Logistic L1'].coefficient})
    shrinkage.to_csv(tables/'regularization_comparison.csv',index=False)
    coef_summary = {name:{'l2_norm':float(np.linalg.norm(table.coefficient)),
                          'zeroed_predictors':int(table.zeroed.sum()),'total_predictors':len(table)} for name,table in coefficients.items()}
    pipe = models[best_logistic]
    pre = pipe.named_steps['preprocess']
    refs = {}
    cat = pre.transformer_.named_transformers_.get('category')
    if cat is not None:
        encoder = cat.named_steps['encode']
        refs = {name:str(values[0]) for name,values in zip(encoder.feature_names_in_,encoder.categories_)} if hasattr(encoder,'feature_names_in_') else {
            name:str(values[0]) for name,values in zip(pre.transformer_.transformers_[1][2],encoder.categories_)}
    # OLS is evaluated as a raw continuous predictor; clipping is used only for labelled probability metrics.
    ols_validation = models['OLS diagnostic'].predict(validation.drop(columns='TARGET'))
    residual = validation.TARGET.to_numpy()-ols_validation
    lm,p_value,f_stat,f_p = het_breuschpagan(residual,add_constant(ols_validation))
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    step = max(1,len(validation)//5000)
    axes[0].scatter(ols_validation[::step],residual[::step],s=5,alpha=.2)
    axes[0].axhline(0,color='black',lw=.8)
    axes[0].set(xlabel='OLS raw predicted TARGET',ylabel='Observed minus predicted',title=f'Validation residuals (display every {step}th row)')
    axes[1].hist(ols_validation,bins=60,color='#176B87')
    axes[1].axvline(0,color='#D45B34',ls='--'); axes[1].axvline(1,color='#D45B34',ls='--')
    axes[1].set(xlabel='Raw OLS prediction',ylabel='Validation applications',title='OLS predictions are not constrained probabilities')
    save_figure(fig,figures/'ols_diagnostics.png')
    raw_columns = [c for c in ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY','DAYS_BIRTH'] if c in development]
    raw_x = development[raw_columns].copy()
    perturbed = raw_x.copy()
    position = raw_x.AMT_INCOME_TOTAL.idxmax()
    before = float(raw_x.loc[position,'AMT_INCOME_TOTAL'])
    perturbed.loc[position,'AMT_INCOME_TOTAL'] = before*100
    raw_base = make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression())
    raw_changed = make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression())
    with threadpool_limits(limits=4):
        raw_base.fit(raw_x,development.TARGET)
        raw_changed.fit(perturbed,development.TARGET)
    base_coef = raw_base[-1].coef_/raw_base[-2].scale_
    changed_coef = raw_changed[-1].coef_/raw_changed[-2].scale_
    pd.DataFrame({'feature':raw_columns,'base_raw_unit_coefficient':base_coef,'perturbed_raw_unit_coefficient':changed_coef}).to_csv(tables/'ols_outlier_sensitivity.csv',index=False)
    delta = raw_changed.predict(validation[raw_columns])-raw_base.predict(validation[raw_columns])
    ols = {'validation_below_zero':int((ols_validation<0).sum()),'validation_above_one':int((ols_validation>1).sum()),
           'test_below_zero':int((predictions['OLS diagnostic']<0).sum()),'test_above_one':int((predictions['OLS diagnostic']>1).sum()),
           'breusch_pagan_lm':float(lm),'breusch_pagan_p_value':float(p_value),
           'outlier_experiment':'Unprotected 4-variable OLS, median imputation and standard scaling; multiply one development income by 100; validation unchanged.',
           'outlier_original_income':before,'outlier_perturbed_income':before*100,
           'outlier_mean_absolute_validation_prediction_change':float(np.abs(delta).mean()),
           'outlier_max_absolute_validation_prediction_change':float(np.abs(delta).max())}
    errors = test.copy()
    errors['prediction'] = chosen.astype(int)
    errors['false_positive'] = (errors.TARGET.eq(0)&errors.prediction.eq(1)).astype(int)
    errors['false_negative'] = (errors.TARGET.eq(1)&errors.prediction.eq(0)).astype(int)
    error_rows = []
    for column in ['CODE_GENDER','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE']:
        if column not in errors:
            continue
        for value,group in errors.groupby(column,dropna=False):
            positives,negatives = int(group.TARGET.sum()),int((group.TARGET==0).sum())
            error_rows.append({'feature':column,'group':str(value),'n':len(group),'positives':positives,'negatives':negatives,
                               'false_positives':int(group.false_positive.sum()),'false_negatives':int(group.false_negative.sum()),
                               'false_positive_rate':float(group.false_positive.sum()/negatives) if negatives else None,
                               'false_negative_rate':float(group.false_negative.sum()/positives) if positives else None})
    pd.DataFrame(error_rows).to_csv(tables/'error_subgroups.csv',index=False)
    result = {'ols':ols,'regularization':coef_summary,'categorical_reference_levels':refs,
              'winning_confusion_matrix_tuned':cm.tolist(),
              'odds_ratio_units':'Numeric coefficient exp(beta) refers to one RobustScaler unit (usually one training IQR) after clipping/log transforms. Missing flags: 0 to 1; one-hot: relative to first category; frequency: one full frequency unit. Conditional association, not causation.',
              'error_analysis_caveat':'Subgroup counts and error rates are retrospective diagnostics; sparse groups and missing categories do not establish fairness. No retuning from holdout findings.'}
    (output/'diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result
