import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from home_credit.preprocessing import RowFeatures, FoldPreprocessor, build_pipeline


def applicants():
    return pd.DataFrame({
        'SK_ID_CURR':[1,2,3,4], 'AMT_INCOME_TOTAL':[100.,0.,200.,300.],
        'AMT_CREDIT':[200.,30.,400.,500.], 'AMT_ANNUITY':[10.,10.,20.,25.],
        'DAYS_BIRTH':[-7305.]*4, 'DAYS_EMPLOYED':[365243.,-365.25,-730.5,-1095.75],
        'DAYS_ID_PUBLISH':[-365.25]*4, 'CNT_FAM_MEMBERS':[1.,0.,2.,3.],
        'CNT_CHILDREN':[0,0,1,2], 'EXT_SOURCE_1':[.1,np.nan,.3,.4],
        'EXT_SOURCE_2':[.3,np.nan,.5,.6], 'EXT_SOURCE_3':[.5,np.nan,.7,.8],
        'CODE_GENDER':['F','XNA','M','F'], 'ORGANIZATION_TYPE':['A','B','C','D'],
        'EMPTY':[np.nan]*4})


def test_sentinel_zero_denominators_and_all_missing_scores():
    raw = applicants()
    out = RowFeatures().fit_transform(raw)
    assert out.loc[0,'DAYS_EMPLOYED_ANOM'] == 1
    assert np.isnan(out.loc[0,'EMPLOYMENT_YEARS'])
    assert out.loc[0,'AGE_YEARS'] == 20.
    assert out.loc[0,'CREDIT_INCOME_RATIO'] == 2.
    assert np.isnan(out.loc[1,'CREDIT_INCOME_RATIO'])
    assert np.isnan(out.loc[1,'EXT_SCORE_MEAN'])
    assert out.loc[1,'EXT_SCORE_COUNT'] == 0
    assert out.loc[1,'CODE_GENDER'] == 'Unknown'
    assert 'SK_ID_CURR' not in out
    assert raw.loc[0,'DAYS_EMPLOYED'] == 365243.


def test_preprocessing_fits_only_training_and_handles_unseen_categories():
    train = RowFeatures().fit_transform(applicants())
    pre = FoldPreprocessor(high_cardinality=2).fit(train)
    before = pre.upper_.copy()
    held = train.iloc[:1].copy()
    held['AMT_INCOME_TOTAL'] = 1e12
    held['ORGANIZATION_TYPE'] = 'never_seen'
    out = pre.transform(held)
    assert np.isfinite(out.toarray() if hasattr(out,'toarray') else out).all()
    assert pre.upper_.equals(before)
    assert before['AMT_INCOME_TOTAL'] < 301
    assert 'EMPTY' not in pre.kept_columns_
    assert any('MISS__EMPTY' in name for name in pre.get_feature_names_out())
    assert pre.frequency_.maps_['ORGANIZATION_TYPE'].get('never_seen',0) == 0


def test_real_classifier_pipeline_infers_on_missing_and_unseen_inputs():
    x = pd.concat([applicants()]*10, ignore_index=True)
    y = np.tile([0,1,0,1],10)
    pipe = build_pipeline(LogisticRegression(C=1,solver='liblinear'))
    pipe.fit(x,y)
    held = applicants().iloc[:2].copy()
    held['CODE_GENDER'] = 'new'
    p = pipe.predict_proba(held)[:,1]
    assert p.shape == (2,)
    assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
