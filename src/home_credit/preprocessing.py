"""Row-wise features and learned preprocessing fitted only on training rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted

FEATURES = {
 'CREDIT_INCOME_RATIO':'Credit / annual income; repayment burden proxy.',
 'ANNUITY_INCOME_RATIO':'Annuity / annual income; scheduled-payment burden.',
 'CREDIT_ANNUITY_RATIO':'Credit / annuity; approximate repayment-duration proxy, not a contractual term.',
 'EMPLOYMENT_AGE_RATIO':'Employment years / age; career-duration proxy.',
 'INCOME_PER_PERSON':'Income / family members; household resource proxy.',
 'CHILDREN_FAMILY_RATIO':'Children / family members; dependency proxy.',
 'EXT_SCORE_MEAN':'Mean available external credit score; preserves all-missing as unknown.',
 'EXT_SCORE_COUNT':'Count of observed external scores; coverage indicator.'}

class RowFeatures(TransformerMixin, BaseEstimator):
    def fit(self,X,y=None):
        self.feature_names_in_ = np.asarray(X.columns,dtype=object)
        return self

    def transform(self,X):
        out = X.drop(columns=['SK_ID_CURR','TARGET'],errors='ignore').copy()
        if 'DAYS_EMPLOYED' in out:
            out['DAYS_EMPLOYED_ANOM'] = (out.DAYS_EMPLOYED==365243).astype(float)
            out.loc[out.DAYS_EMPLOYED==365243,'DAYS_EMPLOYED'] = np.nan
        scales = {'DAYS_BIRTH':'AGE_YEARS','DAYS_EMPLOYED':'EMPLOYMENT_YEARS',
                  'DAYS_ID_PUBLISH':'ID_PUBLISH_YEARS','DAYS_REGISTRATION':'REGISTRATION_YEARS',
                  'DAYS_LAST_PHONE_CHANGE':'PHONE_CHANGE_YEARS'}
        for old,new in scales.items():
            if old in out:
                out[new] = -out[old]/365.25
                out = out.drop(columns=old)
        for col in out.select_dtypes(include=['object','string','category']).columns:
            out[col] = out[col].astype(object).replace('XNA','Unknown')
        ratios = {'CREDIT_INCOME_RATIO':('AMT_CREDIT','AMT_INCOME_TOTAL'),
                  'ANNUITY_INCOME_RATIO':('AMT_ANNUITY','AMT_INCOME_TOTAL'),
                  'CREDIT_ANNUITY_RATIO':('AMT_CREDIT','AMT_ANNUITY'),
                  'EMPLOYMENT_AGE_RATIO':('EMPLOYMENT_YEARS','AGE_YEARS'),
                  'INCOME_PER_PERSON':('AMT_INCOME_TOTAL','CNT_FAM_MEMBERS'),
                  'CHILDREN_FAMILY_RATIO':('CNT_CHILDREN','CNT_FAM_MEMBERS')}
        for new,(a,b) in ratios.items():
            if a in out and b in out:
                out[new] = out[a]/out[b].where(out[b]>0)
        scores = [c for c in ['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3'] if c in out]
        if scores:
            out['EXT_SCORE_MEAN'] = out[scores].mean(axis=1)
            out['EXT_SCORE_COUNT'] = out[scores].notna().sum(axis=1).astype(float)
        return out.replace([np.inf,-np.inf],np.nan)

class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self,X,y=None):
        self.feature_names_in_ = np.asarray(X.columns,dtype=object)
        self.maps_ = {c:X[c].fillna('Missing').astype(str).value_counts(normalize=True).to_dict() for c in X}
        return self
    def transform(self,X):
        return np.column_stack([X[c].fillna('Missing').astype(str).map(self.maps_[c]).fillna(0).to_numpy() for c in self.feature_names_in_])
    def get_feature_names_out(self,input_features=None):
        return self.feature_names_in_

class FoldPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self,missing_threshold=.65,high_cardinality=10):
        self.missing_threshold = missing_threshold
        self.high_cardinality = high_cardinality

    def _prepare(self,X):
        out = X[self.kept_columns_].copy()
        for col in self.flag_columns_:
            out['MISS__'+col] = X[col].isna().astype(float)
        for col in self.continuous_columns_:
            out[col] = out[col].clip(self.lower_[col],self.upper_[col])
        for col in self.log_columns_:
            out[col] = np.log1p(out[col].clip(lower=0))
        for col in self.categorical_columns_:
            out[col] = out[col].astype(object).where(out[col].notna(),np.nan)
        return out

    def fit(self,X,y=None):
        missing = X.isna().mean()
        self.kept_columns_ = list(missing[missing<=self.missing_threshold].index)
        self.dropped_columns_ = list(missing[missing>self.missing_threshold].index)
        self.flag_columns_ = list(missing[missing>0].index)
        self.categorical_columns_ = list(X[self.kept_columns_].select_dtypes(include=['object','string','category']).columns)
        numeric = [c for c in self.kept_columns_ if c not in self.categorical_columns_]
        self.continuous_columns_ = [c for c in numeric if X[c].nunique(dropna=True)>2]
        self.lower_ = X[self.continuous_columns_].quantile(.005)
        self.upper_ = X[self.continuous_columns_].quantile(.995)
        self.log_columns_ = [c for c in self.continuous_columns_ if c.startswith('AMT_') or c=='INCOME_PER_PERSON']
        prepared = self._prepare(X)
        low = [c for c in self.categorical_columns_ if X[c].nunique()<=self.high_cardinality]
        high = [c for c in self.categorical_columns_ if c not in low]
        num = [c for c in prepared if c not in self.categorical_columns_]
        transformers = []
        if num:
            transformers.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
                                                     ('scale',RobustScaler())]),num))
        if low:
            transformers.append(('category',Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
                            ('encode',OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=True))]),low))
        if high:
            transformers.append(('frequency',FrequencyEncoder(),high))
        self.transformer_ = ColumnTransformer(transformers,sparse_threshold=1.0,verbose_feature_names_out=True)
        self.transformer_.fit(prepared,y)
        self.frequency_ = self.transformer_.named_transformers_.get('frequency',None)
        self.feature_names_in_ = np.asarray(X.columns,dtype=object)
        return self

    def transform(self,X):
        check_is_fitted(self,'transformer_')
        return self.transformer_.transform(self._prepare(X))

    def get_feature_names_out(self,input_features=None):
        check_is_fitted(self,'transformer_')
        return self.transformer_.get_feature_names_out()


def build_pipeline(estimator):
    return Pipeline([('features',RowFeatures()),('preprocess',FoldPreprocessor()),('model',estimator)])
