from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
def ridge_model():
    num=['age','odometer','log1p_odometer','mileage_per_year','condition','sale_month','sale_year','activity_share','log_group_volume','log_state_volume','history_available']; cat=['make','model','make_model','trim','body','transmission','state','color','interior']
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler(with_mean=False))]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='__UNKNOWN__')),('oh',OneHotEncoder(handle_unknown='ignore',min_frequency=1))]),cat)],sparse_threshold=1.0)
    return Pipeline([('pre',pre),('model',Ridge(alpha=10,solver='lsqr'))])
