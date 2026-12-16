from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
def ridge_model(include_history:bool=True):
    num=['age','odometer','log1p_odometer','mileage_per_year','condition','sale_month','sale_year'] + (['activity_share','log_group_volume','log_state_volume','history_available'] if include_history else []); cat=['make','model','make_model','trim','body','transmission','state','color','interior']
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler(with_mean=False))]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='__UNKNOWN__')),('oh',OneHotEncoder(handle_unknown='ignore',min_frequency=50))]),cat)],sparse_threshold=1.0)
    return Pipeline([('pre',pre),('model',Ridge(alpha=10,solver='lsqr'))])

def _with_estimator(estimator,include_history:bool=True):
    num=['age','odometer','log1p_odometer','mileage_per_year','condition','sale_month','sale_year'] + (['activity_share','log_group_volume','log_state_volume','history_available'] if include_history else []); cat=['make','model','make_model','trim','body','transmission','state','color','interior']
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler(with_mean=False))]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='__UNKNOWN__')),('oh',OneHotEncoder(handle_unknown='ignore',min_frequency=50))]),cat)],sparse_threshold=1.0)
    return Pipeline([('pre',pre),('model',estimator)])

def random_forest_model(include_history:bool=True):
    return _with_estimator(RandomForestRegressor(n_estimators=100,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=1),include_history)

def xgboost_model(include_history:bool=True):
    return _with_estimator(XGBRegressor(n_estimators=100,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,objective='reg:squarederror',random_state=42,n_jobs=1),include_history)
