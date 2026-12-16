from __future__ import annotations
import numpy as np, pandas as pd
def add_features(df: pd.DataFrame)->pd.DataFrame:
    x=df.copy(); x['age']=(x['sale_day'].dt.year-x['year']).clip(lower=0); x['log1p_odometer']=np.log1p(x['odometer'].clip(lower=0)); x['mileage_per_year']=x['odometer']/x['age'].clip(lower=1); x['make_model']=x['make']+'::'+x['model']; x['sale_month']=x['sale_day'].dt.month; x['sale_year']=x['sale_day'].dt.year; return x
def make_history_features(df: pd.DataFrame, days:int=30)->pd.DataFrame:
    """Compute strictly prior 30-day activity without quadratic row scans."""
    x=df[['row_id','sale_day','make','model','state']].copy()
    def prior_counts(keys):
        out=np.zeros(len(x),dtype=np.int64); limit=np.timedelta64(days,'D')
        for _,idx in x.groupby(keys,sort=False,dropna=False).groups.items():
            idx=np.asarray(list(idx)); order=idx[np.argsort(x.loc[idx,'sale_day'].to_numpy())]
            times=x.loc[order,'sale_day'].to_numpy(dtype='datetime64[ns]')
            left=np.searchsorted(times,times-limit,side='left'); right=np.searchsorted(times,times,side='left')
            out[order]=right-left
        return out
    x['group_count']=prior_counts(['make','model','state'])
    x['state_count']=prior_counts(['state'])
    x['log_group_volume']=np.log1p(x.group_count); x['log_state_volume']=np.log1p(x.state_count)
    x['activity_share']=np.divide(x.group_count,x.state_count,out=np.zeros(len(x)),where=x.state_count.to_numpy()!=0)
    x['history_available']=(x.state_count>0).astype(int)
    return x[['row_id','log_group_volume','log_state_volume','activity_share','history_available']]
