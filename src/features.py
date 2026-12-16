from __future__ import annotations
import numpy as np, pandas as pd
def add_features(df: pd.DataFrame)->pd.DataFrame:
    x=df.copy(); x['age']=(x['sale_day'].dt.year-x['year']).clip(lower=0); x['log1p_odometer']=np.log1p(x['odometer'].clip(lower=0)); x['mileage_per_year']=x['odometer']/x['age'].clip(lower=1); x['make_model']=x['make']+'::'+x['model']; x['sale_month']=x['sale_day'].dt.month; x['sale_year']=x['sale_day'].dt.year; return x
def make_history_features(df: pd.DataFrame, days:int=30)->pd.DataFrame:
    x=df.sort_values('sale_day'); rows=[]
    for _,r in x.iterrows():
        lo=r.sale_day-pd.Timedelta(days=days); prior=x[(x.sale_day<r.sale_day)&(x.sale_day>=lo)]
        group=(prior.make==r.make)&(prior.model==r.model)&(prior.state==r.state); state=prior.state==r.state
        gc=int(group.sum()); sc=int(state.sum()); rows.append({'row_id':r.row_id,'log_group_volume':float(np.log1p(gc)),'log_state_volume':float(np.log1p(sc)),'activity_share':float(gc/sc) if sc else 0.0,'history_available':int(sc>0)})
    return pd.DataFrame(rows)
