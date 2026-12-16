from __future__ import annotations
import pandas as pd, numpy as np
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    x=df.copy(); x.columns=[str(c).strip().casefold() for c in x.columns]; audit=[]
    x['saledate']=pd.to_datetime(x['saledate'],format='mixed',utc=True,errors='coerce')
    bad=x['saledate'].isna() | (pd.to_numeric(x['sellingprice'],errors='coerce')<=0)
    audit.append({'reason':'invalid_date_or_price','count':int(bad.sum())}); x=x.loc[~bad].copy()
    x['sale_day']=x['saledate'].dt.floor('D'); x['year']=pd.to_numeric(x['year'],errors='coerce'); x['odometer']=pd.to_numeric(x['odometer'],errors='coerce')
    x.loc[x['odometer']<0,'odometer']=np.nan; x['condition']=pd.to_numeric(x.get('condition'),errors='coerce')
    x.loc[(x['condition']<0)|(x['condition']>50),'condition']=np.nan
    for c in ['make','model','state','trim','body','transmission','color','interior']:
        if c not in x: x[c]='__UNKNOWN__'
        x[c]=x[c].fillna('__UNKNOWN__').astype(str).str.strip().str.casefold()
    x['sellingprice']=pd.to_numeric(x['sellingprice']); return x.reset_index(drop=True),pd.DataFrame(audit)
