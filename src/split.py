from __future__ import annotations
import pandas as pd
def chronological_split(df:pd.DataFrame)->pd.DataFrame:
    days=sorted(df.sale_day.dropna().unique()); n=len(days)
    if n<3: raise ValueError('at least three sale days required')
    a=days[max(0,int(n*.6)-1)]; b=days[max(1,int(n*.8)-1)]; out=df[['row_id','sale_day']].copy(); out['split']=out.sale_day.map(lambda d:'train' if d<=a else 'validation' if d<=b else 'test'); return out
