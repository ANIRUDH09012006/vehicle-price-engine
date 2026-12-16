from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from .clean import clean
from .features import add_features,make_history_features
from .evaluate import metrics
from .models import ridge_model, random_forest_model, xgboost_model
def fixture(out:Path)->Path:
    rng=np.random.default_rng(42); n=60; days=pd.date_range('2020-01-01',periods=n,freq='D',tz='UTC'); raw=pd.DataFrame({'year':2020,'make':rng.choice(['a','b'],n),'model':'m','state':'x','odometer':rng.integers(1000,50000,n),'condition':rng.integers(20,40,n),'sellingprice':rng.integers(5000,20000,n),'saledate':days.astype(str)})
    x,_=clean(raw); x['row_id']=range(len(x)); x=add_features(x); x=x.join(make_history_features(x).set_index('row_id'),on='row_id',rsuffix='_h'); split=x['sale_day'].map(lambda d:'train' if d<days[36] else 'validation' if d<days[48] else 'test'); nums=['age','odometer','log1p_odometer','mileage_per_year','condition','sale_month','sale_year','activity_share','log_group_volume','log_state_volume','history_available']; cats=nums+['make','model','make_model','trim','body','transmission','state','color','interior']; out.mkdir(parents=True,exist_ok=True); results={}
    for name, model in [('ridge',ridge_model()),('random_forest',random_forest_model()),('xgboost',xgboost_model())]:
        model.fit(x.loc[split=='train',cats],x.loc[split=='train','sellingprice']); pred=model.predict(x.loc[split=='test',cats]); results[name]=metrics(x.loc[split=='test','sellingprice'],pred)
    payload={'mode':'fixture','rows':len(x),'test_metrics':results}; (out/'metrics.json').write_text(json.dumps(payload,indent=2)); (out/'report.md').write_text('# Vehicle price fixture report\n\nMeasured chronological model comparison.\n'); return out
def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['fixture']); p.add_argument('--out',type=Path,default=Path('outputs/runs/fixture')); a=p.parse_args(); print(fixture(a.out))
if __name__=='__main__': main()
