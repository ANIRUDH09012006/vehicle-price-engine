from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from .clean import clean
from .features import add_features,make_history_features
from .split import chronological_split
from .evaluate import metrics
from .models import ridge_model,random_forest_model,xgboost_model

NUM=['age','odometer','log1p_odometer','mileage_per_year','condition','sale_month','sale_year','activity_share','log_group_volume','log_state_volume','history_available']
CAT=['make','model','make_model','trim','body','transmission','state','color','interior']
def run(source:Path,out:Path):
    started=time.perf_counter(); raw=pd.read_csv(source); cleaned,audit=clean(raw); cleaned['row_id']=np.arange(len(cleaned)); x=add_features(cleaned); h=make_history_features(x); x=x.drop(columns=[c for c in h.columns if c in x and c!='row_id'],errors='ignore').merge(h,on='row_id',how='left'); splits=chronological_split(x); x=x.merge(splits[['row_id','split']],on='row_id'); cols=NUM+CAT; results={}
    train=x.split=='train'; test=x.split=='test'; y=x.loc[test,'sellingprice']; baseline=np.repeat(x.loc[train,'sellingprice'].median(),test.sum()); results['median_baseline']=metrics(y,baseline)
    for name,factory in [('ridge',ridge_model),('random_forest',random_forest_model),('xgboost',xgboost_model)]:
        model=factory(); model.fit(x.loc[train,cols],x.loc[train,'sellingprice']); results[name]=metrics(y,model.predict(x.loc[test,cols]))
    nohist=[c for c in cols if c not in {'activity_share','log_group_volume','log_state_volume','history_available'}]; model=ridge_model(); model.fit(x.loc[train,nohist],x.loc[train,'sellingprice']); results['ridge_without_history']=metrics(y,model.predict(x.loc[test,nohist]))
    baseline_mae=results['median_baseline']['mae']; payload={'mode':'public_data','source':source.name,'raw_records':len(raw),'processed_records':len(x),'input_features':len(CAT)+len(NUM),'engineered_features':len(set(x.columns)-set(raw.columns)),'train_records':int(train.sum()),'validation_records':int((x.split=='validation').sum()),'test_records':int(test.sum()),'date_min':str(x.sale_day.min()),'date_max':str(x.sale_day.max()),'models':results,'percentage_mae_reduction_vs_median':{k:100*(baseline_mae-v['mae'])/baseline_mae for k,v in results.items() if k!='median_baseline'},'elapsed_seconds':time.perf_counter()-started}; out.mkdir(parents=True,exist_ok=True); (out/'metrics.json').write_text(json.dumps(payload,indent=2)); pd.DataFrame([{'model':k,**v,'mae_reduction_pct_vs_median':None if k=='median_baseline' else 100*(baseline_mae-v['mae'])/baseline_mae} for k,v in results.items()]).to_csv(out/'benchmark_results.csv',index=False); (out/'audit.csv').write_text(audit.to_csv(index=False)); return payload
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); print(json.dumps(run(a.source,a.out),indent=2))
