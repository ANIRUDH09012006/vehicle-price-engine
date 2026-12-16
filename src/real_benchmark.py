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
def run(source:Path,out:Path,train_limit:int=50_000):
    started=time.perf_counter(); out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(source); cleaned,audit=clean(raw); cleaned['row_id']=np.arange(len(cleaned)); x=add_features(cleaned); h=make_history_features(x); x=x.drop(columns=[c for c in h.columns if c in x and c!='row_id'],errors='ignore').merge(h,on='row_id',how='left'); splits=chronological_split(x); x=x.merge(splits[['row_id','split']],on='row_id'); cols=NUM+CAT
    full_train=x[x.split=='train'].sort_values('sale_day'); train=full_train.iloc[:train_limit]; validation=x[x.split=='validation']; test=x[x.split=='test']; y=test.sellingprice
    baseline=np.repeat(train.sellingprice.median(),len(test)); baseline_metrics=metrics(y,baseline)
    results={'median_baseline':baseline_metrics}; rows=[{'model':'median_baseline','feature_set':'all','train_records':len(train),**baseline_metrics,'mae_reduction_pct_vs_median':0.0}]
    (out/'benchmark_results.csv').write_text(pd.DataFrame(rows).to_csv(index=False),encoding='utf-8')
    nohist=[c for c in cols if c not in {'activity_share','log_group_volume','log_state_volume','history_available'}]
    for feature_set,features in [('with_history',cols),('without_history',nohist)]:
        for name,factory in [('ridge',ridge_model),('random_forest',random_forest_model),('xgboost',xgboost_model)]:
            model=factory(include_history=(feature_set=='with_history')); model.fit(train[features],train.sellingprice); score=metrics(y,model.predict(test[features])); key=f'{name}_{feature_set}'; results[key]=score; rows.append({'model':name,'feature_set':feature_set,'train_records':len(train),**score,'mae_reduction_pct_vs_median':100*(baseline_metrics['mae']-score['mae'])/baseline_metrics['mae']}); pd.DataFrame(rows).to_csv(out/'benchmark_results.csv',index=False); (out/f'{key}.json').write_text(json.dumps(rows[-1],indent=2))
    payload={'mode':'public_data_subset','source':source.name,'raw_records':len(raw),'processed_records':len(x),'input_features':len(CAT)+len(NUM),'engineered_features':len(set(x.columns)-set(raw.columns)),'full_chronological_train_records':len(full_train),'model_train_records':len(train),'validation_records':len(validation),'test_records':len(test),'train_limit':train_limit,'date_min':str(x.sale_day.min()),'date_max':str(x.sale_day.max()),'models':results,'percentage_mae_reduction_vs_median':{k:100*(baseline_metrics['mae']-v['mae'])/baseline_metrics['mae'] for k,v in results.items() if k!='median_baseline'},'elapsed_seconds':time.perf_counter()-started,'threads':1}; (out/'metrics.json').write_text(json.dumps(payload,indent=2)); (out/'audit.csv').write_text(audit.to_csv(index=False)); return payload
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--train-limit',type=int,default=50_000); a=p.parse_args(); print(json.dumps(run(a.source,a.out,a.train_limit),indent=2))
