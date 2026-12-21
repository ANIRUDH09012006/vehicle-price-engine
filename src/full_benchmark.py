"""CPU bounded full chronological auction benchmark."""
import argparse, gc, hashlib, json, platform, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from .clean import clean
from .features import add_features, make_history_features
from .split import chronological_split

from .pricing_bundle import BASE, CATS, HISTORY, History, PricingBundle, encode_features, error_slices

def score(y, p):
    return dict(mae=float(mean_absolute_error(y,p)), rmse=float(mean_squared_error(y,p)**.5),
                r2=float(r2_score(y,p)), mape_pct=float(100*mean_absolute_percentage_error(y,p)))

def fit_encoder(train):
    return OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                          min_frequency=10, max_categories=128, dtype=np.float32).fit(train[CATS])


def encode(train, other, cols):
    encoder = fit_encoder(train)
    return encode_features(train, encoder, cols), [
        encode_features(frame, encoder, cols) for frame in other
    ]

def light(leaves):
    return LGBMRegressor(n_estimators=120, learning_rate=.12, num_leaves=leaves, max_bin=63,
                         random_state=42,n_jobs=1,verbosity=-1,force_col_wise=True)

def run(source, dest, bundle=None):
    start=time.perf_counter()
    with source.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    raw=pd.read_csv(source,usecols=lambda c: c not in {'vin','seller','mmr'})
    n_raw=len(raw); x,_=clean(raw); del raw
    x=x.loc[x.sellingprice.notna() & np.isfinite(x.sellingprice)].reset_index(drop=True)
    x['row_id']=np.arange(len(x)); x=add_features(x)
    hist=make_history_features(x)
    for c in HISTORY: x[c]=hist[c].to_numpy(dtype=np.float32)
    del hist
    split=chronological_split(x).split
    x=x[['sale_day','sellingprice',*BASE,*CATS,*HISTORY]]
    tr=x.loc[split.eq('train')]; va=x.loc[split.eq('validation')]; te=x.loc[split.eq('test')]
    meta={'source_sha256':sha,'raw_rows':n_raw,'retained_rows':len(x),'train_rows':len(tr),
          'validation_rows':len(va),'test_rows':len(te),'threads':1,'platform':platform.platform(),
          'ranges':{label:[str(z.sale_day.min()),str(z.sale_day.max())] for label,z in [('train',tr),('validation',va),('test',te)]},
          'results':{},'cv':{}}
    days=np.sort(tr.sale_day.unique())
    for leaves in (15,31):
        folds=[]
        for l,r in ((.50,.70),(.70,.90)):
            a,b = days[int(len(days)*l)],days[int(len(days)*r)]
            ta=tr.loc[tr.sale_day.lt(a)]; tb=tr.loc[tr.sale_day.ge(a)&tr.sale_day.lt(b)]
            A,[B]=encode(ta,[tb],BASE+HISTORY)
            m=light(leaves).fit(A,ta.sellingprice,categorical_feature=list(range(len(BASE+HISTORY),A.shape[1])))
            folds.append({'train_records':len(ta),'validation_records':len(tb),'mae':score(tb.sellingprice,m.predict(B))['mae']})
        meta['cv'][str(leaves)]=folds
    best=min(meta['cv'],key=lambda k: np.mean([s['mae'] for s in meta['cv'][k]]))
    meta['selected_lightgbm_num_leaves']=int(best)
    y=te.sellingprice
    meta['results']['median']=score(y,np.full(len(y),tr.sellingprice.median()))
    def save():
        meta['elapsed_s']=time.perf_counter()-start
        meta['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        dest.write_text(json.dumps(meta,indent=2)+'\n')
    save()
    for tag,cols in [('with_history',BASE+HISTORY),('without_history',BASE)]:
        encoder = fit_encoder(tr)
        a, b = (encode_features(frame, encoder, cols) for frame in (tr, te))
        cats=list(range(len(cols),a.shape[1]))
        for label,model in [('lightgbm',light(int(best))),('catboost',CatBoostRegressor(iterations=100,depth=6,learning_rate=.22,thread_count=1,random_seed=42,verbose=False,allow_writing_files=False)),('ridge_bounded_codes',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=20)))]:
            started=time.perf_counter()
            if label=='lightgbm': model.fit(a,tr.sellingprice,categorical_feature=cats)
            else: model.fit(a,tr.sellingprice)
            training=time.perf_counter()-started; started=time.perf_counter()
            p=model.predict(b); prediction=time.perf_counter()-started
            k=label+'_'+tag; meta['results'][k]=score(y,p)
            meta['results'][k].update(train_s=training,batch_prediction_s=prediction,
              mae_reduction_vs_median_pct=100*(1-meta['results'][k]['mae']/meta['results']['median']['mae']))
            if k == 'lightgbm_with_history':
                meta['holdout_error_slices'] = error_slices(te, y, p)
            if bundle is not None and k == 'lightgbm_with_history':
                history = History.from_sales(x)
                PricingBundle(encoder, model, history, sha, tr.sale_day.max().date()).save(bundle)
            save(); del model;gc.collect()
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bundle', type=Path, help='Optional trusted local model bundle path')
    a=p.parse_args(); print(json.dumps(run(a.source,a.out,a.bundle),indent=2))
