import pandas as pd
from src.clean import clean
from src.features import add_features,make_history_features
def test_clean_and_history():
    raw=pd.DataFrame({'year':[2020,2020,2020],'make':['A']*3,'model':['M']*3,'state':['x']*3,'odometer':[100,200,300],'condition':[30,30,30],'sellingprice':[1000,1100,1200],'saledate':['2020-01-01','2020-01-02','2020-02-01']})
    x,_=clean(raw); x['row_id']=range(3); x=add_features(x); h=make_history_features(x)
    assert h.iloc[0].log_state_volume==0 and h.iloc[1].log_state_volume>0
