import numpy as np
import pandas as pd
from src.tabular import little_mcar, impute_benchmark, make_preprocessor, TopFeatures
from src.text import clean, token_metrics, collision, drop_stop

def test_mcar():
    r=np.random.default_rng(42); x=r.normal(size=(200,3)); x[r.random(x.shape)<.15]=np.nan
    res=little_mcar(pd.DataFrame(x)); assert res['df']>0 and 0<=res['p_value']<=1

def test_impute():
    r=np.random.default_rng(1); x=pd.DataFrame(r.normal(size=(70,3))); x.iloc[::9,0]=np.nan
    a=impute_benchmark(x.iloc[:50],x.iloc[50:]);assert len(a)==7 and np.isfinite(a.RMSE_raw).all()

def test_encoding_unknown():
    x=pd.DataFrame({'a':[1.,2.,np.nan,4.],'b':['x','y','x','y']}); p=make_preprocessor(x).fit(x)
    assert np.isfinite(p.transform(pd.DataFrame({'a':[2.],'b':['unknown']}))).all()

def test_text():
    assert clean('HELLO <b>world</b> https://a.io @abc #test 123!')=='hello world'
    assert 'not' in drop_stop('it is not good')
    assert token_metrics([['a','b']],[['a','c']])==(2,.5,2.)
    assert collision({'dogs','dog','cat'},lambda s:s.rstrip('s'))==2/3
