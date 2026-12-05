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


from src.common import date_holdout, date_values, temporal_folds
from src.tabular import mask_observed, temporal_target_encode, classifier, feature_cv


def dated_frame(n=24):
    dates=pd.date_range('2020-01-01',periods=n).repeat(3)
    idx=pd.MultiIndex.from_arrays([dates,np.arange(len(dates))],names=['date','row'])
    return pd.DataFrame({'x':np.arange(len(dates),dtype=float),'cat':['a','b','a']*n},index=idx)


def test_temporal_split_gap_and_groups():
    x=dated_frame();dates=date_values(x)
    for a,b in [date_holdout(x),*temporal_folds(x)]:
        assert dates[a].max()+pd.Timedelta(days=1)<dates[b].min()
        assert set(dates[a]).isdisjoint(dates[b])
        for d in dates[b].unique():
            assert np.sum(dates[b]==d)==np.sum(dates==d)


def test_mask_observed_reproducible():
    x=np.arange(100,dtype=float).reshape(20,5);x[0,0]=np.nan
    a,coords=mask_observed(x);b,other=mask_observed(x)
    assert len(coords)==10 and np.array_equal(coords,other)
    assert np.array_equal(a,b,equal_nan=True)
    assert np.isfinite(x[tuple(coords.T)]).all() and np.isnan(a).sum()==11


def test_target_encoding_no_future_labels():
    x=dated_frame();cat=x[['cat']];y=np.arange(len(x))%2
    tr,te=date_holdout(x);a=cat.iloc[tr];b=cat.iloc[te]
    first,_=temporal_target_encode(a,y[tr],b)
    altered=y[tr].copy();altered[15:]=1-altered[15:]
    second,_=temporal_target_encode(a,altered,b)
    # Days 1 through 5 precede all changed labels.
    assert np.allclose(first[:15],second[:15]); assert np.allclose(first[:6],.5)


def test_preprocessing_does_not_fit_test():
    x=dated_frame();a,b=date_holdout(x);y=np.arange(len(x))%2
    model=classifier(x).fit(x.iloc[a],y[a])
    scaler=model.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
    before=scaler.mean_.copy();test=x.iloc[b].copy();test['x']=1e8;test['cat']='unseen'
    assert np.isfinite(model.predict_proba(test)).all()
    assert np.allclose(before,scaler.mean_) and np.allclose(before,x.iloc[a].x.mean())


def test_selector_baseline_cv():
    x=dated_frame();y=np.arange(len(x))%2
    cv=feature_cv(x,y,methods=('MI',),ks=(1,))
    assert set(cv.method)=={'all','MI'} and np.isfinite(cv.F1_mean).all()


def test_selector_transform_shape():
    rng=np.random.default_rng(3);x=rng.normal(size=(80,5));y=(x[:,0]>0).astype(int)
    selector=TopFeatures('MI',2,5).fit(x,y)
    assert selector.transform(x).shape==(80,2) and len(set(selector.indices_))==2


def test_token_unknown_and_negation():
    assert token_metrics([['known']],[['known','unknown']])==(1,.5,2.)
    assert drop_stop('never not no')=='never not no'
