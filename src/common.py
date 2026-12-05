"""Shared reproducible data loading and result storage."""
from pathlib import Path
import os, json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SMOKE = os.getenv('DP_SMOKE') == '1'
RAW = ROOT/'data'/'raw'; OUT = ROOT/'data'/('smoke' if SMOKE else 'processed')
RAW.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
# Expensive algorithms operate on fixed, documented subsets, never on test folds when fitting.
TAB_N = 300 if SMOKE else 12000
OUT_N = 200 if SMOKE else 5000
TEXT_N = 100 if SMOKE else 10000
VIZ_N = 80 if SMOKE else 1200

def sample(df, n, seed=SEED):
    return df.sample(min(n,len(df)), random_state=seed).sort_index()

def save_table(name, df):
    display(df)
    path = OUT / f'{name}.csv'
    df.to_csv(path,index=False)
    return df

def note(text):
    display(Markdown(text))

def source_revision(key):
    lock = ROOT / 'source_revisions.json'
    if not lock.exists():
        return None
    return json.loads(lock.read_text(encoding='utf-8'))[key]['revision']


def weather():
    if SMOKE:
        rng=np.random.default_rng(SEED); n=600
        d=pd.DataFrame({f'x{i}':rng.normal(size=n) for i in range(12)})
        d['x1']=d.x0+.05*rng.normal(size=n); d['x2']=rng.lognormal(size=n)
        d.loc[rng.choice(n,80,False),'x3']=np.nan
        d['Location']=['site'+str(i%30) for i in range(n)]
        d['WindGustDir']=rng.choice(['N','S','E','W'],n); d['RainToday']=rng.choice(['Yes','No'],n)
        d['Date']=pd.date_range('2010-01-01',periods=n); d['RainTomorrow']=np.where(d.x0+rng.normal(size=n)>0.8,'Yes','No')
        return d
    path=RAW/'weatherAUS.csv'
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path=hf_hub_download('AiiN-aini/weatherAUS','weatherAUS.csv',repo_type='dataset',revision=source_revision('weather'))
    df=pd.read_csv(path); df['Date']=pd.to_datetime(df['Date'],errors='raise')
    assert len(df)>=10000 and df.shape[1]>=11 and df.isna().mean().max()>=.05
    assert df.select_dtypes('number').shape[1] and df.select_dtypes(include=['object','category']).shape[1]
    return df

def date_values(X):
    """The unique row identity includes the date; the date is never a feature."""
    return pd.DatetimeIndex(X.index.get_level_values('date'))


def date_holdout(X, fraction=.8, gap_days=1):
    dates = date_values(X)
    unique = dates.unique().sort_values()
    cutoff = unique[int(fraction * len(unique))]
    return np.flatnonzero(dates < cutoff - pd.Timedelta(days=gap_days)), np.flatnonzero(dates >= cutoff)


def temporal_folds(X, n_splits=5, gap_days=1):
    from sklearn.model_selection import TimeSeriesSplit
    dates = date_values(X)
    unique = dates.unique().sort_values()
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(unique):
        validation_dates = unique[va]
        train_dates = unique[tr]
        train_dates = train_dates[train_dates < validation_dates[0] - pd.Timedelta(days=gap_days)]
        a = np.flatnonzero(dates.isin(train_dates))
        b = np.flatnonzero(dates.isin(validation_dates))
        if not len(a) or not len(b):
            raise ValueError('Empty temporal fold; use a longer time range')
        yield a, b


def tabular_split():
    d = weather().dropna(subset=['RainTomorrow']).sort_values('Date', kind='stable').reset_index(drop=True)
    d.index = pd.MultiIndex.from_arrays([pd.to_datetime(d.Date), d.index], names=['date', 'row'])
    y = d.RainTomorrow.map({'No': 0, 'Yes': 1}).astype(int)
    X = d.drop(columns=['Date', 'RainTomorrow'])
    a, b = date_holdout(X)
    return X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]


def imdb():
    if SMOKE:
        rng=np.random.default_rng(SEED)
        def make(n):
            y=np.arange(n)%2; texts=[]
            for i in range(n):
                vocab=['great','wonderful','moving','fun'] if y[i] else ['bad','boring','dull','awful']
                texts.append('This is not a '+ ' '.join(rng.choice(vocab,6))+' movie. <br /> The acting was interesting! '+str(i))
            return pd.DataFrame({'text':texts,'label':y})
        return make(200),make(100)
    from datasets import load_dataset
    ds=load_dataset('stanfordnlp/imdb',revision=source_revision('imdb'))
    train,test=ds['train'].to_pandas(),ds['test'].to_pandas()
    assert len(train)+len(test)>=10000 and train.label.nunique()>=2
    return train,test

def text_split():
    train,test=imdb()
    return sample(train,TEXT_N), sample(test, min(TEXT_N,5000))
