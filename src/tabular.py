"""Statistical and model utilities; all learned preprocessing is fold-local."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif, chi2, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import f1_score
from .common import SEED, SMOKE


def little_mcar(frame, max_iter=100, tol=1e-6):
    """Gaussian EM estimates of mean/covariance; Little's asymptotic chi-square test.
    Numeric variables only; ridge for numerical stability, report convergence.
    """
    x=frame.dropna(how='all').to_numpy(float)
    scale=np.nanstd(x,axis=0); keep=np.isfinite(scale)&(scale>1e-12)
    x=x[:,keep]; x=(x-np.nanmean(x,axis=0))/np.nanstd(x,axis=0)
    obs=~np.isnan(x); patterns, inv=np.unique(obs,axis=0,return_inverse=True)
    p=x.shape[1]; mu=np.nanmean(x,axis=0); filled=np.where(obs,x,mu)
    cov=np.atleast_2d(np.cov(filled,rowvar=False,bias=True))+np.eye(p)*1e-7
    groups=[(x[inv==i],np.flatnonzero(pat),np.flatnonzero(~pat)) for i,pat in enumerate(patterns)]
    converged=False
    for iteration in range(max_iter):
        s=np.zeros(p); ss=np.zeros((p,p))
        for block,o,m in groups:
            z=np.empty_like(block); z[:,o]=block[:,o]
            if len(m):
                beta=cov[np.ix_(m,o)]@np.linalg.pinv(cov[np.ix_(o,o)])
                z[:,m]=mu[m]+(z[:,o]-mu[o])@beta.T
                conditional=cov[np.ix_(m,m)]-beta@cov[np.ix_(o,m)]
                ss[np.ix_(m,m)]+=len(block)*conditional
            s+=z.sum(axis=0); ss+=z.T@z
        new_mu=s/len(x); new_cov=ss/len(x)-np.outer(new_mu,new_mu)+np.eye(p)*1e-7
        delta=max(np.max(np.abs(new_mu-mu)),np.max(np.abs(new_cov-cov)))
        mu,cov=new_mu,new_cov
        if delta<tol: converged=True; break
    statistic=0.; df=-p
    for block,o,m in groups:
        if not len(o): continue
        diff=block[:,o].mean(axis=0)-mu[o]
        statistic+=len(block)*diff@np.linalg.pinv(cov[np.ix_(o,o)])@diff; df+=len(o)
    return dict(statistic=float(statistic),df=int(df),p_value=float(stats.chi2.sf(statistic,df)) if df>0 else np.nan,converged=converged,iterations=iteration+1,patterns=len(groups),n=len(x),numeric_features=p)


def impute_benchmark(train, validation):
    """Fit on training only. Mask the same 10% of observed validation cells."""
    cols=train.columns[train.notna().any()]; train=train[cols]; validation=validation[cols]
    rng=np.random.default_rng(SEED); truth=validation.to_numpy(float); observed=np.argwhere(np.isfinite(truth))
    coords=observed[rng.choice(len(observed),max(1,round(.1*len(observed))),replace=False)]
    masked=truth.copy(); masked[tuple(coords.T)]=np.nan
    scaler=StandardScaler().fit(train); a=scaler.transform(train); b=scaler.transform(masked)
    models={s:SimpleImputer(strategy=s) for s in ['mean','median','most_frequent']}
    models.update({f'KNN-{k}':KNNImputer(n_neighbors=k) for k in [3,5,10]})
    rows=[]; actual=truth[tuple(coords.T)]; std_actual=scaler.transform(truth)[tuple(coords.T)]
    for name,model in models.items():
        z=model.fit(a).transform(b); pred=scaler.inverse_transform(z)[tuple(coords.T)]
        rows.append([name,np.sqrt(np.mean((pred-actual)**2)),np.sqrt(np.mean((z[tuple(coords.T)]-std_actual)**2))])
    # Multiple stochastic chained-equation imputations; average point estimates for RMSE.
    draws=[IterativeImputer(random_state=SEED+i,sample_posterior=True,max_iter=5 if SMOKE else 10).fit(a).transform(b) for i in range(5)]
    z=np.mean(draws,axis=0); pred=scaler.inverse_transform(z)[tuple(coords.T)]
    rows.append(['MICE (5 draws)',np.sqrt(np.mean((pred-actual)**2)),np.sqrt(np.mean((z[tuple(coords.T)]-std_actual)**2))])
    return pd.DataFrame(rows,columns=['method','RMSE_raw','RMSE_standardized']).sort_values('RMSE_standardized')


def make_preprocessor(X):
    num=X.select_dtypes('number').columns.tolist(); cat=X.columns.difference(num).tolist()
    return ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('category',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first'))]),cat)])


class TopFeatures(BaseEstimator,TransformerMixin):
    def __init__(self, method='MI', k=20, n_numeric=1): self.method=method; self.k=k; self.n_numeric=n_numeric
    def fit(self,X,y):
        X=np.asarray(X); k=min(self.k,X.shape[1]); n=self.n_numeric
        if self.method=='ANOVA+Chi2':
            # Rank within types (statistics on different scales are not directly comparable).
            a=f_classif(X[:,:n],y)[0]; b=chi2(X[:,n:],y)[0]
            scores=np.r_[stats.rankdata(np.nan_to_num(a))/max(1,len(a)),stats.rankdata(np.nan_to_num(b))/max(1,len(b))]
        elif self.method=='MI': scores=mutual_info_classif(X,y,discrete_features=np.arange(X.shape[1])>=n,random_state=SEED)
        elif self.method=='RF': scores=RandomForestClassifier(n_estimators=60,max_depth=8,random_state=SEED,n_jobs=2).fit(X,y).feature_importances_
        elif self.method=='GB': scores=GradientBoostingClassifier(n_estimators=40,max_depth=2,random_state=SEED).fit(X,y).feature_importances_
        elif self.method=='RFE':
            selector=RFE(LogisticRegression(max_iter=400),n_features_to_select=k,step=.25).fit(X,y)
            self.indices_=np.flatnonzero(selector.support_); self.scores_=-selector.ranking_; return self
        else: raise ValueError(self.method)
        self.scores_=scores; self.indices_=np.sort(np.argsort(np.nan_to_num(scores,nan=-np.inf))[-k:]); return self
    def transform(self,X): return np.asarray(X)[:,self.indices_]


def feature_cv(X,y,methods=('ANOVA+Chi2','MI','RF','GB','RFE'),ks=(10,20,40)):
    rows=[]; n=X.select_dtypes('number').shape[1]
    for method in methods:
        for k in ks:
            pipe=Pipeline([('preprocess',make_preprocessor(X)),('select',TopFeatures(method,k,n)),('model',LogisticRegression(max_iter=500))])
            score=cross_val_score(pipe,X,y,cv=TimeSeriesSplit(5),scoring='f1',error_score='raise')
            rows.append(dict(method=method,k=k,F1_mean=score.mean(),F1_std=score.std()))
    return pd.DataFrame(rows)
