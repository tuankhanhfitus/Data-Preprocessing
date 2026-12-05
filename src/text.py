"""Text preprocessing, token statistics and reusable fold-local transforms."""
import re, html
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, silhouette_score
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from .common import SEED, SMOKE, VIZ_N

STEPS=[('lower',str.lower),('html',lambda s:re.sub(r'<[^>]+>',' ',html.unescape(s))),('url',lambda s:re.sub(r'https?://\S+|www\.\S+',' ',s)),('mention_hashtag',lambda s:re.sub(r'(?<!\w)[@#]\w+',' ',s)),('special_numbers',lambda s:re.sub(r'[^a-z\s\']|\b\d+\b',' ',s)),('whitespace',lambda s:' '.join(s.split()))]
# Negation is meaningful in sentiment analysis; retain explicit negation tokens.
STOP=set(ENGLISH_STOP_WORDS)-{'no','not','never','nor','cannot','neither','none'}
def words(s): return re.findall(r"[a-z]+(?:'[a-z]+)?",s.lower())
def clean(s):
    for _,f in STEPS:s=f(s)
    return s

def normalize_many(texts): return [clean(s) for s in texts]
def drop_stop(s): return ' '.join(w for w in words(s) if w not in STOP)
def vocabulary(tokens): return set(t for seq in tokens for t in seq)
def token_metrics(train,test):
    v=vocabulary(train); c=sum(len(t) for t in test)
    return len(v),sum(t not in v for seq in test for t in seq)/max(c,1),np.mean([len(seq) for seq in test])

def prepare_nltk():
    import nltk
    for name in ['wordnet','omw-1.4','averaged_perceptron_tagger_eng']:
        if not nltk.download(name,quiet=True): raise RuntimeError(f'Cannot download NLTK {name}')

def stemmer(name):
    from nltk.stem import PorterStemmer,SnowballStemmer,WordNetLemmatizer
    if name=='Porter':return PorterStemmer().stem
    if name=='Snowball':return SnowballStemmer('english').stem
    if name=='WordNet':
        from nltk.corpus import wordnet as wn
        from nltk import pos_tag
        lem=WordNetLemmatizer()
        def lemmatize(w):
            # Word-level mapping uses default noun POS for collision comparisons.
            return lem.lemmatize(w)
        return lemmatize
    return lambda w:w

def morph_docs(texts,name):
    from nltk import pos_tag
    from nltk.stem import WordNetLemmatizer
    if name=='WordNet':
        lem=WordNetLemmatizer(); mapping={'J':'a','V':'v','N':'n','R':'r'}
        return [' '.join(lem.lemmatize(w,mapping.get(p[0],'n')) for w,p in pos_tag(words(s))) for s in texts]
    f=stemmer(name);return [' '.join(f(w) for w in words(s)) for s in texts]

def collision(vocab, f):
    # Fraction of distinct original types belonging to a many-to-one group.
    groups=Counter(f(w) for w in vocab)
    return sum(c for c in groups.values() if c>1)/max(len(vocab),1)

def cv_text(texts,y):
    pipe=Pipeline([('tfidf',TfidfVectorizer(max_features=10000,min_df=1 if SMOKE else 2)),('model',LogisticRegression(max_iter=500))])
    return cross_val_score(pipe,texts,y,cv=StratifiedKFold(5,shuffle=True,random_state=SEED),scoring='f1_macro',error_score='raise')

class MeanWord2Vec(BaseEstimator,TransformerMixin):
    def __init__(self, size=100): self.size=size

    def fit(self,X,y=None):
        from .word2vec_torch import train_skipgram
        self.vocab_, self.vectors_, self.loss_history_ = train_skipgram(
            [words(s) for s in X], size=self.size, window=5,
            min_count=1 if SMOKE else 3, epochs=2 if SMOKE else 5,
            max_pairs=3000 if SMOKE else 400000, seed=SEED)
        return self

    def transform(self,X):
        rows=[]
        for s in X:
            ids=[self.vocab_[w] for w in words(s) if w in self.vocab_]
            rows.append(self.vectors_[ids].mean(axis=0) if ids else np.zeros(self.size))
        return np.asarray(rows,dtype=np.float32)

def representation_metrics(X,y):
    from scipy import sparse
    from sklearn.metrics.pairwise import cosine_similarity
    rng=np.random.default_rng(SEED); idx=rng.choice(len(y),min(VIZ_N,len(y)),replace=False); z=X[idx]; labels=np.asarray(y)[idx]
    sim=cosine_similarity(z); ii,jj=np.triu_indices(len(idx),1); same=labels[ii]==labels[jj]
    sparsity=1-X.count_nonzero()/(X.shape[0]*X.shape[1]) if sparse.issparse(X) else np.mean(X==0)
    silhouette=silhouette_score(z,labels,metric='cosine')
    reduced=TruncatedSVD(n_components=min(50,z.shape[1]-1,z.shape[0]-1),random_state=SEED).fit_transform(z) if sparse.issparse(z) else z
    xy=TSNE(n_components=2,perplexity=min(30,max(2,(len(idx)-1)//3)),random_state=SEED,init='pca',learning_rate='auto').fit_transform(reduced)
    return dict(dimensions=X.shape[1],sparsity=sparsity,same_cosine=sim[ii[same],jj[same]].mean(),different_cosine=sim[ii[~same],jj[~same]].mean(),silhouette=silhouette),xy,labels
