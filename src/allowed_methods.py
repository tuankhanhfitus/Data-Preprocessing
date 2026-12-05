"""Course implementations: binary encoding, word cloud and UMAP-style embedding."""
import numpy as np
import pandas as pd

class BinaryEncoder:
    """Train-only categorical codebook, with zero reserved for unseen values."""
    def fit(self, X):
        self.columns_ = list(X.columns)
        self.maps_ = {}
        self.bits_ = {}
        for col in self.columns_:
            vals = sorted(X[col].fillna("__MISSING__").astype(str).unique())
            self.maps_[col] = {v:i+1 for i,v in enumerate(vals)}
            self.bits_[col] = max(1, len(vals).bit_length())
        return self

    def transform(self, X):
        out = {}
        for col in self.columns_:
            code = X[col].fillna("__MISSING__").astype(str).map(self.maps_[col]).fillna(0).to_numpy(dtype=np.int64)
            for j in range(self.bits_[col]):
                out[f"{col}_bit{j}"] = (code >> j) & 1
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def plot_word_cloud(counts, title="", max_words=50, seed=42):
    """Frequency-sized horizontal text with deterministic collision checking."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11,4))
    fig.subplots_adjust(left=.02,right=.98,bottom=.04,top=.88)
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    ax.set_title(title)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    occupied = []
    items = counts.most_common(max_words)
    if not items:
        return fig, ax
    rng = np.random.default_rng(seed)
    theta = np.arange(500)*2.399963229728653
    rad = np.sqrt(np.arange(500)/499)
    positions = np.c_[.5+.48*rad*np.cos(theta), .5+.46*rad*np.sin(theta)]
    for word, count in items:
        size = 9+42*np.sqrt(count/items[0][1])
        color = plt.get_cmap("tab20")(int(rng.integers(20)))
        placed = False
        for shrink in (1.,.8,.65,.5):
            for x,y in positions:
                text = ax.text(x,y,word,fontsize=max(6,size*shrink),color=color,
                               ha="center",va="center",transform=ax.transAxes)
                box = text.get_window_extent(renderer).expanded(1.06,1.12)
                inside = (box.x0>=bounds.x0 and box.x1<=bounds.x1 and
                          box.y0>=bounds.y0 and box.y1<=bounds.y1)
                if inside and not any(box.overlaps(b) for b in occupied):
                    occupied.append(box)
                    placed = True
                    break
                text.remove()
            if placed:
                break
    return fig, ax


def fuzzy_neighbors(X, n_neighbors=15):
    """UMAP local connectivity and symmetric fuzzy union of directed edges."""
    from sklearn.neighbors import NearestNeighbors
    from scipy.sparse import coo_matrix
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n < 3:
        raise ValueError("UMAP requires at least three observations")
    k = min(max(2,n_neighbors),n-1)
    dist, idx = NearestNeighbors(n_neighbors=k).fit(X).kneighbors()
    weights = np.empty_like(dist)
    target = np.log2(k)
    for i,d in enumerate(dist):
        positive = d[d>0]
        rho = positive.min() if len(positive) else 0.
        delta = np.maximum(d-rho,0)
        lo,hi = 0.,max(1.,d.max())
        for _ in range(30):
            if np.exp(-delta/hi).sum()>=target: break
            hi*=2
        for _ in range(48):
            mid=(lo+hi)/2
            if np.exp(-delta/max(mid,1e-12)).sum()>target: hi=mid
            else: lo=mid
        weights[i]=np.exp(-delta/max((lo+hi)/2,1e-12))
    p=coo_matrix((weights.ravel(),(np.repeat(np.arange(n),k),idx.ravel())),shape=(n,n)).tocsr()
    p=p+p.T-p.multiply(p.T)
    p.setdiag(0);p.eliminate_zeros()
    return p


def umap_embedding(X, n_neighbors=15, min_dist=.1, epochs=150, seed=42):
    """Educational UMAP: fuzzy graph + sampled low-dimensional cross entropy.

    Uses Adam mini-batches instead of the reference package's edge scheduler/SGD.
    It is an approximate implementation, not bitwise equivalent to umap-learn.
    """
    import torch
    from scipy.optimize import curve_fit
    from scipy.sparse import triu
    from sklearn.manifold import SpectralEmbedding
    X=np.asarray(X,dtype=float)
    n=len(X)
    graph=fuzzy_neighbors(X,n_neighbors)
    edges=triu(graph,k=1).tocoo()
    if not len(edges.data): raise ValueError("Empty neighbor graph")
    rng=np.random.default_rng(seed)
    # Fit the UMAP low-dimensional membership curve.
    grid=np.linspace(0,3,300)
    target=np.exp(-np.maximum(grid-min_dist,0))
    (a,b),_=curve_fit(lambda x,a,b:1/(1+a*x**(2*b)),grid,target,
                      p0=(1.,1.),bounds=(1e-5,np.inf),maxfev=10000)
    try:
        init=SpectralEmbedding(n_components=2,affinity="precomputed",random_state=seed).fit_transform(graph)
        init=init/max(float(init.std()),1e-8)*2
    except (ValueError,RuntimeError):
        init=rng.normal(0,.1,(n,2))
    init=init+rng.normal(0,.0001,init.shape)
    y=torch.nn.Parameter(torch.tensor(init,dtype=torch.float32))
    opt=torch.optim.Adam([y],lr=.05)
    p=edges.data/edges.data.sum()
    batch=min(512,max(32,n))
    # Sample attractive edges by membership strength and random negative endpoints.
    for epoch in range(epochs):
        for _ in range(max(1,int(np.ceil(n/batch)))):
            sel=rng.choice(len(p),size=batch,replace=True,p=p)
            i=torch.as_tensor(edges.row[sel],dtype=torch.long)
            j=torch.as_tensor(edges.col[sel],dtype=torch.long)
            neg=torch.as_tensor(rng.integers(0,n,size=(batch,5)),dtype=torch.long)
            neg=torch.where(neg==i[:,None],(neg+1)%n,neg)
            d=(y[i]-y[j]).square().sum(-1).clamp_min(1e-5)
            dn=(y[i,None]-y[neg]).square().sum(-1).clamp_min(1e-5)
            q=(1+a*d.pow(b)).reciprocal().clamp(1e-6,1-1e-6)
            qn=(1+a*dn.pow(b)).reciprocal().clamp(1e-6,1-1e-6)
            loss=-q.log().mean()-(1-qn).log().mean()*5
            opt.zero_grad();loss.backward();opt.step()
    result=y.detach().numpy()
    return result-result.mean(axis=0)
