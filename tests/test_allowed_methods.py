import numpy as np
import pandas as pd
from collections import Counter
from src.allowed_methods import BinaryEncoder, fuzzy_neighbors, umap_embedding, plot_word_cloud
from src.word2vec_torch import train_skipgram

def test_binary_encoder_train_only():
    x=pd.DataFrame({"site":["a","b","c","d","e"]})
    enc=BinaryEncoder().fit(x)
    tr=enc.transform(x)
    assert tr.shape==(5,3) and len(tr.drop_duplicates())==5
    assert (enc.transform(pd.DataFrame({"site":["unknown"]})).to_numpy()==0).all()
    assert set(tr.to_numpy().ravel())=={0,1}

def test_fuzzy_graph():
    x=np.random.default_rng(1).normal(size=(30,4))
    p=fuzzy_neighbors(x,5)
    assert p.shape==(30,30) and p.nnz>0
    assert np.allclose(p.toarray(),p.toarray().T)
    assert np.allclose(p.diagonal(),0)
    assert np.min(p.data)>0 and np.max(p.data)<=1+1e-12

def test_umap_small():
    x=np.random.default_rng(1).normal(size=(24,4))
    y=umap_embedding(x,n_neighbors=5,epochs=3)
    assert y.shape==(24,2) and np.isfinite(y).all() and y.std()>0

def test_word_cloud():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plot_word_cloud(Counter({"apple":20,"banana":10,"pear":5,"kiwi":2}))
    fig.canvas.draw()
    assert set(t.get_text() for t in ax.texts)=={"apple","banana","pear","kiwi"}
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in ax.texts]
    assert not any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:])
    plt.close(fig)

def test_skipgram_train():
    docs=[["good","movie","fun","movie"],["bad","movie","dull","movie"]]*8
    vocab,vec,loss=train_skipgram(docs,size=8,min_count=1,epochs=2,max_pairs=100,batch_size=32)
    assert vec.shape==(len(vocab),8) and np.isfinite(vec).all()
    assert len(loss)==2 and np.isfinite(loss).all()
    assert "unknown" not in vocab
