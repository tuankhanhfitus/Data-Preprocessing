"""Skip-gram with negative sampling, implemented using PyTorch."""
from collections import Counter
import numpy as np
import torch

def train_skipgram(documents, size=100, window=5, min_count=3,
                   epochs=5, max_pairs=400000, seed=42, batch_size=2048):
    counts=Counter(w for doc in documents for w in doc)
    vocab={w:i for i,w in enumerate(sorted(w for w,c in counts.items() if c>=min_count))}
    if len(vocab)<2:
        raise ValueError("Word2Vec needs at least two vocabulary entries")
    ids=[]; owners=[]
    for j,doc in enumerate(documents):
        seq=[vocab[w] for w in doc if w in vocab]
        ids.extend(seq); owners.extend([j]*len(seq))
    ids=np.asarray(ids,dtype=np.int64)
    owners=np.asarray(owners,dtype=np.int64)
    weights=np.zeros(len(vocab),dtype=np.float32)
    for word,i in vocab.items(): weights[i]=counts[word]**.75
    weights=torch.from_numpy(weights/weights.sum())
    rng=np.random.default_rng(seed)
    generator=torch.Generator().manual_seed(seed)
    # fork_rng keeps unrelated PyTorch experiments' random state unchanged.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        center=torch.nn.Embedding(len(vocab),size,sparse=True)
        context=torch.nn.Embedding(len(vocab),size,sparse=True)
        torch.nn.init.uniform_(center.weight,-.5/size,.5/size)
        torch.nn.init.zeros_(context.weight)
    opt=torch.optim.SparseAdam(list(center.parameters())+list(context.parameters()),lr=.01)
    history=[]
    for _ in range(epochs):
        total=0.; seen=0
        # Uniform random center + signed offset. Reject crossing document boundaries.
        n_pairs=min(max_pairs,max(len(ids)*2,1))
        left=n_pairs
        while left:
            take=min(batch_size,left); left-=take
            i=rng.integers(0,len(ids),size=take)
            offsets=rng.integers(1,window+1,size=take)*rng.choice([-1,1],size=take)
            j=i+offsets
            ok=(j>=0)&(j<len(ids)); i=i[ok];j=j[ok]
            ok=owners[i]==owners[j];i=i[ok];j=j[ok]
            if not len(i):continue
            a=torch.as_tensor(ids[i]);b=torch.as_tensor(ids[j])
            neg=torch.multinomial(weights,len(i)*5,replacement=True,generator=generator).reshape(-1,5)
            v=center(a);pos=(v*context(b)).sum(-1)
            ns=(v[:,None]*context(neg)).sum(-1)
            loss=-(torch.nn.functional.logsigmoid(pos)+torch.nn.functional.logsigmoid(-ns).sum(-1)).mean()
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(i);seen+=len(i)
        if not seen:raise ValueError("No within-document context pairs")
        history.append(total/seen)
    return vocab,center.weight.detach().numpy().copy(),history
