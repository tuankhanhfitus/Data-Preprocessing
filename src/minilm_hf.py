"""Hugging Face AutoModel + attention-mask mean pooling for MiniLM."""
import numpy as np

class MiniLMEncoder:
    def __init__(self, revision=None, batch_size=32):
        import torch
        from transformers import AutoModel, AutoTokenizer
        repo="sentence-transformers/all-MiniLM-L6-v2"
        self.tok=AutoTokenizer.from_pretrained(repo,revision=revision)
        self.model=AutoModel.from_pretrained(repo,revision=revision).cpu().eval()
        self.batch_size=batch_size
        self.max_length=256
        self.torch=torch

    def encode_long(self,docs):
        torch=self.torch
        max_tokens=self.max_length-self.tok.num_special_tokens_to_add(pair=False)
        chunks=[];owners=[]
        for i,doc in enumerate(docs):
            ids=self.tok.encode(doc,add_special_tokens=False,truncation=False,verbose=False)
            for start in range(0,max(1,len(ids)),max_tokens):
                chunks.append(self.tok.prepare_for_model(ids[start:start+max_tokens],
                    add_special_tokens=True,return_attention_mask=True,truncation=False))
                owners.append(i)
        totals=np.zeros((len(docs),self.model.config.hidden_size),dtype=np.float32)
        counts=np.zeros(len(docs),dtype=np.int64)
        with torch.inference_mode():
            for start in range(0,len(chunks),self.batch_size):
                batch=self.tok.pad(chunks[start:start+self.batch_size],padding=True,return_tensors="pt")
                hidden=self.model(**batch).last_hidden_state
                mask=batch["attention_mask"].unsqueeze(-1)
                pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
                pooled=torch.nn.functional.normalize(pooled,p=2,dim=1).numpy()
                idx=owners[start:start+len(pooled)]
                np.add.at(totals,idx,pooled);np.add.at(counts,idx,1)
        totals/=np.maximum(counts[:,None],1)
        return totals/np.maximum(np.linalg.norm(totals,axis=1,keepdims=True),1e-12)
