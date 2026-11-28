"""Weighted merge-reduce streaming summary, inspired by StreamKM++.

Each occupied binary level represents 2**level observations. Compress a
pair of summaries with weighted k-means++ and aggregate their weights.
This is a practical quantization comparator, not a certified epsilon-coreset
or the original StreamKM++ coreset tree. Representative IDs can retire.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans
from .utils import vector

@dataclass
class Block:
    centers:np.ndarray
    weights:np.ndarray
    ids:np.ndarray
    def nbytes(self):return 128+self.centers.nbytes+self.weights.nbytes+self.ids.nbytes

class MergeReduce:
    MODES=("merge_reduce_coreset",)
    def __init__(self,mode="merge_reduce_coreset",capacity=16,max_levels=24,seed=42,
                 max_state_bytes=268435456,max_iter=20):
        if mode not in self.MODES or min(capacity,max_levels,max_iter)<1 or max_levels>60 or max_state_bytes<128 or seed<0:
            raise ValueError("Invalid merge-reduce configuration")
        self.params=dict(mode=mode,capacity=capacity,max_levels=max_levels,seed=seed,max_state_bytes=max_state_bytes,max_iter=max_iter)
        self.levels={};self.time=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return [int(k) for _,b in sorted(self.levels.items()) for k in b.ids]
    def nbytes(self):return 128+sum(b.nbytes() for b in self.levels.values())
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        # Reserve the maximum persistent binary-level summary before any mutation.
        p=self.params
        if 128+p["max_levels"]*(128+p["capacity"]*(8*len(x)+16))>p["max_state_bytes"]:
            raise MemoryError("Configured coreset capacity exceeds numeric budget")
        return x
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.levels:return {"id":None,"new":True,"score":None,"probabilities":None}
        score,k=min((float(np.dot(x-z,x-z)),int(k)) for b in self.levels.values() for z,k in zip(b.centers,b.ids))
        return {"id":k,"new":False,"score":score,"probabilities":None}
    def _compress(self,a,b,level,incoming):
        x=np.concatenate([a.centers,b.centers]);w=np.r_[a.weights,b.weights];ids=np.r_[a.ids,b.ids]
        p=self.params
        if len(x)<=p["capacity"]:return Block(x,w,ids),incoming,[]
        # Duplicate points can yield fewer occupied clusters; do not invent mass.
        k=min(p["capacity"],len(np.unique(x,axis=0)))
        seed=int(np.random.SeedSequence([p["seed"],self.time,level]).generate_state(1)[0])
        labels=KMeans(k,n_init=1,max_iter=p["max_iter"],random_state=seed).fit(x,sample_weight=w).labels_
        centers=[];weights=[];survivors=[];retired=[]
        for j in np.unique(labels):
            mask=np.flatnonzero(labels==j);mass=w[mask].sum()
            survivor=min(mask,key=lambda i:(-w[i],ids[i]))
            representative=int(ids[survivor])
            centers.append(np.average(x[mask],axis=0,weights=w[mask]));weights.append(mass);survivors.append(representative)
            retired.extend(int(ids[i]) for i in mask if i!=survivor)
            if incoming in ids[mask]:incoming=representative
        return Block(np.stack(centers),np.array(weights),np.array(survivors,dtype=np.int64)),incoming,retired
    def observe(self,x,assignment=None):
        x=self.prepare(x)
        if self.time>=2**self.params["max_levels"]-1:raise MemoryError("Binary levels exhausted")
        # Transactional carry: old blocks are never modified by compression.
        levels=dict(self.levels);incoming=self.time;retired=[]
        b=Block(x[None,:].copy(),np.ones(1),np.array([incoming],dtype=np.int64));level=0
        while level in levels:
            b,incoming,removed=self._compress(levels.pop(level),b,level,incoming)
            retired.extend(removed);level+=1
        levels[level]=b
        self.levels=levels;self.time+=1;self.dimension=len(x)
        assert self.nbytes()<=self.params["max_state_bytes"]
        return {"kind":"coreset_update","id":incoming,"retired":retired,"level":level,"represented_mass":float(sum(b.weights.sum() for b in levels.values()))}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "levels":[{"level":j,"centers":b.centers.tolist(),"weights":b.weights.tolist(),"ids":b.ids.tolist()} for j,b in sorted(self.levels.items())]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.levels={v["level"]:Block(np.array(v["centers"]),np.array(v["weights"]),np.array(v["ids"],dtype=np.int64)) for v in s["levels"]}
        if m.nbytes()>m.params["max_state_bytes"] or not np.isclose(sum(b.weights.sum() for b in m.levels.values()),m.time):
            raise ValueError("Invalid coreset checkpoint")
        return m
