"""Optional p-stable LSH candidate retrieval for Euclidean geometric Engrams.

The index is updated after each committed centroid update. Retrieval is
approximate, but all candidate scores are evaluated by the original hybrid
or centroid objective. Empty/novel shortlists fall back to full enumeration.
No Bayesian posterior is approximated by pruning its normalizer.
"""
import numpy as np
from .engrams import Engram
from .utils import vector

class ProjectionIndex:
    def __init__(self,dimension,tables=8,projections=3,width=.5,seed=42):
        if min(dimension,tables,projections)<1 or width<=0:raise ValueError("Invalid LSH")
        rng=np.random.default_rng(seed)
        self.matrix=rng.normal(size=(tables,projections,dimension))
        self.offset=rng.uniform(0,width,(tables,projections));self.width=width
        self.buckets=[{} for _ in range(tables)];self.keys={}
    @staticmethod
    def fixed_bytes(d,t,p):return 256+8*t*p*(d+1)+64*t
    @staticmethod
    def entry_bytes(t,p):return 128+t*(160+16*p)
    def nbytes(self):
        t,p,d=self.matrix.shape
        return self.fixed_bytes(d,t,p)+len(self.keys)*self.entry_bytes(t,p)
    def hash(self,x):
        z=(self.matrix@x+self.offset)/self.width
        if not np.isfinite(z).all():raise ValueError("Nonfinite hash")
        return tuple(tuple(int(q) for q in np.floor(row)) for row in z)
    def update(self,id,x):
        keys=self.hash(x)
        if id in self.keys:
            for table,key in zip(self.buckets,self.keys[id]):
                table[key].remove(id)
                if not table[key]:del table[key]
        for table,key in zip(self.buckets,keys):table.setdefault(key,set()).add(id)
        self.keys[id]=keys
    def query(self,x):
        ids=set()
        for table,key in zip(self.buckets,self.hash(x)):ids.update(table.get(key,()))
        return sorted(ids)

class IndexedEngram(Engram):
    MODES=("indexed_dp_means","indexed_hybrid")
    def __init__(self,mode="indexed_hybrid",index_tables=8,index_projections=3,index_width=.5,
                 index_seed=42,audit_every=100,**kwargs):
        if mode not in self.MODES or min(index_tables,index_projections)<1 or index_width<=0 or audit_every<0:
            raise ValueError("Invalid indexed model")
        # Use a plain Engram internally, not polymorphic mode checks.
        self.inner=Engram(mode=mode.removeprefix("indexed_"),**kwargs)
        self.params={**self.inner.params,"mode":mode,"index_tables":index_tables,"index_projections":index_projections,
                     "index_width":index_width,"index_seed":index_seed,"audit_every":audit_every}
        self.index=None;self.index_rejects=0
    @property
    def components(self):return self.inner.components
    @property
    def time(self):return self.inner.time
    @property
    def rejected(self):return self.inner.rejected+self.index_rejects
    @property
    def dimension(self):return self.inner.dimension
    def nbytes(self):return self.inner.nbytes()+(self.index.nbytes() if self.index is not None else 0)
    def _init_index(self,d):
        p=self.params;t=p["index_tables"];q=p["index_projections"]
        if self.inner.nbytes()+ProjectionIndex.fixed_bytes(d,t,q)>p["max_state_bytes"]:
            raise MemoryError("Index fixed allocation exceeds budget")
        self.index=ProjectionIndex(d,t,q,p["index_width"],p["index_seed"])
    def predict(self,x,allow_new=True):
        x=self.inner.prepare(x)
        if not self.components:return self.inner.predict(x,allow_new)
        ids=self.index.query(x);n=len(self.components);p=self.params
        if ids:
            best=min(ids,key=lambda k:(self.inner._score(x,self.components[k]),k))
            score=self.inner._score(x,self.components[best])
        else:best=None;score=None
        fallback=not ids or (allow_new and score>p["penalty"])
        if fallback:a=self.inner.predict(x,allow_new)
        else:a={"id":best,"new":False,"score":float(score),"probabilities":None}
        a["retrieved"]=len(ids);a["fallback"]=bool(fallback)
        if allow_new and p["audit_every"] and (self.time+1)%p["audit_every"]==0:
            exact=self.inner.predict(x,allow_new)
            a["audit_match"]=a["id"]==exact["id"] and a["new"]==exact["new"]
            a["audit_exact_score"]=exact["score"]
        return a
    def observe(self,x,assignment=None):
        x=self.inner.prepare(x);p=self.params
        a=self.predict(x) if assignment is None else assignment
        if self.index is None:self._init_index(len(x))
        # Reserve index metadata before calling the base learner. The base
        # sees a temporary reduced numeric budget, then its config is restored.
        index_bytes=self.index.nbytes()
        frozen=p["frozen_after"] is not None and self.time+1>p["frozen_after"]
        if a["new"] and not frozen:
            index_bytes+=ProjectionIndex.entry_bytes(p["index_tables"],p["index_projections"])
        available=p["max_state_bytes"]-index_bytes
        if available<self.inner.nbytes():
            if not a["new"] or frozen:raise MemoryError("Index state exceeds budget")
            self.inner.time+=1
            if self.inner.dimension is None:self.inner.dimension=len(x)
            self.index_rejects+=1;event={"kind":"capacity_reject","id":None}
        else:
            old=self.inner.params["max_state_bytes"];self.inner.params["max_state_bytes"]=available
            try:event=self.inner.observe(x,a)
            finally:self.inner.params["max_state_bytes"]=old
        if event["kind"] in ("birth","reinforce"):
            c=self.components[event["id"]];self.index.update(c.id,c.stats.mean)
        event.update({k:a[k] for k in ("retrieved","fallback","audit_match","audit_exact_score") if k in a})
        assert self.nbytes()<=p["max_state_bytes"]
        return event
    def snapshot(self):
        return {"params":self.params.copy(),"inner":self.inner.snapshot(),"index_rejects":self.index_rejects,
                "index_initialized":self.index is not None}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.inner=Engram.restore(s["inner"]);m.index_rejects=s["index_rejects"]
        if s["index_initialized"]:
            if m.dimension is None:raise ValueError("Missing index dimension")
            m._init_index(m.dimension)
            for c in m.components:m.index.update(c.id,c.stats.mean)
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds budget")
        return m
