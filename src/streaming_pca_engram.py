"""Causal low-rank incremental SVD with consistently reprojected raw banks.

A rank-one centered-scatter update is appended to the retained SVD factors.
Truncating singular directions loses discarded scatter information explicitly.
All representative scores use the same current basis; no stale latent state.
"""
import numpy as np
from .utils import vector
from .adaptive_encoder import RawBank

class StreamingPCAEngram:
    MODES=("streaming_pca_engram",)
    def __init__(self,mode="streaming_pca_engram",rank=8,penalty=.5,exemplars=5,
                 exemplar_weight=.15,residual_weight=.1,max_dimension=8192,
                 max_state_bytes=268435456,max_work_bytes=67108864,max_components=None,seed=42):
        if (mode not in self.MODES or not isinstance(rank,int) or rank<1 or
            min(exemplars,max_dimension,max_state_bytes,max_work_bytes)<1 or not np.isfinite([penalty,exemplar_weight,residual_weight]).all()
            or penalty<0 or not 0<=exemplar_weight<=1 or not 0<=residual_weight<=1
            or max_components is not None and max_components<1):raise ValueError("Invalid streaming PCA configuration")
        self.params=dict(mode=mode,rank=rank,penalty=penalty,exemplars=exemplars,exemplar_weight=exemplar_weight,
                         residual_weight=residual_weight,max_dimension=max_dimension,max_state_bytes=max_state_bytes,
                         max_work_bytes=max_work_bytes,max_components=max_components,seed=seed)
        self.components=[];self.dimension=None;self.time=0;self.rejected=0
        self.mean=None;self.basis=None;self.singular=None;self.discarded_scatter=0.
    def nbytes(self):
        return 256+sum(c.nbytes() for c in self.components)+(0 if self.mean is None else self.mean.nbytes+self.basis.nbytes+self.singular.nbytes)
    def prepare(self,x):
        x=vector(x);p=self.params;d=len(x);r=p["rank"]
        if r>d or d>p["max_dimension"] or self.dimension not in (None,d):raise ValueError("PCA dimension/rank mismatch")
        if 256+8*(d+r*d+r)>p["max_state_bytes"]:raise MemoryError("PCA state exceeds cap")
        if 8*12*(r+1)*d+8*8*(r+1)**2>p["max_work_bytes"]:raise MemoryError("PCA SVD workspace estimate exceeds cap")
        return x
    def distances(self,delta):
        q=np.sum((delta@self.basis.T)**2,axis=-1);full=np.sum(delta**2,axis=-1)
        return q+self.params["residual_weight"]*np.maximum(0.,full-q)
    def _score(self,x,c):
        from scipy.spatial.distance import cdist
        e=c.examples;w=self.params["residual_weight"]
        if 8*(3*len(e)**2+2*e.size)>self.params["max_work_bytes"]:raise MemoryError("Representative score workspace cap")
        z=e@self.basis.T;d=cdist(z,z,"sqeuclidean")
        if w:d+=w*np.maximum(0.,cdist(e,e,"sqeuclidean")-d)
        j=int(np.argmin(d.sum(0)))
        q=self.distances(e-x);w=self.params["exemplar_weight"]
        return float((1-w)*q[j]+w*q.min())
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components:return dict(id=None,new=True,score=None,probabilities=None)
        score,c=min(((self._score(x,c),c) for c in self.components),key=lambda a:(a[0],a[1].id))
        new=bool(allow_new and score>self.params["penalty"])
        return dict(id=None if new else c.id,new=new,score=score,probabilities=None)
    def _update_basis(self,x):
        r=self.params["rank"]
        if self.mean is None:
            self.mean=x.copy();self.basis=np.eye(r,len(x));self.singular=np.zeros(r)
            return
        n=self.time;delta=x-self.mean
        row=np.sqrt(n/(n+1.))*delta
        B=np.vstack([self.singular[:,None]*self.basis,row])
        _,s,V=np.linalg.svd(B,full_matrices=False)
        # Canonical signs aid reproducibility; projected distances are sign-invariant.
        V=V[:r].copy()
        for v in V:
            if v[np.argmax(np.abs(v))]<0:v*=-1
        self.discarded_scatter+=float(np.sum(s[r:]**2))
        self.basis=V;self.singular=s[:r].copy();self.mean+=delta/(n+1.)
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;a=self.predict(x) if assignment is None else assignment
        # Reserve basis memory even on the first observation.
        reserve=0 if self.mean is not None else 8*(len(x)*(p["rank"]+1)+p["rank"])
        current=self.nbytes()+reserve
        if a["new"]:
            cap=p["max_components"];c=RawBank(len(self.components),1,x[None,:].copy(),self.time+1)
            if (cap is not None and len(self.components)>=cap) or current+c.nbytes()>p["max_state_bytes"]:
                self.rejected+=1;kind="capacity_reject";j=None
            else:self.components.append(c);kind="birth";j=c.id
        else:
            c=self.components[a["id"]];bank=c.examples
            if len(bank)<p["exemplars"] and current+x.nbytes<=p["max_state_bytes"]:
                c.examples=np.vstack([bank,x])
            else:
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],c.id,c.n]))
                k=int(rng.integers(c.n+1))
                if k<len(bank):c.examples=bank.copy();c.examples[k]=x
            c.n+=1;c.last_seen=self.time+1;kind="reinforce";j=c.id
        self._update_basis(x);self.time+=1;self.dimension=len(x)
        assert self.nbytes()<=p["max_state_bytes"]
        return dict(kind=kind,id=j,retained_scatter=float(np.sum(self.singular**2)),
                    discarded_scatter=self.discarded_scatter)
    def snapshot(self):
        return dict(params=self.params,time=self.time,dimension=self.dimension,rejected=self.rejected,
                    mean=None if self.mean is None else self.mean.tolist(),
                    basis=None if self.basis is None else self.basis.tolist(),
                    singular=None if self.singular is None else self.singular.tolist(),discarded_scatter=self.discarded_scatter,
                    components=[dict(id=c.id,n=c.n,last_seen=c.last_seen,examples=c.examples.tolist()) for c in self.components])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","discarded_scatter"):setattr(m,k,s[k])
        for k in ("mean","basis","singular"):setattr(m,k,None if s[k] is None else np.asarray(s[k],float))
        m.components=[RawBank(c["id"],c["n"],np.asarray(c["examples"],float),c["last_seen"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("PCA checkpoint exceeds cap")
        if m.basis is not None and (m.basis.shape!=(m.params["rank"],m.dimension) or not np.allclose(m.basis@m.basis.T,np.eye(m.params["rank"]),atol=1e-8)):
            raise ValueError("Invalid PCA checkpoint basis")
        return m
