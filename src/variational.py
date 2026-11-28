"""Causal finite-stick variational Gaussian mixture approximation.

Truncation is a computational capacity, not a semantic class count. Each
observation uses the previous variational posterior to compute responsibilities,
then contributes fractional sufficient statistics once. This assumed-density
online update is not the full batch mean-field ELBO coordinate optimum.
"""
import numpy as np
from scipy.special import digamma,logsumexp
from .utils import vector
from dataclasses import dataclass

@dataclass
class Factor:
    id:int
    mass:float
    mean:np.ndarray
    m2:np.ndarray
    def nbytes(self):return 128+self.mean.nbytes+self.m2.nbytes
    def add(self,x,r):
        if r<=0:return
        n=self.mass+r;delta=x-self.mean
        self.mean+=r*delta/n;self.m2+=r*delta*(x-self.mean);self.mass=n

class VariationalDP:
    MODES=("variational_dp_truncated",)
    def __init__(self,mode="variational_dp_truncated",truncation=32,alpha=1.,kappa0=1.,a0=2.,b0=1.,m0=0.,
                 max_state_bytes=268435456,activation_mass=.1,discount=0.):
        if mode not in self.MODES or truncation<2 or min(alpha,kappa0,a0,b0)<=0 or activation_mass<0 or discount!=0:
            raise ValueError("Invalid truncated DP prior; discount not supported")
        self.params=dict(mode=mode,truncation=truncation,alpha=alpha,kappa0=kappa0,a0=a0,b0=b0,m0=m0,
                         max_state_bytes=max_state_bytes,activation_mass=activation_mass,discount=discount)
        self.factors=[];self.time=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return [c for c in self.factors if c.mass>=self.params["activation_mass"]]
    def nbytes(self):return 128+sum(c.nbytes() for c in self.factors)
    def _init(self,d):
        if 128+self.params["truncation"]*(128+16*d)>self.params["max_state_bytes"]:
            raise MemoryError("Variational truncation exceeds budget")
        self.factors=[Factor(j,0.,np.zeros(d),np.zeros(d)) for j in range(self.params["truncation"])]
        self.dimension=d
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def expected_log_weights(self):
        n=np.array([c.mass for c in self.factors]);a=1+n[:-1];b=self.params["alpha"]+np.cumsum(n[:0:-1])[::-1]
        v=digamma(a)-digamma(a+b);tail=digamma(b)-digamma(a+b)
        return np.r_[v,0.]+np.r_[0.,np.cumsum(tail)]
    def log_likelihood(self,x,c):
        p=self.params;n=c.mass;k=p["kappa0"]+n
        m=(p["kappa0"]*p["m0"]+n*c.mean)/k
        a=p["a0"]+n/2
        b=p["b0"]+c.m2/2+p["kappa0"]*n*(c.mean-p["m0"])**2/(2*k)
        return float(.5*np.sum(digamma(a)-np.log(b)-np.log(2*np.pi)-1/k-(a/b)*(x-m)**2))
    def _responsibilities(self,x):
        scores=self.expected_log_weights()+np.array([self.log_likelihood(x,c) for c in self.factors])
        return np.exp(scores-logsumexp(scores))
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.factors:return {"id":None,"new":True,"score":None,"probabilities":None}
        prob=self._responsibilities(x)
        active=np.array([c.mass>=self.params["activation_mass"] for c in self.factors])
        if not allow_new:
            if not active.any():return {"id":None,"new":True,"score":None,"probabilities":None}
            prob=prob*active
            if prob.sum()==0:
                # Re-normalize in log space on active factors if global underflow.
                scores=self.expected_log_weights()+np.array([self.log_likelihood(x,c) for c in self.factors])
                scores[~active]=-np.inf;prob=np.exp(scores-logsumexp(scores))
            else:prob/=prob.sum()
        j=int(np.argmax(prob));new=not active[j]
        return {"id":j,"new":bool(new),"score":float(-np.log(max(prob[j],1e-300))),
                "probabilities":{str(i):float(r) for i,r in enumerate(prob) if allow_new or active[i]}}
    def observe(self,x,assignment=None):
        x=self.prepare(x)
        if not self.factors:self._init(len(x))
        r=self._responsibilities(x);old={c.id for c in self.components};j=int(np.argmax(r))
        for c,w in zip(self.factors,r):c.add(x,w)
        self.time+=1;born=sorted({c.id for c in self.components}-old)
        return {"kind":"birth" if born else "reinforce","id":j,"activated":born,
                "effective_components":float(np.exp(-np.sum(r[r>0]*np.log(r[r>0]))))}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
             "factors":[{"id":c.id,"mass":c.mass,"mean":c.mean.tolist(),"m2":c.m2.tolist()} for c in self.factors]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.factors=[Factor(c["id"],c["mass"],np.array(c["mean"]),np.array(c["m2"])) for c in s["factors"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
