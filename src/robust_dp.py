"""Robust DP mixture allocation with fixed-scale Student-t emissions.

Integrate a scalar latent precision with generalized Gauss-Laguerre
quadrature; each component's uncertain mean is Gaussian diagonal. After
assignment, moment-match the mixture of conditional normal posteriors.
This assumed-density approximation is not a conjugate DP Gaussian model,
nor exact Student-t mixture posterior inference. CRP counts are hard-path.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import roots_genlaguerre,logsumexp
from .utils import vector

@dataclass
class Location:
    id:int
    n:int
    mean:np.ndarray
    variance:np.ndarray
    def nbytes(self):return 128+self.mean.nbytes+self.variance.nbytes

class RobustDP:
    MODES=("dp_student_adf",)
    def __init__(self,mode="dp_student_adf",alpha=1.,df=5.,scale=.2,prior_mean=0.,
                 prior_variance=1.,quadrature=32,allocation="map",seed=42,
                 max_state_bytes=268435456,max_work_bytes=67108864):
        values=np.array([alpha,df,scale,prior_mean,prior_variance],float)
        if mode not in self.MODES or not np.isfinite(values).all() or min(alpha,df,scale,prior_variance)<=0 or df>100 or not 8<=quadrature<=128 or allocation not in ("map","sample") or max_state_bytes<128 or max_work_bytes<1:
            raise ValueError("Invalid robust DP specification")
        self.params=dict(mode=mode,alpha=alpha,df=df,scale=scale,prior_mean=prior_mean,prior_variance=prior_variance,
                         quadrature=quadrature,allocation=allocation,seed=seed,max_state_bytes=max_state_bytes,max_work_bytes=max_work_bytes)
        nodes,w=roots_genlaguerre(quadrature,df/2-1)
        self.precision=nodes/(df/2)
        with np.errstate(divide="ignore"):self.log_weights=np.log(w)-np.log(w.sum())
        if not np.isfinite(self.precision).all() or np.isnan(self.log_weights).any():raise ValueError("Invalid quadrature")
        self.components=[];self.time=0;self.dimension=None;self.rejected=0
        if self.nbytes()>max_state_bytes:raise ValueError("Prior quadrature exceeds budget")
    def nbytes(self):return 128+self.precision.nbytes+self.log_weights.nbytes+sum(c.nbytes() for c in self.components)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        if 8*len(x)*self.params["quadrature"]*12>self.params["max_work_bytes"]:raise MemoryError("Quadrature working-array cap")
        return x
    def _prior(self,d):
        p=self.params
        return Location(len(self.components),0,np.full(d,p["prior_mean"],float),np.full(d,p["prior_variance"],float))
    def _terms(self,x,c):
        noise=self.params["scale"]**2/self.precision[:,None]
        total=c.variance[None,:]+noise
        delta=x-c.mean
        logp=self.log_weights-.5*np.sum(np.log(2*np.pi*total)+delta**2/total,axis=1)
        norm=float(logsumexp(logp))
        if not np.isfinite(norm):raise FloatingPointError("Nonfinite quadrature predictive")
        return norm,np.exp(logp-norm),noise,total
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None,"p_new":1.}
        q=[np.log(c.n)+self._terms(x,c)[0] for c in self.components]
        if allow_new:q.append(np.log(self.params["alpha"])+self._terms(x,self._prior(len(x)))[0])
        q=np.asarray(q);q-=logsumexp(q);prob=np.exp(q)
        if allow_new and self.params["allocation"]=="sample":
            j=int(np.random.default_rng(np.random.SeedSequence([self.params["seed"],self.time])).choice(len(q),p=prob/prob.sum()))
        else:j=int(np.argmax(q))
        new=j==len(self.components)
        return {"id":None if new else j,"new":bool(new),"score":float(-q[j]),
                "probabilities":{str(c.id):float(prob[c.id]) for c in self.components},"p_new":float(prob[-1]) if allow_new else 0.}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        c=self._prior(len(x)) if a["new"] else self.components[a["id"]]
        if a["new"] and self.nbytes()+c.nbytes()>self.params["max_state_bytes"]:
            self.time+=1;self.rejected+=1;return {"kind":"capacity_reject","id":None}
        _,w,noise,total=self._terms(x,c)
        gain=c.variance/total
        means=c.mean+gain*(x-c.mean)
        variances=c.variance*noise/total
        mean=w@means
        variance=w@(variances+(means-mean)**2)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance<=0):raise FloatingPointError("Invalid posterior moments")
        c.mean=mean;c.variance=variance;c.n+=1
        if a["new"]:self.components.append(c)
        self.dimension=len(x);self.time+=1
        return {"kind":"birth" if a["new"] else "reinforce","id":c.id,
                "mean_precision":float(w@self.precision)}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"n":c.n,"mean":c.mean.tolist(),"variance":c.variance.tolist()} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.components=[Location(c["id"],c["n"],np.array(c["mean"]),np.array(c["variance"])) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
