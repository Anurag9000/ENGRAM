"""Recency-weighted conjugate Gaussian allocation.

Discounted likelihood sufficient statistics and exponentially fading
allocation mass define a power-likelihood approximation, not an exact
dependent Dirichlet process. A non-decaying emission option isolates changes
to allocation from changes to component distributions.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .statistics import Moments
from .mixtures import nig_predictive
from .utils import vector

@dataclass
class State:
    id:int
    stats:Moments
    mass:float
    last:int
    lifetime:int
    def nbytes(self):return 128+self.stats.mean.nbytes+self.stats.m2.nbytes

class RecencyMixture:
    MODES=("recency_dp_gaussian",)
    def __init__(self,mode="recency_dp_gaussian",alpha=1.,decay=.005,decay_emission=False,m0=0.,
                 kappa0=1.,a0=2.,b0=.1,allocation="map",seed=42,max_state_bytes=268435456):
        if mode not in self.MODES or min(alpha,kappa0,a0,b0)<=0 or decay<0 or allocation not in ("map","sample") or max_state_bytes<128:
            raise ValueError("Invalid recency mixture")
        self.params=dict(mode=mode,alpha=alpha,decay=decay,decay_emission=decay_emission,m0=m0,kappa0=kappa0,a0=a0,b0=b0,
                         allocation=allocation,seed=seed,max_state_bytes=max_state_bytes)
        self.components=[];self.time=0;self.dimension=None;self.rejected=0
    def nbytes(self):return 128+sum(c.nbytes() for c in self.components)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def fade(self,c,t):return 2**(-self.params["decay"]*(t-c.last))
    def moments(self,c,t):
        if not self.params["decay_emission"]:return c.stats
        f=self.fade(c,t)
        return Moments(c.stats.n*f,c.stats.mean,c.stats.m2*f)
    def likelihood(self,x,m):
        p=self.params
        return nig_predictive(x,m,p["m0"],p["kappa0"],p["a0"],p["b0"])
    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None,"p_new":1.}
        t=self.time+1 if allow_new else self.time
        # In log space even a very long inactive period need not underflow.
        q=[np.log(c.mass)-p["decay"]*(t-c.last)*np.log(2)+self.likelihood(x,self.moments(c,t)) for c in self.components]
        if allow_new:q.append(np.log(p["alpha"])+self.likelihood(x,Moments.empty(len(x))))
        q=np.asarray(q);q-=logsumexp(q);prob=np.exp(q)
        j=int(np.argmax(q))
        if allow_new and p["allocation"]=="sample":
            j=int(np.random.default_rng(np.random.SeedSequence([p["seed"],self.time])).choice(len(q),p=prob/prob.sum()))
        new=j==len(self.components)
        return {"id":None if new else j,"new":bool(new),"score":float(-q[j]),
                "probabilities":{str(c.id):float(prob[c.id]) for c in self.components},"p_new":float(prob[-1]) if allow_new else 0.}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x)
        if a["new"]:
            c=State(len(self.components),Moments.empty(len(x)),0.,self.time,0)
            if self.nbytes()+c.nbytes()>self.params["max_state_bytes"]:
                self.rejected+=1;return {"kind":"capacity_reject","id":None}
            self.components.append(c)
        else:c=self.components[a["id"]]
        f=self.fade(c,self.time);c.mass=c.mass*f+1
        if self.params["decay_emission"]:
            c.stats.n*=f;c.stats.m2*=f
        c.stats.add(x);c.last=self.time;c.lifetime+=1
        return {"kind":"birth" if a["new"] else "reinforce","id":c.id,"effective_mass":float(c.mass),"lifetime":c.lifetime}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"n":c.stats.n,"mean":c.stats.mean.tolist(),"m2":c.stats.m2.tolist(),"mass":c.mass,"last":c.last,"lifetime":c.lifetime} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.components=[State(c["id"],Moments(c["n"],np.array(c["mean"]),np.array(c["m2"])),c["mass"],c["last"],c["lifetime"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
