"""Shared DP allocation with independent conjugate Gaussian vector views.

Each view has its own prior and sufficient statistics. Conditional independence
of all coordinates and views is a modeling assumption, not an empirical fact.
The posterior is conditional on the previous hard allocation trajectory.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .statistics import Moments
from .mixtures import nig_predictive
from .utils import vector

@dataclass
class Component:
    id:int
    views:list
    def nbytes(self):return 128+sum(64+s.mean.nbytes+s.m2.nbytes for s in self.views)

class BayesianViews:
    def __init__(self,views,mode="bayesian_multiview_dp",alpha=1.,priors=None,allocation="map",seed=42,
                 max_state_bytes=268435456):
        if not views or alpha<=0 or allocation not in ("map","sample") or max_state_bytes<128:
            raise ValueError("Invalid shared DP model")
        if any(v.get("weight",1)!=1 or v.get("scale",1)!=1 for v in views):
            raise ValueError("Bayesian views do not mix geometric weights/scales; transform observations explicitly")
        priors=priors if priors is not None else [{} for _ in views]
        if len(priors)!=len(views):raise ValueError("One prior per view")
        priors=[dict(m0=0.,kappa0=1.,a0=2.,b0=.1,**{}) | p for p in priors]
        for p in priors:
            if set(p)!={"m0","kappa0","a0","b0"} or min(p["kappa0"],p["a0"],p["b0"])<=0:raise ValueError("Invalid conjugate prior")
        self.params=dict(views=views,mode=mode,alpha=alpha,priors=priors,allocation=allocation,seed=seed,max_state_bytes=max_state_bytes)
        self.components=[];self.dimension=None;self.time=0;self.rejected=0
    def nbytes(self):return 128+sum(c.nbytes() for c in self.components)
    def prepare(self,x):
        if len(x)!=len(self.params["views"]):raise ValueError("View count changed")
        z=tuple(vector(v) for v in x)
        if self.dimension is not None and list(map(len,z))!=self.dimension:raise ValueError("View shape changed")
        return z
    def _loglik(self,x,stats):
        return sum(nig_predictive(v,s,**p) for v,s,p in zip(x,stats,self.params["priors"]))
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None,"p_new":1.}
        q=[np.log(c.views[0].n)+self._loglik(x,c.views) for c in self.components]
        if allow_new:q.append(np.log(self.params["alpha"])+self._loglik(x,[Moments.empty(len(v)) for v in x]))
        q=np.array(q)-logsumexp(q);p=np.exp(q)
        j=int(np.argmax(q))
        if allow_new and self.params["allocation"]=="sample":
            j=int(np.random.default_rng(np.random.SeedSequence([self.params["seed"],self.time])).choice(len(p),p=p/p.sum()))
        new=j==len(self.components)
        return {"id":None if new else j,"new":bool(new),"score":float(-q[j]),
                "probabilities":{str(c.id):float(p[c.id]) for c in self.components},"p_new":float(p[-1]) if allow_new else 0.}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        if a["new"]:
            c=Component(len(self.components),[Moments.empty(len(v)) for v in x])
            if self.nbytes()+c.nbytes()>self.params["max_state_bytes"]:raise MemoryError("Bayesian view state exceeds budget")
            self.components.append(c)
        else:c=self.components[a["id"]]
        for s,v in zip(c.views,x):s.add(v)
        self.dimension=list(map(len,x));self.time+=1
        return {"kind":"birth" if a["new"] else "reinforce","id":c.id}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"views":[{"n":s.n,"mean":s.mean.tolist(),"m2":s.m2.tolist()} for s in c.views]} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.components=[Component(c["id"],[Moments(v["n"],np.array(v["mean"]),np.array(v["m2"])) for v in c["views"]]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
