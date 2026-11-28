"""Fully adapted sequential importance/resampling for DP/PY Gaussian mixtures.

Each particle represents its own component partition and sufficient statistics.
Local cluster IDs are not aligned across particles. The public output is a
marginal predictive score and posterior occupancy estimate, not semantic IDs.
Memory exhaustion fails explicitly instead of changing the target law.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .statistics import Moments
from .mixtures import nig_predictive
from .utils import vector

@dataclass
class Particle:
    components:list
    def copy(self):
        return Particle([Moments(s.n,s.mean.copy(),s.m2.copy()) for s in self.components])
    def nbytes(self):
        return 64+sum(64+s.mean.nbytes+s.m2.nbytes for s in self.components)

class ParticleMixture:
    def __init__(self,particles=16,alpha=1.,discount=0.,m0=0.,kappa0=1.,a0=2.,b0=1.,
                 resample_ess=.5,seed=42,max_state_bytes=268435456):
        if particles<1 or min(alpha,kappa0,a0,b0)<=0 or not 0<=discount<1 or not 0<resample_ess<=1:
            raise ValueError("Invalid particle parameters")
        self.params=dict(particles=particles,alpha=alpha,discount=discount,m0=m0,kappa0=kappa0,a0=a0,b0=b0,
                         resample_ess=resample_ess,seed=seed,max_state_bytes=max_state_bytes)
        self.states=[Particle([]) for _ in range(particles)];self.logw=np.full(particles,-np.log(particles))
        self.time=0;self.dimension=None
        if self.nbytes()>max_state_bytes:raise ValueError("Initial particle state exceeds budget")
    def nbytes(self):return 128+self.logw.nbytes+sum(s.nbytes() for s in self.states)
    def _scores(self,x,s):
        p=self.params
        def likelihood(m):return nig_predictive(x,m,p["m0"],p["kappa0"],p["a0"],p["b0"])
        scores=[np.log(m.n-p["discount"])+likelihood(m) for m in s.components]
        scores.append(np.log(p["alpha"]+p["discount"]*len(s.components))+likelihood(Moments.empty(len(x))))
        return np.array(scores)-np.log(self.time+p["alpha"])
    def _prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def predict(self,x):
        x=self._prepare(x)
        scores=[self._scores(x,s) for s in self.states]
        likelihood=np.array([logsumexp(s) for s in scores])
        return {"log_predictive":float(logsumexp(self.logw+likelihood)),
                "p_new":float(np.exp(logsumexp(self.logw+np.array([s[-1] for s in scores]))-logsumexp(self.logw+likelihood)))}
    def observe(self,x):
        x=self._prepare(x);p=self.params
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time]))
        scores=[self._scores(x,s) for s in self.states]
        ll=np.array([logsumexp(s) for s in scores])
        logz=float(logsumexp(self.logw+ll))
        logw=self.logw+ll-logz
        w=np.exp(logw);ess=1/np.dot(w,w)
        chosen=[int(rng.choice(len(s),p=np.exp(s-v)/np.exp(s-v).sum())) for s,v in zip(scores,ll)]
        # Allocation proposals use the conditional posterior; resampling uses
        # updated importance weights and happens after propagating particles.
        resampled=ess<p["resample_ess"]*len(w)
        if resampled:
            offset=rng.random()/len(w)
            cdf=np.cumsum(w);cdf[-1]=1.
            parents=np.searchsorted(cdf,offset+np.arange(len(w))/len(w),side="right")
        else:parents=np.arange(len(w))
        projected=128+self.logw.nbytes+sum(self.states[i].nbytes()+
            (64+16*len(x) if chosen[i]==len(self.states[i].components) else 0) for i in parents)
        if projected>p["max_state_bytes"]:raise MemoryError("Particle state budget exhausted")
        new=[]
        for i in parents:
            s=self.states[i].copy();j=chosen[i]
            if j==len(s.components):s.components.append(Moments.empty(len(x)))
            s.components[j].add(x);new.append(s)
        self.states=new;self.logw=np.full(len(w),-np.log(len(w))) if resampled else logw
        self.time+=1;self.dimension=len(x)
        counts=np.array([len(s.components) for s in self.states])
        return {"log_predictive":logz,"ess_before_resampling":float(ess),"resampled":bool(resampled),
                "posterior_mean_components":float(np.exp(self.logw)@counts),"min_components":int(counts.min()),
                "max_components":int(counts.max()),"state_bytes_estimate":self.nbytes()}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"logw":self.logw.tolist(),
          "states":[[{"n":m.n,"mean":m.mean.tolist(),"m2":m.m2.tolist()} for m in s.components] for s in self.states]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.logw=np.array(s["logw"])
        m.states=[Particle([Moments(q["n"],np.array(q["mean"]),np.array(q["m2"])) for q in p]) for p in s["states"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds budget")
        return m
