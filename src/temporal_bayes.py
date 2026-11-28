"""Online single-path franchise allocation for a sticky HDP-HMM.

Collapsed transition restaurant counts and sampled global-table indicators
are updated along one greedy or sampled state trajectory. This is NOT full
HDP-HMM posterior inference: past latent states are never resampled.
Independent holdout predictions deliberately omit the previous stream state.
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
    tables:int=0
    def nbytes(self):return 128+self.stats.mean.nbytes+self.stats.m2.nbytes

class FranchiseHMM:
    MODES=("hdp_hmm_online_path","sticky_hdp_hmm_online_path")
    def __init__(self,mode="sticky_hdp_hmm_online_path",alpha=2.,gamma=1.,sticky=5.,m0=0.,
                 kappa0=1.,a0=2.,b0=.1,allocation="map",seed=42,max_state_bytes=268435456):
        if mode not in self.MODES or min(alpha,gamma,kappa0,a0,b0)<=0 or sticky<0 or allocation not in ("map","sample") or max_state_bytes<256:
            raise ValueError("Invalid franchise model")
        if mode=="hdp_hmm_online_path":sticky=0.
        self.params=dict(mode=mode,alpha=alpha,gamma=gamma,sticky=sticky,m0=m0,kappa0=kappa0,a0=a0,b0=b0,
                         allocation=allocation,seed=seed,max_state_bytes=max_state_bytes)
        self.components=[];self.transitions={};self.previous=None;self.time=0;self.dimension=None;self.rejected=0
    def nbytes(self):
        return 256+sum(c.nbytes() for c in self.components)+96*len(self.transitions)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _prior(self,k):
        p=self.params;total=sum(c.tables for c in self.components)+p["gamma"]
        b=p["gamma"]/total if k is None else self.components[k].tables/total
        if self.previous is None:return (0.,b,0.)
        n=self.transitions.get((self.previous,k),0)
        return (n,p["alpha"]*b,p["sticky"] if k==self.previous else 0.)
    def _likelihood(self,x,s):
        p=self.params
        return nig_predictive(x,s,p["m0"],p["kappa0"],p["a0"],p["b0"])
    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None,"p_new":1.}
        if allow_new:
            prior=[sum(self._prior(c.id)) for c in self.components]+[sum(self._prior(None))]
            ll=[self._likelihood(x,c.stats) for c in self.components]+[self._likelihood(x,Moments.empty(len(x)))]
        else:
            prior=[c.stats.n for c in self.components]
            ll=[self._likelihood(x,c.stats) for c in self.components]
        logp=np.log(np.maximum(prior,1e-300))+ll;logp-=logsumexp(logp);prob=np.exp(logp)
        if allow_new and p["allocation"]=="sample":
            rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time,0]))
            j=int(rng.choice(len(prob),p=prob/prob.sum()))
        else:j=int(np.argmax(prob))
        new=j==len(self.components)
        return {"id":None if new else j,"new":bool(new),"score":float(-logp[j]),
                "probabilities":{str(c.id):float(prob[c.id]) for c in self.components},
                "p_new":float(prob[-1]) if allow_new else 0.}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        p=self.params;new=a["new"];k=len(self.components) if new else a["id"]
        if not new and not 0<=k<len(self.components):raise ValueError("Unknown state")
        edge=(self.previous,k)
        extra=(128+2*x.nbytes if new else 0)+(96 if self.previous is not None and edge not in self.transitions else 0)
        if self.nbytes()+extra>p["max_state_bytes"]:raise MemoryError("Franchise state exceeds budget")
        n,b,sticky=self._prior(None if new else k)
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time,1]))
        # A new global state opens one global table. For existing states,
        # the base (non-sticky) part of the predictive seating mass opens
        # a global table with its conditional probability.
        global_table=bool(new or rng.random()<b/(n+b+sticky))
        if new:self.components.append(State(k,Moments.empty(len(x))))
        c=self.components[k];c.stats.add(x);c.tables+=int(global_table)
        if self.previous is not None:self.transitions[edge]=self.transitions.get(edge,0)+1
        self.previous=k;self.dimension=len(x);self.time+=1
        return {"kind":"birth" if new else "reinforce","id":k,"global_table":global_table,
                "transition_edges":len(self.transitions),"global_tables":sum(c.tables for c in self.components)}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,"previous":self.previous,
                "transitions":[[a,b,n] for (a,b),n in sorted(self.transitions.items())],
                "components":[{"id":c.id,"tables":c.tables,"n":c.stats.n,"mean":c.stats.mean.tolist(),"m2":c.stats.m2.tolist()} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","previous"):setattr(m,k,s[k])
        m.transitions={(a,b):n for a,b,n in s["transitions"]}
        m.components=[State(c["id"],Moments(c["n"],np.array(c["mean"]),np.array(c["m2"])),c["tables"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
