"""Full-covariance collapsed DP Gaussian mixture with proper NIW prior.

Greedy MAP or seeded conditional allocation; no claim of exact DP posterior.
Dimension is capped explicitly because each component stores O(d^2) state.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import gammaln,logsumexp
from .utils import vector

@dataclass
class FullMoments:
    n:int
    mean:np.ndarray
    scatter:np.ndarray
    @classmethod
    def empty(cls,d): return cls(0,np.zeros(d),np.zeros((d,d)))
    def add(self,x):
        self.n+=1
        delta=x-self.mean
        self.mean+=delta/self.n
        self.scatter+=np.outer(delta,x-self.mean)

def predictive(x,s,kappa0=1.,nu_extra=2.,scale0=1.,mean0=0.):
    d=len(x); k=kappa0+s.n; nu=d-1+nu_extra+s.n
    mean=(kappa0*mean0+s.n*s.mean)/k
    delta=s.mean-mean0
    psi=scale0*np.eye(d)+s.scatter+kappa0*s.n/k*np.outer(delta,delta)
    df=nu-d+1
    cov=(psi+psi.T)/2*(k+1)/(k*df)
    L=cholesky(cov,lower=True)
    z=solve_triangular(L,x-mean,lower=True)
    return float(gammaln((df+d)/2)-gammaln(df/2)-d/2*np.log(df*np.pi)
                 -np.log(np.diag(L)).sum()-(df+d)/2*np.log1p(z@z/df))

class FullDP:
    MODES=("dp_gmm_full",)
    def __init__(self,mode="dp_gmm_full",alpha=1.,kappa0=1.,nu_extra=2.,scale0=1.,mean0=0.,
                 max_dimension=64,max_state_bytes=268435456,max_components=None,allocation="map",seed=42):
        if mode not in self.MODES or min(alpha,kappa0,nu_extra,scale0)<=0 or max_dimension<1 or max_state_bytes<128:
            raise ValueError("Invalid full DP prior/budget")
        if allocation not in ("map","sample") or (max_components is not None and max_components<1):
            raise ValueError("Invalid allocation/cap")
        self.params=dict(mode=mode,alpha=alpha,kappa0=kappa0,nu_extra=nu_extra,scale0=scale0,mean0=mean0,
                         max_dimension=max_dimension,max_state_bytes=max_state_bytes,max_components=max_components,
                         allocation=allocation,seed=seed)
        self.components=[];self.time=0;self.next_id=0;self.dimension=None;self.rejected=0
    def prepare(self,x):
        x=vector(x)
        if len(x)>self.params["max_dimension"] or self.dimension not in (None,len(x)):
            raise ValueError("Full covariance dimension exceeds cap or changed")
        return x
    def nbytes(self):
        return 128+sum(128+s.mean.nbytes+s.scatter.nbytes for _,s in self.components)
    def _ll(self,x,s):
        p=self.params
        return predictive(x,s,p["kappa0"],p["nu_extra"],p["scale0"],p["mean0"])
    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None}
        scores=[np.log(s.n)+self._ll(x,s) for _,s in self.components]
        if allow_new:scores.append(np.log(p["alpha"])+self._ll(x,FullMoments.empty(len(x))))
        prob=np.exp(scores-logsumexp(scores))
        if allow_new and p["allocation"]=="sample":
            rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time]))
            i=int(rng.choice(len(prob),p=prob/prob.sum()))
        else:i=int(np.argmax(prob))
        new=i==len(self.components)
        return {"id":None if new else self.components[i][0],"new":new,"score":float(-np.log(max(prob[i],1e-300))),
                "probabilities":{str(k):float(prob[j]) for j,(k,_) in enumerate(self.components)},
                "p_new":float(prob[-1]) if allow_new else 0.}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x);p=self.params
        if a["new"]:
            if self.nbytes()+128+8*(len(x)+len(x)**2)>p["max_state_bytes"] or (p["max_components"] is not None and len(self.components)>=p["max_components"]):
                self.rejected+=1;return {"kind":"capacity_reject","id":None}
            k=self.next_id;self.next_id+=1;s=FullMoments.empty(len(x))
            self.components.append((k,s));kind="birth"
        else:
            k=a["id"];s=next(s for i,s in self.components if i==k);kind="reinforce"
        s.add(x);return {"kind":kind,"id":k}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":k,"n":s.n,"mean":s.mean.tolist(),"scatter":s.scatter.tolist()} for k,s in self.components]}
    @classmethod
    def restore(cls,state):
        m=cls(**state["params"])
        for k in ("time","next_id","dimension","rejected"):setattr(m,k,state[k])
        m.components=[(s["id"],FullMoments(s["n"],np.array(s["mean"]),np.array(s["scatter"]))) for s in state["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise ValueError("Checkpoint over budget")
        return m
