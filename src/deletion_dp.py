"""Dependent DP partition prior via independent deletion and CRP immigration.

A CRP partition remains CRP-distributed after independent thinning, conditional
on retained size, and adding one CRP customer preserves that marginal prior.
Here cluster labels persist while at least one customer survives. Observations
use conjugate diagonal NIG emissions. Online allocation follows a single
sampled or MAP path, not full posterior filtering over deletion/label paths.
"""
import numpy as np
from scipy.special import logsumexp
from .collapsed_partition import moments
from .mixtures import nig_predictive
from .utils import vector

class DeletionDP:
    MODES=("dependent_dp",)
    def __init__(self,mode="dependent_dp",survival=.98,alpha=1.,m0=0.,kappa0=1.,a0=2.,b0=1.,
                 allocation="sample",seed=42,max_active=4096,max_state_bytes=268435456):
        if mode not in self.MODES or not 0<survival<=1 or min(alpha,kappa0,a0,b0)<=0 or allocation not in ("sample","map") or not isinstance(max_active,int) or max_active<1 or max_state_bytes<128 or seed<0:raise ValueError("Invalid deletion DP")
        self.params=dict(mode=mode,survival=survival,alpha=alpha,m0=m0,kappa0=kappa0,a0=a0,b0=b0,allocation=allocation,seed=seed,max_active=max_active,max_state_bytes=max_state_bytes)
        self.rows=[];self.ids=[];self.time=0;self.next_id=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return sorted(set(self.ids))
    def nbytes(self):return 128+sum(64+x.nbytes for x in self.rows)+8*len(self.ids)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _survivors(self):
        rng=np.random.default_rng(np.random.SeedSequence([self.params["seed"],self.time,0]))
        return np.flatnonzero(rng.random(len(self.rows))<self.params["survival"])
    def _scores(self,x,indices,allow_new):
        p=self.params;ids=[self.ids[i] for i in indices];keys=sorted(set(ids))
        prior={k:p[k] for k in ("m0","kappa0","a0","b0")}
        d=len(x);q=[]
        for k in keys:
            z=np.stack([self.rows[i] for i in indices if self.ids[i]==k])
            q.append(np.log(len(z))+nig_predictive(x,moments(z,d),**prior))
        if allow_new:q.append(np.log(p["alpha"])+nig_predictive(x,moments(np.empty((0,d)),d),**prior))
        if not q:return {"id":None,"new":True,"score":None,"probabilities":None}
        q=np.array(q);q-=logsumexp(q);prob=np.exp(q)
        if allow_new and p["allocation"]=="sample":
            rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time,1]))
            j=int(rng.choice(len(prob),p=prob/prob.sum()))
        else:j=int(np.argmax(q))
        new=j==len(keys)
        return {"id":None if new else keys[j],"new":new,"score":float(-q[j]),
                "probabilities":{str(k):float(prob[i]) for i,k in enumerate(keys)},"p_new":float(prob[-1]) if allow_new else 0.}
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        indices=self._survivors() if allow_new else np.arange(len(self.rows))
        return self._scores(x,indices,allow_new)
    def observe(self,x,assignment=None):
        x=self.prepare(x);indices=self._survivors();a=self._scores(x,indices,True)
        # Verify supplied assignment against the same predictable random
        # thinning and allocation; no caller can accidentally use stale IDs.
        if assignment is not None and (assignment.get("id")!=a["id"] or assignment.get("new")!=a["new"]):raise ValueError("Stale deletion DP assignment")
        rows=[self.rows[i] for i in indices];ids=[self.ids[i] for i in indices]
        size=128+sum(72+z.nbytes for z in rows)+72+x.nbytes
        if len(rows)+1>self.params["max_active"] or size>self.params["max_state_bytes"]:raise MemoryError("Deletion DP active history cap")
        removed=len(self.rows)-len(rows);retired=sorted(set(self.ids)-set(ids))
        j=self.next_id if a["new"] else a["id"]
        if a["new"]:self.next_id+=1
        rows.append(x.copy());ids.append(j);self.rows=rows;self.ids=ids;self.time+=1;self.dimension=len(x)
        return {"kind":"birth" if a["new"] else "reinforce","id":j,"deleted_customers":removed,"retired":retired,"active_customers":len(rows)}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"dimension":self.dimension,"rejected":self.rejected,
                "rows":[x.tolist() for x in self.rows],"ids":self.ids}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","next_id","dimension","rejected"):setattr(m,k,s[k])
        m.rows=[np.array(x,float) for x in s["rows"]];m.ids=list(s["ids"])
        if len(m.rows)!=len(m.ids) or len(m.rows)>m.params["max_active"] or m.nbytes()>m.params["max_state_bytes"] or any(x.shape!=(m.dimension,) or not np.isfinite(x).all() for x in m.rows) or any(not 0<=j<m.next_id for j in m.ids):raise ValueError("Invalid deletion DP checkpoint")
        return m
