"""Additional causal clustering controls; no semantic labels or future data.

online_kmeans/online_gmm are fixed-K controls seeded by the first K observations.
fuzzy_art and decayed_microclusters discover their own number of components.
The latter is a transparent density microcluster baseline, not exact DenStream.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .utils import vector

@dataclass
class State:
    id:int
    mean:np.ndarray
    m2:np.ndarray
    support:float
    last_seen:int
    n:int

    def nbytes(self): return 128+self.mean.nbytes+self.m2.nbytes

class OnlineControl:
    MODES=("online_kmeans","online_gmm","fuzzy_art","decayed_microclusters")
    def __init__(self,mode="online_kmeans",k=None,variance_prior=1.,prior_weight=2.,
                 vigilance=.85,choice=.001,beta=1.,epsilon=.5,decay=.001,
                 min_support=3.,prune_every=0,prune_below=.1,
                 max_state_bytes=268435456,max_components=None):
        if mode not in self.MODES: raise ValueError("Unknown online control")
        if mode in ("online_kmeans","online_gmm") and (k is None or k<1):
            raise ValueError("Fixed-K control requires k")
        if min(variance_prior,prior_weight,choice,epsilon,min_support)<=0 or not 0<=vigilance<=1 or not 0<beta<=1 or decay<0:
            raise ValueError("Invalid parameters")
        if max_state_bytes<128 or (max_components is not None and max_components<1):
            raise ValueError("Invalid capacity")
        self.params=dict(mode=mode,k=k,variance_prior=variance_prior,prior_weight=prior_weight,
          vigilance=vigilance,choice=choice,beta=beta,epsilon=epsilon,decay=decay,min_support=min_support,
          prune_every=prune_every,prune_below=prune_below,max_state_bytes=max_state_bytes,max_components=max_components)
        self.components=[];self.time=0;self.next_id=0;self.rejected=0;self.dimension=None

    def prepare(self,x):
        x=vector(x)
        if self.dimension is not None and len(x)!=self.dimension:raise ValueError("Dimension changed")
        if self.params["mode"]=="fuzzy_art":
            if np.any((x<0)|(x>1)):raise ValueError("Fuzzy ART requires [0,1] input")
            return np.r_[x,1-x]
        return x

    def nbytes(self):return 128+sum(c.nbytes() for c in self.components)

    def _density_radius(self,x,c):
        weight=c.support*2**(-self.params["decay"]*(self.time+1-c.last_seen))
        m2=c.m2*2**(-self.params["decay"]*(self.time+1-c.last_seen))
        delta=x-c.mean
        return float(np.sqrt(max(0,(m2.sum()+weight/(weight+1)*(delta@delta))/(weight+1))))

    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params;mode=p["mode"]
        if not self.components or (allow_new and mode in ("online_kmeans","online_gmm") and len(self.components)<p["k"]):
            return {"id":None,"new":True,"score":None,"probabilities":None}
        if mode=="online_gmm":
            scores=[]
            for c in self.components:
                var=(c.m2+p["prior_weight"]*p["variance_prior"])/(c.support+p["prior_weight"])
                val=-.5*np.sum(np.log(2*np.pi*var)+(x-c.mean)**2/var)+np.log(c.support)
                scores.append(val)
            scores=np.array(scores);probs=np.exp(scores-logsumexp(scores));best=int(np.argmax(scores))
            return {"id":self.components[best].id,"new":False,"score":float(-np.log(max(probs[best],1e-300))),
                    "probabilities":{str(c.id):float(v) for c,v in zip(self.components,probs)}}
        if mode=="fuzzy_art":
            intersections=np.array([np.minimum(x,c.mean).sum() for c in self.components])
            choices=intersections/np.array([p["choice"]+c.mean.sum() for c in self.components])
            valid=intersections/x.sum()>=p["vigilance"]
            best=int(np.argmax(np.where(valid,choices,-np.inf))) if valid.any() else int(np.argmax(choices))
            new=allow_new and not valid.any()
            score=1-intersections[best]/x.sum()
        elif mode=="decayed_microclusters":
            scores=np.array([np.linalg.norm(x-c.mean) for c in self.components])
            fit=np.array([self._density_radius(x,c)<=p["epsilon"] for c in self.components])
            best=int(np.argmin(np.where(fit,scores,np.inf))) if fit.any() else int(np.argmin(scores))
            score=scores[best];new=allow_new and not fit.any()
        else:
            scores=[np.sum((x-c.mean)**2) for c in self.components]
            best=int(np.argmin(scores));score=scores[best];new=False
        return {"id":None if new else self.components[best].id,"new":bool(new),
                "score":float(score),"probabilities":None}

    def _update(self,c,x,w=1.):
        if w<=0:return
        if self.params["mode"]=="decayed_microclusters":
            decay=2**(-self.params["decay"]*(self.time-c.last_seen))
            c.support*=decay;c.m2*=decay
        mass=c.support+w
        delta=x-c.mean
        c.mean+=delta*w/mass;c.m2+=w*delta*(x-c.mean)
        c.support=mass;c.last_seen=self.time;c.n+=1

    def observe(self,x,assignment=None):
        raw=vector(x);a=self.predict(raw) if assignment is None else assignment
        x=self.prepare(raw);self.time+=1
        if self.dimension is None:self.dimension=len(raw)
        p=self.params;mode=p["mode"]
        if a["new"]:
            if self.nbytes()+128+2*x.nbytes>p["max_state_bytes"] or (p["max_components"] is not None and len(self.components)>=p["max_components"]):
                self.rejected+=1;return {"kind":"capacity_reject","id":None}
            c=State(self.next_id,x.copy(),np.zeros_like(x),1.,self.time,1)
            self.components.append(c);self.next_id+=1;kind="birth"
        else:
            c=next(c for c in self.components if c.id==a["id"]);kind="reinforce"
            if mode=="online_gmm":
                for q in self.components:self._update(q,x,a["probabilities"][str(q.id)])
            elif mode=="fuzzy_art":
                c.mean=(1-p["beta"])*c.mean+p["beta"]*np.minimum(c.mean,x)
                c.support+=1;c.n+=1;c.last_seen=self.time
            else:self._update(c,x)
        retired=[]
        if mode=="decayed_microclusters" and p["prune_every"] and self.time%p["prune_every"]==0:
            kept=[]
            for q in self.components:
                weight=q.support*2**(-p["decay"]*(self.time-q.last_seen))
                if weight<p["prune_below"]:retired.append(q.id)
                else:kept.append(q)
            self.components=kept
        out={"kind":kind,"id":c.id if c.id not in retired else None}
        if mode=="decayed_microclusters":
            out["microcluster_role"]="potential" if c.support>=p["min_support"] else "outlier"
            out["retired"]=retired
        return out

    def snapshot(self):
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"rejected":self.rejected,
                "dimension":self.dimension,"components":[{"id":c.id,"mean":c.mean.tolist(),"m2":c.m2.tolist(),
                 "support":c.support,"last_seen":c.last_seen,"n":c.n} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","next_id","rejected","dimension"):setattr(m,k,s[k])
        m.components=[State(c["id"],np.array(c["mean"]),np.array(c["m2"]),c["support"],c["last_seen"],c["n"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise ValueError("Checkpoint over capacity")
        return m
