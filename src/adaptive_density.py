"""Bounded causal adaptive-bandwidth density clustering.

Fading cluster features estimate local RMS radii. Dense features form a
mutual-radius connectivity graph; sparse features are candidates, not bridges.
This is an explicitly defined ENGRAM density algorithm, not a renamed DenStream.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from .utils import vector

@dataclass
class Feature:
    id:int
    mean:np.ndarray
    scatter:float
    mass:float
    last:int

class AdaptiveDensity:
    MODES=("adaptive_density",)
    def __init__(self,mode="adaptive_density",initial_radius=.5,min_radius=.1,max_radius=2.,
                 radius_factor=2.,prior_mass=2.,decay=.005,min_mass=3.,prune_mass=.1,
                 maintenance=10,max_microclusters=128,max_state_bytes=268435456):
        vals=np.array([initial_radius,min_radius,max_radius,radius_factor,prior_mass,decay,min_mass,prune_mass],float)
        if (mode not in self.MODES or not np.isfinite(vals).all() or np.any(vals<=0)
            or not min_radius<=initial_radius<=max_radius or prune_mass>=min_mass
            or min(maintenance,max_microclusters)<1 or max_state_bytes<256):
            raise ValueError("Invalid adaptive density parameters")
        self.params=dict(mode=mode,initial_radius=initial_radius,min_radius=min_radius,max_radius=max_radius,
                         radius_factor=radius_factor,prior_mass=prior_mass,decay=decay,min_mass=min_mass,
                         prune_mass=prune_mass,maintenance=maintenance,max_microclusters=max_microclusters,
                         max_state_bytes=max_state_bytes)
        self.features=[];self.groups={};self.next_id=0;self.next_group=0
        self.time=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return sorted(set(self.groups.values()))
    def nbytes(self):
        # Reserve group metadata for every feature, whether dense or sparse.
        return 256+sum(192+c.mean.nbytes for c in self.features)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def faded(self,c,t):
        factor=2.**(-self.params["decay"]*(t-c.last))
        return c.mass*factor,c.scatter*factor
    def radius(self,c,t):
        p=self.params;m,s=self.faded(c,t)
        var=(s+p["prior_mass"]*(p["initial_radius"]/p["radius_factor"])**2)/(m+p["prior_mass"])
        return float(np.clip(p["radius_factor"]*np.sqrt(max(0.,var)),p["min_radius"],p["max_radius"]))
    def _nearest(self,x,t,active=False):
        candidates=[c for c in self.features if (not active or c.id in self.groups)]
        if not candidates:return None,None
        return min(((float(np.linalg.norm(x-c.mean))/self.radius(c,t),c)
                    for c in candidates),key=lambda a:(a[0],a[1].id))
    def predict(self,x,allow_new=True):
        x=self.prepare(x);score,c=self._nearest(x,self.time,active=True)
        if c is None:return {"id":None,"new":True,"score":None,"probabilities":None}
        new=bool(allow_new and score>1)
        return {"id":None if new else self.groups[c.id],"new":new,"score":score,"probabilities":None}
    def _maintain(self):
        p=self.params
        old=dict(self.groups)
        retired=[c.id for c in self.features if self.faded(c,self.time)[0]<p["prune_mass"]]
        dead=set(retired);self.features=[c for c in self.features if c.id not in dead]
        dense=[c for c in self.features if self.faded(c,self.time)[0]>=p["min_mass"]]
        parents=list(range(len(dense)))
        def root(i):
            while parents[i]!=i:
                parents[i]=parents[parents[i]];i=parents[i]
            return i
        radii=[self.radius(c,self.time) for c in dense]
        for i,a in enumerate(dense):
            for j in range(i):
                # Mutual local acceptance prevents broad clusters from
                # automatically swallowing narrow neighboring clusters.
                if np.linalg.norm(a.mean-dense[j].mean)<=min(radii[i],radii[j]):
                    parents[root(i)]=root(j)
        blocks={}
        for i,c in enumerate(dense):blocks.setdefault(root(i),[]).append(c.id)
        blocks=sorted(blocks.values(),key=min)
        prior=sorted(set(old.values()));votes=np.zeros((len(prior),len(blocks)),int)
        idx={j:i for i,j in enumerate(prior)}
        for j,block in enumerate(blocks):
            for k in block:
                if k in old:votes[idx[old[k]],j]+=1
        chosen={}
        if votes.size:
            rows,cols=linear_sum_assignment(-votes)
            chosen={int(b):prior[a] for a,b in zip(rows,cols) if votes[a,b]>0}
        self.groups={}
        for j,block in enumerate(blocks):
            if j not in chosen:chosen[j]=self.next_group;self.next_group+=1
            for k in block:self.groups[k]=chosen[j]
        return retired,sorted(set(old.values())-set(self.groups.values()))
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;t=self.time+1
        score,c=self._nearest(x,t)
        self.time=t;self.dimension=len(x)
        if c is not None and score<=1:
            m,s=self.faded(c,t);delta=x-c.mean
            mean=c.mean+delta/(m+1.)
            c.scatter=max(0.,s+float(np.dot(delta,x-mean)))
            c.mean=mean;c.mass=m+1.;c.last=t;kind="reinforce"
        elif len(self.features)<p["max_microclusters"] and self.nbytes()+192+x.nbytes<=p["max_state_bytes"]:
            c=Feature(self.next_id,x.copy(),0.,1.,t);self.next_id+=1
            self.features.append(c);kind="candidate_birth"
        else:
            c=None;kind="capacity_reject";self.rejected+=1
        retired=[];retired_groups=[]
        # Promotion is immediate at minimum faded support; graph updates
        # and stale-feature pruning also occur on a fixed causal schedule.
        if t%p["maintenance"]==0 or (c is not None and c.id not in self.groups and c.mass>=p["min_mass"]):
            retired,retired_groups=self._maintain()
        j=None if c is None else self.groups.get(c.id)
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":kind,"id":j,"micro_id":None if c is None else c.id,
                "retired_features":retired,"retired_groups":retired_groups,
                "radius":None if c is None else self.radius(c,t)}
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,
                    next_id=self.next_id,next_group=self.next_group,groups=sorted([k,v] for k,v in self.groups.items()),
                    features=[dict(id=c.id,mean=c.mean.tolist(),scatter=c.scatter,mass=c.mass,last=c.last) for c in self.features])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","next_id","next_group"):setattr(m,k,s[k])
        m.features=[Feature(c["id"],vector(c["mean"]),c["scatter"],c["mass"],c["last"]) for c in s["features"]]
        m.groups=dict(s["groups"])
        if (m.nbytes()>m.params["max_state_bytes"] or len(m.features)>m.params["max_microclusters"]
            or any(len(c.mean)!=m.dimension or c.mass<=0 or c.scatter<0 or c.last>m.time for c in m.features)
            or not set(m.groups)<=set(c.id for c in m.features)):
            raise ValueError("Invalid adaptive density checkpoint")
        return m
