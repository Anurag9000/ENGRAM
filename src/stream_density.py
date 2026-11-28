"""Causal density microclusters and fixed-budget microcluster baselines.

denstream_cold is a cold-start adaptation: no initial DBSCAN batch. It retains
the fading CF, potential/outlier promotion, periodic DenStream pruning rule.
clustream_micro is the online microcluster stage; no offline macro K or
pyramidal history is implied. Both report microcluster IDs, not macro classes.
"""
from dataclasses import dataclass
import numpy as np
from .utils import vector

@dataclass
class Micro:
    id:int
    mass:float
    mean:np.ndarray
    m2:np.ndarray
    created:int
    last:int
    potential:bool=False
    def radius(self):
        return float(np.sqrt(max(0,self.m2.sum()/max(self.mass,1e-300))))
    def projected(self,x,factor=1.):
        w=self.mass*factor
        delta=x-self.mean
        return float(np.sqrt(max(0,(self.m2.sum()*factor+w/(w+1)*np.dot(delta,delta))/(w+1))))
    def add(self,x,t,factor=1.):
        self.mass*=factor;self.m2*=factor
        w=self.mass+1;d=x-self.mean
        self.mean+=d/w;self.m2+=d*(x-self.mean)
        self.mass=w;self.last=t
    def nbytes(self):return 128+self.mean.nbytes+self.m2.nbytes

class DensityStream:
    MODES=("denstream_cold","clustream_micro")
    def __init__(self,mode="denstream_cold",epsilon=.5,mu=5.,beta=.5,decay=.01,
                 max_microclusters=100,radius_factor=2.,initial_radius=.25,
                 stale_after=1000,max_state_bytes=268435456):
        if mode not in self.MODES or epsilon<=0 or mu<=0 or not 0<beta<=1 or decay<=0 or beta*mu<=1:
            raise ValueError("Invalid density parameters; beta*mu > 1 required")
        if max_microclusters<1 or radius_factor<=0 or initial_radius<=0 or stale_after<1 or max_state_bytes<128:
            raise ValueError("Invalid microcluster bounds")
        self.params=dict(mode=mode,epsilon=epsilon,mu=mu,beta=beta,decay=decay,
              max_microclusters=max_microclusters,radius_factor=radius_factor,initial_radius=initial_radius,
              stale_after=stale_after,max_state_bytes=max_state_bytes)
        self.components=[];self.time=0;self.next_id=0;self.dimension=None;self.rejected=0
        self.period=int(np.ceil(np.log2(beta*mu/(beta*mu-1))/decay))
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def nbytes(self):return 128+sum(c.nbytes() for c in self.components)
    def fade(self,c,t):return 2**(-self.params["decay"]*(t-c.last))
    def _nearest(self,x,cs):
        if not cs:return None
        return min(cs,key=lambda c:float(np.linalg.norm(x-c.mean)))
    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params
        c=None;new=True
        if p["mode"]=="denstream_cold":
            # Try nearest potential cluster, then nearest outlier cluster.
            for role in (True,False):
                q=self._nearest(x,[q for q in self.components if q.potential==role])
                if q is not None and q.projected(x,self.fade(q,self.time+1))<=p["epsilon"]:
                    c=q;new=False;break
        else:
            q=self._nearest(x,self.components)
            if q is not None:
                radius=p["initial_radius"] if q.mass<=1 else p["radius_factor"]*max(q.radius(),1e-12)
                if np.linalg.norm(x-q.mean)<=radius:c=q;new=False
        if not allow_new and c is None:c=self._nearest(x,self.components);new=c is None
        return {"id":None if c is None else c.id,"new":bool(new),"score":None if c is None else float(np.linalg.norm(x-c.mean)),
                "probabilities":None}
    def _new(self,x):
        if self.nbytes()+128+2*x.nbytes>self.params["max_state_bytes"]:return None
        c=Micro(self.next_id,1.,x.copy(),np.zeros_like(x),self.time,self.time,self.params["mode"]=="clustream_micro")
        self.next_id+=1;self.components.append(c);return c
    def _combine(self,a,b):
        w=a.mass+b.mass;delta=b.mean-a.mean
        a.m2+=b.m2+a.mass*b.mass/w*delta**2
        a.mean+=delta*b.mass/w;a.mass=w
        a.created=min(a.created,b.created);a.last=max(a.last,b.last)
        self.components.remove(b)
        return {"survivor":a.id,"retired":b.id}
    def _room(self):
        p=self.params
        if len(self.components)<p["max_microclusters"]:return None
        stale=[c for c in self.components if self.time-c.last>=p["stale_after"]]
        if stale:
            c=min(stale,key=lambda c:c.last);self.components.remove(c)
            return {"retired":c.id,"reason":"stale"}
        if len(self.components)<2:return None
        _,a,b=min((float(np.linalg.norm(a.mean-b.mean)),a.id,b.id) for i,a in enumerate(self.components) for b in self.components[i+1:])
        a=next(c for c in self.components if c.id==a);b=next(c for c in self.components if c.id==b)
        return self._combine(a,b)
    def _prune(self):
        p=self.params
        if self.time%self.period:return []
        kept=[];retired=[]
        for c in self.components:
            w=c.mass*self.fade(c,self.time)
            if c.potential:threshold=p["beta"]*p["mu"]
            else:
                # DenStream outlier CF threshold xi(t, t0).
                ln=-p["decay"]*np.log(2)
                threshold=np.expm1(ln*(self.time-c.created+self.period))/np.expm1(ln*self.period)
            if w<threshold:retired.append(c.id)
            else:kept.append(c)
        self.components=kept
        return retired
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x);p=self.params;detail=None
        if a["new"]:
            if p["mode"]=="clustream_micro":detail=self._room()
            if len(self.components)>=p["max_microclusters"]:c=None
            else:c=self._new(x)
            if c is None:self.rejected+=1;event={"kind":"capacity_reject","id":None}
            else:event={"kind":"birth","id":c.id}
        else:
            c=next(c for c in self.components if c.id==a["id"])
            c.add(x,self.time,self.fade(c,self.time) if p["mode"]=="denstream_cold" else 1.)
            event={"kind":"reinforce","id":c.id}
        if detail:event["maintenance"]=detail
        if p["mode"]=="denstream_cold":
            if c is not None and not c.potential and c.mass>=p["beta"]*p["mu"]:
                c.potential=True;event["promoted"]=True
            retired=self._prune();event["retired"]=retired
            if c is not None:
                event["microcluster_role"]="potential" if c.potential else "outlier"
                if c.id in retired:event["id"]=None
        assert self.nbytes()<=p["max_state_bytes"]
        return event
    def macro(self,epsilon=None):
        """DenStream-style connectivity of potential cores; evaluator only.

        Core neighborhoods: faded mass sum >= mu within epsilon. Direct
        reachability uses center separation plus overlapping radii.
        """
        p=self.params
        if p["mode"]!="denstream_cold":raise ValueError("Only DenStream macro graph")
        cs=[c for c in self.components if c.potential];e=p["epsilon"] if epsilon is None else epsilon
        if not cs:return {}
        centers=np.stack([c.mean for c in cs])
        from scipy.spatial.distance import cdist
        d=cdist(centers,centers)
        r=np.array([c.radius() for c in cs])
        masses=np.array([c.mass*self.fade(c,self.time) for c in cs])
        core=(d<=e)@masses>=p["mu"]
        neighbors=(d<=2*e)&(d<=r[:,None]+r[None,:])
        labels=np.full(len(cs),-1,int);k=0
        for i in range(len(cs)):
            if not core[i] or labels[i]>=0:continue
            todo=[i];labels[i]=k
            while todo:
                j=todo.pop()
                for q in np.flatnonzero(neighbors[j]& (labels<0)):
                    labels[q]=k
                    if core[q]:todo.append(q)
            k+=1
        return {str(c.id):int(z) for c,z in zip(cs,labels)}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"mass":c.mass,"mean":c.mean.tolist(),"m2":c.m2.tolist(),
                               "created":c.created,"last":c.last,"potential":c.potential} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","next_id","dimension","rejected"):setattr(m,k,s[k])
        m.components=[Micro(c["id"],c["mass"],np.array(c["mean"]),np.array(c["m2"]),c["created"],c["last"],c["potential"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds budget")
        return m
