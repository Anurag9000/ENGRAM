"""Resource-bounded GSOM control with spread-factor growth and smoothing.

Uses Euclidean accumulated winner error, four-neighbor lattice growth,
interior error redistribution and a declared growth/smoothing schedule.
The deterministic initial four observations and extrapolation fallback are
explicit implementation choices, not claims of original-paper replication.
"""
from dataclasses import dataclass
import numpy as np
from .utils import vector

@dataclass
class MapNode:
    id:int
    coord:tuple
    center:np.ndarray
    error:float=0.
    support:int=0

class GrowingSOM:
    MODES=("growing_som",)
    def __init__(self,mode="growing_som",spread_factor=.5,rate=.1,sigma=1.,
                 smoothing_rate=.02,smoothing_sigma=.5,growth_steps=1000,
                 error_distribution=.5,max_components=128,max_state_bytes=268435456):
        v=np.array([spread_factor,rate,sigma,smoothing_rate,smoothing_sigma,error_distribution],float)
        if (mode not in self.MODES or not np.isfinite(v).all() or not 0<spread_factor<1
            or not 0<rate<=1 or not 0<smoothing_rate<=1 or min(sigma,smoothing_sigma)<=0
            or not 0<=error_distribution<=1 or growth_steps<4 or max_components<4 or max_state_bytes<256):
            raise ValueError("Invalid GSOM configuration")
        self.params=dict(mode=mode,spread_factor=spread_factor,rate=rate,sigma=sigma,
                         smoothing_rate=smoothing_rate,smoothing_sigma=smoothing_sigma,
                         growth_steps=growth_steps,error_distribution=error_distribution,
                         max_components=max_components,max_state_bytes=max_state_bytes)
        self.components=[];self.time=0;self.dimension=None;self.rejected=0
    def nbytes(self):return 256+sum(160+c.center.nbytes for c in self.components)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        if 256+4*(160+x.nbytes)>self.params["max_state_bytes"]:raise MemoryError("Initial lattice exceeds cap")
        return x
    def _insert(self,coord,x):
        if (len(self.components)>=self.params["max_components"] or
            self.nbytes()+160+x.nbytes>self.params["max_state_bytes"]):return None
        c=MapNode(len(self.components),tuple(coord),x.copy())
        self.components.append(c);return c
    @staticmethod
    def adjacent(coord):
        r,c=coord
        return [(r-1,c),(r,c-1),(r,c+1),(r+1,c)]
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components or allow_new and len(self.components)<4:
            return {"id":None,"new":True,"score":None,"probabilities":None}
        score,c=min(((float(np.linalg.norm(x-c.center)),c) for c in self.components),
                    key=lambda a:(a[0],a[1].id))
        return {"id":c.id,"new":False,"score":score,"probabilities":None}
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params
        a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x)
        if len(self.components)<4:
            j=len(self.components);c=self._insert((j//2,j%2),x)
            if c is None:raise AssertionError("Initial reserve")
            c.support=1
            return {"kind":"birth","id":c.id,"inserted":[c.id],"phase":"initialization"}
        w=self.components[a["id"]];w.support+=1
        growing=self.time<=p["growth_steps"]
        threshold=-self.dimension*np.log(p["spread_factor"])
        if growing:w.error+=float(np.linalg.norm(x-w.center))
        lr=p["rate"] if growing else p["smoothing_rate"]
        sigma=p["sigma"] if growing else p["smoothing_sigma"]
        for c in self.components:
            dr=c.coord[0]-w.coord[0];dc=c.coord[1]-w.coord[1]
            c.center+=lr*np.exp(-(dr*dr+dc*dc)/(2*sigma*sigma))*(x-c.center)
        inserted=[];blocked=0
        if growing and w.error>=threshold:
            lookup={c.coord:c for c in self.components}
            sites=[q for q in self.adjacent(w.coord) if q not in lookup]
            if sites:
                # Interpolate between occupied adjacent sites, otherwise
                # extrapolate from the opposing winner neighbor.
                for q in sites:
                    others=[lookup[r].center for r in self.adjacent(q) if r in lookup and r!=w.coord]
                    opposite=(2*w.coord[0]-q[0],2*w.coord[1]-q[1])
                    if others:z=(w.center+np.mean(others,axis=0))/2
                    elif opposite in lookup:z=2*w.center-lookup[opposite].center
                    else:z=w.center.copy()
                    c=self._insert(q,z)
                    if c is None:blocked+=1
                    else:inserted.append(c.id)
                if inserted:w.error=0.
            else:
                w.error=threshold/2
                for q in self.adjacent(w.coord):
                    neighbor=lookup[q]
                    neighbor.error+=p["error_distribution"]*neighbor.error
        self.rejected+=blocked
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":"growth" if inserted else "reinforce","id":w.id,"inserted":inserted,
                "blocked_growth":blocked,"phase":"growth" if growing else "smoothing","threshold":float(threshold)}
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,
                    components=[dict(id=c.id,coord=list(c.coord),center=c.center.tolist(),error=c.error,support=c.support)
                                for c in self.components])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected"):setattr(m,k,s[k])
        m.components=[MapNode(c["id"],tuple(c["coord"]),vector(c["center"]),c["error"],c["support"]) for c in s["components"]]
        if (m.nbytes()>m.params["max_state_bytes"] or len(m.components)>m.params["max_components"]
            or [c.id for c in m.components]!=list(range(len(m.components)))
            or len(set(c.coord for c in m.components))!=len(m.components)
            or any(len(c.center)!=m.dimension or c.error<0 or c.support<0 for c in m.components)):
            raise ValueError("Invalid GSOM checkpoint")
        return m
