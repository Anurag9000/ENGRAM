"""Causal topological prototype controls. Fixed SOM has a declared grid;
growing grid is a bounded threshold variant, not the published GSOM."""
import numpy as np
from .competitive import Node
from .utils import vector

class CompetitiveMap:
    MODES=("som","growing_som_grid","competitive_hebbian")
    def __init__(self,mode="som",rows=2,cols=3,k=6,rate=.1,sigma=1.,
                 growth_threshold=2.,max_components=128,max_state_bytes=268435456,
                 edge_max_age=50):
        if mode not in self.MODES or min(rows,cols,k,max_components,edge_max_age)<1 or not 0<rate<=1 or sigma<=0 or growth_threshold<=0 or max_state_bytes<128:
            raise ValueError("Invalid map configuration")
        warm=rows*cols if mode=="som" else k if mode=="competitive_hebbian" else 2
        if warm>max_components:raise ValueError("Initial map exceeds capacity")
        self.params=dict(mode=mode,rows=rows,cols=cols,k=k,rate=rate,sigma=sigma,growth_threshold=growth_threshold,
                         max_components=max_components,max_state_bytes=max_state_bytes,edge_max_age=edge_max_age)
        self.warm=warm;self.components=[];self.coords={};self.edges={};self.time=0;self.dimension=None;self.rejected=0
    def nbytes(self):
        return 128+sum(c.nbytes() for c in self.components)+64*len(self.coords)+48*len(self.edges)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def distance(self,x,c):return float(np.sum((x-c.center)**2))
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components or allow_new and len(self.components)<self.warm:
            return {"id":None,"new":True,"score":None,"probabilities":None}
        c=min(self.components,key=lambda c:(self.distance(x,c),c.id))
        return {"id":c.id,"new":False,"score":self.distance(x,c),"probabilities":None}
    def _new(self,x,coord=None):
        c=Node(len(self.components),x.copy())
        extra=c.nbytes()+(64 if coord is not None else 0)
        if len(self.components)>=self.params["max_components"] or self.nbytes()+extra>self.params["max_state_bytes"]:return None
        self.components.append(c)
        if coord is not None:self.coords[c.id]=tuple(coord)
        return c
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x)
        if a["new"]:
            i=len(self.components)
            coord=(i//p["cols"],i%p["cols"]) if p["mode"]=="som" else (0,i) if p["mode"]=="growing_som_grid" else None
            c=self._new(x,coord)
            if c is None:self.rejected+=1;return {"kind":"capacity_reject","id":None}
            return {"kind":"birth","id":c.id}
        w=self.components[a["id"]];w.n+=1
        event={"kind":"reinforce","id":w.id}
        if p["mode"]=="competitive_hebbian":
            other=[c for c in self.components if c.id!=w.id]
            for e in list(self.edges):
                if w.id in e:self.edges[e]+=1
            self.edges={e:v for e,v in self.edges.items() if v<=p["edge_max_age"]}
            if other:
                second=min(other,key=lambda c:(self.distance(x,c),c.id))
                edge=tuple(sorted((w.id,second.id)))
                if edge in self.edges or self.nbytes()+48<=p["max_state_bytes"]:self.edges[edge]=0
            w.center+=p["rate"]*(x-w.center)
        else:
            w.error+=self.distance(x,w)
            u=np.asarray(self.coords[w.id])
            for c in self.components:
                dist=np.sum((u-np.asarray(self.coords[c.id]))**2)
                c.center+=p["rate"]*np.exp(-dist/(2*p["sigma"]**2))*(x-c.center)
            if p["mode"]=="growing_som_grid" and w.error>=p["growth_threshold"]:
                r,s=self.coords[w.id];occupied=set(self.coords.values())
                sites=[q for q in ((r-1,s),(r,s-1),(r,s+1),(r+1,s)) if q not in occupied]
                if sites:
                    c=self._new(x,sites[0])
                    if c is not None:
                        event["inserted"]=c.id;w.error=0.
        assert self.nbytes()<=p["max_state_bytes"]
        return event
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"center":c.center.tolist(),"n":c.n,"error":c.error} for c in self.components],
                "coords":[[i,*q] for i,q in sorted(self.coords.items())],
                "edges":[[i,j,v] for (i,j),v in sorted(self.edges.items())]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.components=[Node(c["id"],np.array(c["center"]),c["n"],c["error"]) for c in s["components"]]
        m.coords={i:(r,c) for i,r,c in s["coords"]};m.edges={(i,j):v for i,j,v in s["edges"]}
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds cap")
        return m
