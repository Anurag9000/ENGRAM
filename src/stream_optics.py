"""Bounded streaming OPTICS with incremental neighborhood/core distances.

Insertions and expirations update the exact distance matrix and only affected
core distances. Reachability ordering is recomputed from maintained core
distances on a declared maintenance schedule (not a repeated sklearn fit).
DBSCAN-style epsilon extraction is explicit; stable macro IDs use overlap.
"""
import heapq
import numpy as np
from .utils import vector
from .evolving_graph import RollingDistances,match_groups

def optics_order(D,core,max_eps):
    n=len(D);seen=np.zeros(n,bool);reach=np.full(n,np.inf);ordering=[]
    def expand(i,heap):
        seen[i]=True;ordering.append(i)
        if not np.isfinite(core[i]):return
        for j in np.flatnonzero((D[i]<=max_eps)&~seen):
            value=max(core[i],D[i,j])
            if value<reach[j]:
                reach[j]=value;heapq.heappush(heap,(float(value),int(j)))
    for start in range(n):
        if seen[start]:continue
        heap=[];expand(start,heap)
        while heap:
            r,i=heapq.heappop(heap)
            if not seen[i] and r==reach[i]:expand(i,heap)
    return np.array(ordering,int),reach

def epsilon_partition(order,reach,core,eps):
    labels=np.full(len(order),-1,int);next_id=0;current=-1
    for i in order:
        if reach[i]>eps:
            if core[i]<=eps:current=next_id;next_id+=1
            else:current=-1
        labels[i]=current
    return labels

class StreamingOPTICS:
    MODES=("optics_stream",)
    def __init__(self,mode="optics_stream",window_size=128,min_samples=5,max_eps=1.,
                 cluster_eps=.5,maintenance=1,max_state_bytes=268435456):
        if (mode not in self.MODES or not np.isfinite([max_eps,cluster_eps]).all()
            or not 0<cluster_eps<=max_eps or not 2<=min_samples<=window_size
            or maintenance<1 or max_state_bytes<256):
            raise ValueError("Invalid streaming OPTICS")
        self.params=dict(mode=mode,window_size=window_size,min_samples=min_samples,
                         max_eps=max_eps,cluster_eps=cluster_eps,maintenance=maintenance,max_state_bytes=max_state_bytes)
        self.graph=RollingDistances(window_size);self.core={};self.reach={};self.order=[]
        self.groups={};self.next_group=0;self.time=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return sorted(set(self.groups.values()))
    def nbytes(self):return 256+self.graph.nbytes()+64*(len(self.core)+len(self.reach)+len(self.groups))+8*len(self.order)
    def prepare(self,x):
        x=vector(x);w=self.params["window_size"]
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        if 384+8*w*(len(x)+w+30)>self.params["max_state_bytes"]:raise MemoryError("OPTICS graph exceeds byte budget")
        return x
    def predict(self,x,allow_new=True):
        x=self.prepare(x);pairs=[(float(np.linalg.norm(x-v)),self.groups[j])
                                 for j,v in zip(self.graph.ids,self.graph.x) if j in self.groups]
        if not pairs:return dict(id=None,new=True,score=None,probabilities=None)
        d,j=min(pairs);new=bool(allow_new and d>self.params["cluster_eps"])
        return dict(id=None if new else j,new=new,score=d,probabilities=None)
    def _core(self,i):
        p=self.params;row=self.graph.D[i];m=p["min_samples"]
        if len(row)<m:return None
        v=float(np.partition(row,m-1)[m-1])
        return v if v<=p["max_eps"] else None
    def _maintain(self):
        core=np.array([np.inf if self.core[j] is None else self.core[j] for j in self.graph.ids])
        order,reach=optics_order(self.graph.D,core,self.params["max_eps"])
        labels=epsilon_partition(order,reach,core,self.params["cluster_eps"])
        self.order=[self.graph.ids[i] for i in order]
        self.reach={j:float(v) if np.isfinite(v) else None for j,v in zip(self.graph.ids,reach)}
        self.groups,self.next_group=match_groups(self.graph.ids,labels,self.groups,self.next_group)
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;a=self.predict(x) if assignment is None else assignment
        id=self.time;self.time+=1;self.dimension=len(x);old=set(self.groups.values())
        removed,neighbors=self.graph.insert(x,id)
        if removed is not None:
            self.core.pop(removed,None);self.reach.pop(removed,None);self.groups.pop(removed,None)
            if removed in self.order:self.order.remove(removed)
        affected={len(self.graph.ids)-1}
        affected.update(int(i) for i in np.flatnonzero(self.graph.D[-1]<=p["max_eps"]))
        affected.update(i for i,j in enumerate(self.graph.ids) if neighbors.get(j,np.inf)<=p["max_eps"])
        # Core distances outside these exact neighborhoods cannot change.
        for i in affected:self.core[self.graph.ids[i]]=self._core(i)
        if a["id"] in self.groups.values():self.groups[id]=a["id"]
        if self.time%p["maintenance"]==0 or not self.order:self._maintain()
        assert self.nbytes()<=p["max_state_bytes"]
        return dict(kind="optics_update",id=self.groups.get(id),evicted=removed,
                    core_updates=len(affected),core_distance=self.core[id],
                    retired_groups=sorted(old-set(self.groups.values())))
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,
                    next_group=self.next_group,graph=self.graph.snapshot(),
                    core=sorted([k,v] for k,v in self.core.items()),reach=sorted([k,v] for k,v in self.reach.items()),
                    groups=sorted([k,v] for k,v in self.groups.items()),order=self.order[:])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","next_group"):setattr(m,k,s[k])
        m.graph=RollingDistances.restore(s["graph"])
        m.core=dict(s["core"]);m.reach=dict(s["reach"]);m.groups=dict(s["groups"]);m.order=list(s["order"])
        if (m.nbytes()>m.params["max_state_bytes"] or set(m.core)!=set(m.graph.ids)
            or not set(m.reach)<=set(m.graph.ids) or not set(m.groups)<=set(m.graph.ids)):
            raise ValueError("Invalid streaming OPTICS checkpoint")
        return m
