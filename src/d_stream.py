"""Finite-domain D-Stream density-only control.

Uses the density thresholds and sporadic-grid rule in Tu & Chen (2009),
https://www.cse.wustl.edu/~yixin.chen/public/cluster.pdf, eqs. 16, 37, 38.
Macro extraction recomputes dense face-connected groups and assigns
transitional neighbors, not the attraction-based 2009 extension.
"""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .stream_grid import Cell
from .utils import vector

class DStream:
    MODES=("d_stream",)
    def __init__(self,mode="d_stream",lower=(-5.,-5.),upper=(5.,5.),bins=10,
                 decay_factor=.998,Cm=3.,Cl=.8,maintenance=None,
                 max_cells=4096,max_state_bytes=268435456):
        self.lower=vector(lower);self.upper=vector(upper)
        if isinstance(bins,int):bins=[bins]*len(self.lower)
        if (mode not in self.MODES or self.upper.shape!=self.lower.shape or np.any(self.upper<=self.lower)
            or len(bins)!=len(self.lower) or any(not isinstance(b,int) or b<1 for b in bins)
            or not 0<decay_factor<1 or not 0<Cl<1<Cm or max_cells<1 or max_state_bytes<256):
            raise ValueError("Invalid finite grid configuration")
        self.bins=np.array(bins,dtype=np.int64);self.N=math.prod(bins)
        if not Cm<self.N or self.N>10**12:raise ValueError("Finite grid count must exceed Cm and fit supported range")
        self.dense=Cm/(self.N*(1-decay_factor));self.sparse=Cl/(self.N*(1-decay_factor))
        gap=max(1,math.floor(math.log(max(Cl/Cm,(self.N-Cm)/(self.N-Cl)))/math.log(decay_factor)))
        if maintenance is None:maintenance=gap
        if not isinstance(maintenance,int) or maintenance<1:raise ValueError("Invalid maintenance interval")
        self.params=dict(mode=mode,lower=self.lower.tolist(),upper=self.upper.tolist(),bins=list(bins),
                         decay_factor=decay_factor,Cm=Cm,Cl=Cl,maintenance=maintenance,
                         max_cells=max_cells,max_state_bytes=max_state_bytes)
        self.cells={};self.groups={};self.time=0;self.next_id=0;self.next_group=0;self.rejected=0
    @property
    def components(self):return sorted(set(self.groups.values()))
    def nbytes(self):return 256+sum(192+8*len(k) for k in self.cells)
    def key(self,x):
        x=vector(x)
        if x.shape!=self.lower.shape:raise ValueError("Dimension changed")
        if np.any(x<self.lower) or np.any(x>self.upper):return None
        return tuple(map(int,np.minimum(self.bins-1,np.floor((x-self.lower)/(self.upper-self.lower)*self.bins))))
    def mass(self,c,t):return c.density*self.params["decay_factor"]**(t-c.last)
    def sporadic_threshold(self,last,t):
        lam=self.params["decay_factor"]
        return -self.sparse*np.expm1((t-last+1)*np.log(lam))
    def category(self,c,t):
        d=self.mass(c,t)
        return "dense" if d>=self.dense else "sparse" if d<=self.sparse else "transitional"
    def neighbors(self,k):
        for i,b in enumerate(self.bins):
            for s in (-1,1):
                q=list(k);q[i]+=s
                if 0<=q[i]<b:yield tuple(q)
    def predict(self,x,allow_new=True):
        k=self.key(x)
        c=self.cells.get(k);j=None if c is None else self.groups.get(c.id)
        if j is not None:return dict(id=j,new=False,score=0.,probabilities=None)
        if not allow_new and k is not None:
            eligible=[(sum((a-b)**2 for a,b in zip(q,k)),self.groups[c.id]) for q,c in self.cells.items() if c.id in self.groups]
            if eligible:
                d,j=min(eligible);return dict(id=j,new=False,score=float(d),probabilities=None)
        return dict(id=None,new=True,score=None,probabilities=None)
    def maintain(self):
        old=self.groups;retired=[]
        for k,c in list(self.cells.items()):
            if self.mass(c,self.time)<self.sporadic_threshold(c.last,self.time):
                retired.append(c.id);del self.cells[k]
        dense={k for k,c in self.cells.items() if self.category(c,self.time)=="dense"}
        seen=set();blocks=[]
        for k in sorted(dense):
            if k in seen:continue
            todo=[k];seen.add(k);block=[]
            while todo:
                q=todo.pop();block.append(q)
                for v in self.neighbors(q):
                    if v in dense and v not in seen:seen.add(v);todo.append(v)
            blocks.append(block)
        old_ids=sorted(set(old.values()));votes=np.zeros((len(old_ids),len(blocks)),int)
        idx={j:i for i,j in enumerate(old_ids)}
        for b,block in enumerate(blocks):
            for k in block:
                j=old.get(self.cells[k].id)
                if j is not None:votes[idx[j],b]+=1
        mapping={}
        if votes.size:
            rows,cols=linear_sum_assignment(-votes)
            mapping={int(b):old_ids[a] for a,b in zip(rows,cols) if votes[a,b]>0}
        groups={}
        for b,block in enumerate(blocks):
            if b not in mapping:mapping[b]=self.next_group;self.next_group+=1
            for k in block:groups[self.cells[k].id]=mapping[b]
        # Sparse cells are not assigned; transitional cells may attach to a
        # dense neighbor but cannot join two independently dense components.
        for k,c in sorted(self.cells.items()):
            if self.category(c,self.time)!="transitional":continue
            adj=[self.cells[v] for v in self.neighbors(k) if v in dense]
            if adj:groups[c.id]=groups[max(adj,key=lambda a:(self.mass(a,self.time),-a.id)).id]
        self.groups=groups
        return retired,sorted(set(old.values())-set(groups.values()))
    def observe(self,x,assignment=None):
        k=self.key(x);self.time+=1;p=self.params
        c=self.cells.get(k)
        if k is None:kind="outside_domain";self.rejected+=1
        elif c is not None:
            c.density=self.mass(c,self.time)+1.;c.last=self.time;kind="reinforce"
        elif len(self.cells)>=p["max_cells"] or self.nbytes()+192+8*len(k)>p["max_state_bytes"]:
            kind="capacity_reject";self.rejected+=1
        else:
            c=Cell(self.next_id,k,1.,self.time);self.next_id+=1;self.cells[k]=c;kind="grid_birth"
        retired=[];groups=[]
        if self.time%p["maintenance"]==0:retired,groups=self.maintain()
        assert self.nbytes()<=p["max_state_bytes"]
        return dict(kind=kind,id=None if c is None else self.groups.get(c.id),
                    grid_id=None if c is None else c.id,category=None if c is None else self.category(c,self.time),
                    retired_grids=retired,retired_groups=groups)
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,rejected=self.rejected,next_id=self.next_id,next_group=self.next_group,
                    groups=sorted([k,v] for k,v in self.groups.items()),
                    cells=[dict(id=c.id,key=list(c.key),density=c.density,last=c.last) for c in sorted(self.cells.values(),key=lambda c:c.id)])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","rejected","next_id","next_group"):setattr(m,k,s[k])
        m.groups=dict(s["groups"])
        m.cells={tuple(c["key"]):Cell(c["id"],tuple(c["key"]),c["density"],c["last"]) for c in s["cells"]}
        if m.nbytes()>m.params["max_state_bytes"] or len(m.cells)>m.params["max_cells"] or not set(m.groups)<=set(c.id for c in m.cells.values()):
            raise ValueError("Invalid D-Stream checkpoint")
        return m
