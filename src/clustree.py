"""Bounded anytime fading CF tree with buffered interrupted insertions.

A deterministic node-visit budget models interruption; it is not a wall-clock
implementation of the original ClusTree scheduler. Balanced node splits use
farthest-seed partitioning. Buffered CFs are retained and optionally refined
during idle insertion work. No original samples or semantic labels are stored.
"""
from dataclasses import dataclass,field
import numpy as np
from .utils import vector

@dataclass
class CF:
    mass:float
    mean:np.ndarray
    scatter:float
    last:int

@dataclass
class Entry:
    id:int
    cf:CF
    child:object=None
    buffer:object=None

@dataclass
class Node:
    level:int
    entries:list=field(default_factory=list)

class ClusTree:
    MODES=("clustree",)
    def __init__(self,mode="clustree",fanout=4,radius=.4,decay=.005,insertion_budget=2,
                 idle_budget=8,max_depth=5,max_entries=256,max_state_bytes=268435456):
        if (mode not in self.MODES or int(fanout)!=fanout or fanout<2 or
            not np.isfinite(radius) or radius<=0 or not np.isfinite(decay) or decay<0 or
            int(insertion_budget)!=insertion_budget or insertion_budget<1 or
            int(idle_budget)!=idle_budget or idle_budget<0 or int(max_depth)!=max_depth or max_depth<0 or
            int(max_entries)!=max_entries or max_entries<1 or max_state_bytes<256):
            raise ValueError("Invalid ClusTree parameters")
        self.params=dict(mode=mode,fanout=int(fanout),radius=radius,decay=decay,insertion_budget=int(insertion_budget),
                         idle_budget=int(idle_budget),max_depth=int(max_depth),max_entries=int(max_entries),
                         max_state_bytes=max_state_bytes)
        self.root=Node(0);self.time=0;self.dimension=None;self.next_id=0;self.rejected=0
    def _aged(self,c,t):
        w=np.exp(-self.params["decay"]*(t-c.last))
        return CF(max(float(c.mass*w),np.finfo(float).tiny),c.mean.copy(),float(c.scatter*w),t)
    def _combine(self,a,b,t):
        if a is None:return self._aged(b,t) if b is not None else None
        if b is None:return self._aged(a,t)
        a=self._aged(a,t);b=self._aged(b,t);m=a.mass+b.mass;d=b.mean-a.mean
        return CF(m,a.mean+d*(b.mass/m),a.scatter+b.scatter+float(d@d)*(a.mass/m)*b.mass,t)
    def _aggregate(self,n,t):
        a=None
        for e in n.entries:a=self._combine(a,e.cf,t)
        return a
    def _entry(self,c,child=None):
        e=Entry(self.next_id,c,child);self.next_id+=1;return e
    def _entries(self,n=None):
        n=self.root if n is None else n
        for e in n.entries:
            yield e
            if e.child is not None:yield from self._entries(e.child)
    def nbytes(self):
        # Conservative per-entry reservation includes a possible buffered CF.
        d=self.dimension or 0
        return 256+sum(384+16*d for _ in self._entries())
    def _summaries(self,n,depth):
        out=[]
        for e in n.entries:
            if e.child is None or depth==0:out.append((e.id,e.cf))
            else:
                if e.buffer is not None:out.append((e.id,e.buffer))
                out.extend(self._summaries(e.child,None if depth is None else depth-1))
        return out
    @property
    def components(self):return [i for i,c in self._summaries(self.root,None)]
    def cut(self,depth=None):
        if depth is not None and (int(depth)!=depth or depth<0):raise ValueError("Invalid cut depth")
        return [dict(id=i,mass=self._aged(c,self.time).mass,mean=c.mean.tolist(),
                     scatter=self._aged(c,self.time).scatter) for i,c in self._summaries(self.root,depth)]
    def _prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def predict(self,x,allow_new=True):
        x=self._prepare(x);s=self._summaries(self.root,None)
        if not s:return dict(id=None,new=True,score=None,probabilities=None)
        i,c=min(s,key=lambda q:(float(np.linalg.norm(x-q[1].mean)),q[0]))
        d=float(np.linalg.norm(x-c.mean));new=bool(allow_new and d>self.params["radius"])
        return dict(id=None if new else i,new=new,score=d,probabilities=None)
    def _split(self,n):
        e=n.entries
        a,b=max(((i,j) for i in range(len(e)) for j in range(i+1,len(e))),
                key=lambda q:float(np.linalg.norm(e[q[0]].cf.mean-e[q[1]].cf.mean)))
        left=[e[a]];right=[e[b]]
        for i,v in enumerate(e):
            if i in (a,b):continue
            da=float(np.linalg.norm(v.cf.mean-e[a].cf.mean));db=float(np.linalg.norm(v.cf.mean-e[b].cf.mean))
            (left if da<db or (da==db and len(left)<=len(right)) else right).append(v)
        n.entries=left
        return Node(n.level,right)
    def _insert(self,n,c,budget,split_allowed,stats):
        budget[0]-=1;stats["visits"]+=1
        if not n.entries:
            e=self._entry(c);n.entries.append(e);return e.id,None
        e=min(n.entries,key=lambda q:(float(np.linalg.norm(c.mean-q.cf.mean)),q.id))
        if n.level==0:
            merged=self._combine(e.cf,c,self.time)
            novel=float(np.linalg.norm(e.cf.mean-c.mean))>self.params["radius"]
            if novel and split_allowed:
                e=self._entry(c);n.entries.append(e)
            else:
                if novel:stats["capacity_merges"]+=1
                e.cf=merged
            j=e.id
        elif budget[0]<=0:
            e.buffer=self._combine(e.buffer,c,self.time);e.cf=self._combine(e.cf,c,self.time)
            stats["interrupted"]+=1
            return e.id,None
        else:
            pending=self._combine(e.buffer,c,self.time);e.buffer=None
            j,sibling=self._insert(e.child,pending,budget,split_allowed,stats)
            e.cf=self._aggregate(e.child,self.time)
            if sibling is not None:n.entries.append(self._entry(self._aggregate(sibling,self.time),sibling))
        if len(n.entries)>self.params["fanout"]:
            stats["splits"]+=1;return j,self._split(n)
        return j,None
    def _room(self,d):
        # One new leaf plus one entry per propagated split and a new root.
        extra=self.root.level+3
        return (self.root.level<self.params["max_depth"] and
                sum(1 for _ in self._entries())+extra<=self.params["max_entries"] and
                self.nbytes()+extra*(384+16*d)<=self.params["max_state_bytes"])
    def _place(self,c,budget,stats):
        j,sibling=self._insert(self.root,c,[budget],self._room(len(c.mean)),stats)
        if sibling is not None:
            old=self.root;self.root=Node(old.level+1,[
                self._entry(self._aggregate(old,self.time),old),
                self._entry(self._aggregate(sibling,self.time),sibling)])
        return j
    def _pop_buffer(self,n):
        for e in n.entries:
            if e.buffer is not None:
                c=e.buffer;e.buffer=None;e.cf=self._aggregate(e.child,self.time);return c
            if e.child is not None:
                c=self._pop_buffer(e.child)
                if c is not None:
                    e.cf=self._combine(self._aggregate(e.child,self.time),e.buffer,self.time);return c
        return None
    def observe(self,x,assignment=None):
        x=self._prepare(x);self.time+=1;self.dimension=len(x)
        stats=dict(visits=0,interrupted=0,splits=0,capacity_merges=0,flushed=0)
        if not self.root.entries and self.nbytes()+384+16*len(x)>self.params["max_state_bytes"]:
            self.rejected+=1;return dict(kind="capacity_reject",id=None,**stats)
        j=self._place(CF(1.,x.copy(),0.,self.time),self.params["insertion_budget"],stats)
        remaining=self.params["idle_budget"]
        # Each flush requires enough budget for a full root-to-leaf traversal.
        while remaining>=self.root.level+1:
            c=self._pop_buffer(self.root)
            if c is None:break
            before=stats["visits"];self._place(c,remaining,stats);stats["flushed"]+=1
            remaining-=max(1,stats["visits"]-before)
        # A buffered ID may have retired during refinement.
        if j not in self.components:j=self.predict(x,allow_new=False)["id"]
        assert self.nbytes()<=self.params["max_state_bytes"]
        return dict(kind="buffered_insert" if stats["interrupted"] else "insert",id=j,
                    root_mass=self._aggregate(self.root,self.time).mass,**stats)
    def snapshot(self):
        def cf(c):return None if c is None else dict(mass=c.mass,mean=c.mean.tolist(),scatter=c.scatter,last=c.last)
        def node(n):return dict(level=n.level,entries=[dict(id=e.id,cf=cf(e.cf),buffer=cf(e.buffer),
                          child=None if e.child is None else node(e.child)) for e in n.entries])
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,next_id=self.next_id,
                    rejected=self.rejected,root=node(self.root))
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","next_id","rejected"):setattr(m,k,s[k])
        def cf(c):return None if c is None else CF(c["mass"],vector(c["mean"]),c["scatter"],c["last"])
        def node(n):return Node(n["level"],[Entry(e["id"],cf(e["cf"]),
                        None if e["child"] is None else node(e["child"]),cf(e["buffer"])) for e in n["entries"]])
        m.root=node(s["root"])
        if (m.nbytes()>m.params["max_state_bytes"] or m.root.level>m.params["max_depth"] or
            sum(1 for _ in m._entries())>m.params["max_entries"]):raise ValueError("Invalid ClusTree checkpoint")
        return m
