"""Persistent binary clustering-feature hierarchy, no fixed semantic K.

Greedy nearest-child descent, exact leaf/internal sufficient statistics,
new branch insertion on novelty and optional sibling consolidation.
An existing leaf is not retrospectively partitioned without retained data.
"""
from dataclasses import dataclass
import numpy as np
from .utils import vector

@dataclass
class Branch:
    id:int
    n:int
    mean:np.ndarray
    scatter:float
    left:object=None
    right:object=None
    @property
    def leaf(self):return self.left is None

class OnlineHierarchy:
    MODES=("online_hierarchy",)
    def __init__(self,mode="online_hierarchy",radius=.5,merge_radius=None,max_leaves=128,max_state_bytes=268435456):
        if (mode not in self.MODES or not np.isfinite(radius) or radius<=0 or
            (merge_radius is not None and (not np.isfinite(merge_radius) or not 0<merge_radius<=radius))
            or max_leaves<1 or max_state_bytes<256):
            raise ValueError("Invalid online hierarchy configuration")
        self.params=dict(mode=mode,radius=radius,merge_radius=merge_radius,max_leaves=max_leaves,max_state_bytes=max_state_bytes)
        self.root=None;self.time=0;self.dimension=None;self.next_id=0;self.rejected=0
    def nodes(self):
        todo=[] if self.root is None else [self.root];out=[]
        while todo:
            c=todo.pop();out.append(c)
            if not c.leaf:todo.extend([c.right,c.left])
        return out
    @property
    def components(self):return [c.id for c in self.nodes() if c.leaf]
    def nbytes(self):return 256+sum(160+c.mean.nbytes for c in self.nodes())
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _new(self,x):
        c=Branch(self.next_id,1,x.copy(),0.);self.next_id+=1;return c
    @staticmethod
    def _distance(x,c):return float(np.linalg.norm(x-c.mean))
    def _path(self,x):
        if self.root is None:return []
        path=[self.root]
        while not path[-1].leaf:
            c=path[-1];path.append(min((c.left,c.right),key=lambda q:(self._distance(x,q),q.id)))
        return path
    @staticmethod
    def _combine(c,a,b):
        c.n=a.n+b.n;delta=b.mean-a.mean
        c.mean=a.mean+delta*(b.n/c.n)
        c.scatter=a.scatter+b.scatter+float(np.dot(delta,delta))*a.n*b.n/c.n
    def predict(self,x,allow_new=True):
        x=self.prepare(x);path=self._path(x)
        if not path:return dict(id=None,new=True,score=None,probabilities=None)
        c=path[-1];d=self._distance(x,c);new=bool(allow_new and d>self.params["radius"])
        return dict(id=None if new else c.id,new=new,score=d,probabilities=None)
    def _cut(self,node,threshold,out):
        if node.leaf or np.sqrt(node.scatter/node.n)<=threshold:out.append(node.id);return
        self._cut(node.left,threshold,out);self._cut(node.right,threshold,out)
    def cut(self,threshold):
        if threshold<0 or not np.isfinite(threshold):raise ValueError("Invalid cut")
        out=[]
        if self.root is not None:self._cut(self.root,threshold,out)
        return out
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;path=self._path(x)
        self.time+=1;self.dimension=len(x);retired=[]
        if not path:
            if self.nbytes()+160+x.nbytes>p["max_state_bytes"]:
                self.rejected+=1;return dict(kind="capacity_reject",id=None)
            self.root=self._new(x);return dict(kind="birth",id=self.root.id)
        c=path[-1];d=self._distance(x,c)
        if d>p["radius"]:
            if len(self.components)>=p["max_leaves"] or self.nbytes()+2*(160+x.nbytes)>p["max_state_bytes"]:
                self.rejected+=1;return dict(kind="capacity_reject",id=None)
            b=self._new(x);parent=Branch(self.next_id,0,x.copy(),0.,c,b);self.next_id+=1
            self._combine(parent,c,b)
            if len(path)==1:self.root=parent
            elif path[-2].left is c:path[-2].left=parent
            else:path[-2].right=parent
            ancestors=path[:-1]+[parent];j=b.id;kind="branch_birth"
        else:
            c.n+=1;delta=x-c.mean;c.mean+=delta/c.n;c.scatter+=float(np.dot(delta,x-c.mean))
            ancestors=path[:-1];j=c.id;kind="reinforce"
        for a in reversed(ancestors):
            self._combine(a,a.left,a.right)
            if p["merge_radius"] is not None and a.left.leaf and a.right.leaf and np.sqrt(a.scatter/a.n)<=p["merge_radius"]:
                kids=[a.left.id,a.right.id];retired.extend(kids)
                if j in kids:j=a.id
                a.left=None;a.right=None
        assert self.nbytes()<=p["max_state_bytes"]
        return dict(kind=kind,id=j,retired=retired)
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,next_id=self.next_id,
                    root=None if self.root is None else self.root.id,
                    nodes=[dict(id=c.id,n=c.n,mean=c.mean.tolist(),scatter=c.scatter,
                                left=None if c.leaf else c.left.id,right=None if c.leaf else c.right.id) for c in self.nodes()])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","next_id"):setattr(m,k,s[k])
        nodes={v["id"]:Branch(v["id"],v["n"],vector(v["mean"]),v["scatter"]) for v in s["nodes"]}
        for v in s["nodes"]:
            if v["left"] is not None:nodes[v["id"]].left=nodes[v["left"]];nodes[v["id"]].right=nodes[v["right"]]
        m.root=None if s["root"] is None else nodes[s["root"]]
        if m.nbytes()>m.params["max_state_bytes"] or len(m.components)>m.params["max_leaves"]:raise ValueError("Invalid hierarchy checkpoint")
        return m
