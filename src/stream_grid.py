"""Sparse fading density-grid clustering with causal macro connectivity.

A D-Stream-inspired variant with fixed grid width, fixed density thresholds,
periodic maintenance and resource-bounded cells. It does not infer the total
finite grid count or reproduce the original sporadic-grid deletion criterion.
"""
from dataclasses import dataclass
import numpy as np
from .utils import vector

@dataclass
class Cell:
    id:int
    key:tuple
    density:float
    last:int
    def nbytes(self):return 128+8*len(self.key)

class GridStream:
    MODES=("d_stream_sparse","d_stream_sparse_micro")
    def __init__(self,mode="d_stream_sparse",width=.25,decay=.01,dense=3.,sparse=.1,
                 maintenance=20,max_cells=4096,max_state_bytes=268435456):
        if mode not in self.MODES or min(width,decay,dense,sparse)<=0 or sparse>=dense or min(maintenance,max_cells)<1 or max_state_bytes<128:
            raise ValueError("Invalid grid parameters")
        self.params=dict(mode=mode,width=width,decay=decay,dense=dense,sparse=sparse,
                         maintenance=maintenance,max_cells=max_cells,max_state_bytes=max_state_bytes)
        self.cells={};self.groups={};self.time=0;self.dimension=None;self.next_id=0;self.next_group=0;self.rejected=0
    @property
    def components(self):
        if self.params["mode"]=="d_stream_sparse_micro":return list(self.cells.values())
        return sorted(set(self.groups.values()))
    def nbytes(self):return 128+sum(c.nbytes() for c in self.cells.values())+48*len(self.groups)
    def key(self,x):
        z=vector(x)
        if self.dimension not in (None,len(z)):raise ValueError("Dimension changed")
        return tuple(int(a) for a in np.floor(z/self.params["width"]))
    def mass(self,c,t):return c.density*2**(-self.params["decay"]*(t-c.last))
    def neighbors(self,k):
        for i in range(len(k)):
            for d in (-1,1):
                q=list(k);q[i]+=d;yield tuple(q)
    def predict(self,x,allow_new=True):
        k=self.key(x);c=self.cells.get(k)
        if c is not None:
            j=c.id if self.params["mode"]=="d_stream_sparse_micro" else self.groups.get(c.id)
            return {"id":j,"new":False,"score":0.,"probabilities":None}
        if not allow_new and self.cells:
            # Nearest occupied grid, not an automatic new cell on frozen probes.
            q=min(self.cells,key=lambda q:sum((a-b)**2 for a,b in zip(k,q)))
            c=self.cells[q];j=c.id if self.params["mode"]=="d_stream_sparse_micro" else self.groups.get(c.id)
            return {"id":j,"new":False,"score":float(sum((a-b)**2 for a,b in zip(k,q))),"probabilities":None}
        return {"id":None,"new":True,"score":None,"probabilities":None}
    def _maintain(self):
        p=self.params
        retired=[c.id for c in self.cells.values() if self.mass(c,self.time)<p["sparse"]]
        removed=set(retired)
        self.cells={k:c for k,c in self.cells.items() if c.id not in removed}
        if p["mode"]=="d_stream_sparse_micro":return retired
        dense={k for k,c in self.cells.items() if self.mass(c,self.time)>=p["dense"]}
        seen=set();groups={};used=set()
        for root in sorted(dense):
            if root in seen:continue
            todo=[root];seen.add(root);members=[]
            while todo:
                k=todo.pop();members.append(k)
                for q in self.neighbors(k):
                    if q in dense and q not in seen:seen.add(q);todo.append(q)
            votes={}
            for k in members:
                old=self.groups.get(self.cells[k].id)
                if old is not None and old not in used:votes[old]=votes.get(old,0)+1
            if votes:j=min(votes,key=lambda v:(-votes[v],v))
            else:j=self.next_group;self.next_group+=1
            used.add(j)
            for k in members:groups[self.cells[k].id]=j
        # Attach transitional neighbors to dense components, without bridging them.
        for k,c in sorted(self.cells.items()):
            if k in dense:continue
            adjacent=[self.cells[q] for q in self.neighbors(k) if q in dense]
            if adjacent:groups[c.id]=groups[max(adjacent,key=lambda a:(self.mass(a,self.time),-a.id)).id]
        self.groups=groups
        return retired
    def observe(self,x,assignment=None):
        k=self.key(x);p=self.params;c=self.cells.get(k)
        self.time+=1;self.dimension=len(k)
        if c is None:
            extra=128+8*len(k)+(48 if p["mode"]=="d_stream_sparse" else 0)
            # Reserve group metadata for every cell, even before it becomes dense.
            used=128+sum(v.nbytes()+(48 if p["mode"]=="d_stream_sparse" else 0) for v in self.cells.values())
            if len(self.cells)>=p["max_cells"] or used+extra>p["max_state_bytes"]:
                self.rejected+=1;kind="capacity_reject"
            else:
                c=Cell(self.next_id,k,1.,self.time);self.next_id+=1;self.cells[k]=c;kind="birth"
        else:
            c.density=self.mass(c,self.time)+1;c.last=self.time;kind="reinforce"
        retired=self._maintain() if self.time%p["maintenance"]==0 else []
        j=None
        if c is not None and c.id not in retired:j=c.id if p["mode"]=="d_stream_sparse_micro" else self.groups.get(c.id)
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":kind,"id":j,"cell_id":c.id if c is not None else None,"retired":retired,"macro_components":len(set(self.groups.values()))}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"next_id":self.next_id,"next_group":self.next_group,"rejected":self.rejected,
                "groups":[[k,v] for k,v in sorted(self.groups.items())],
                "cells":[{"id":c.id,"key":list(c.key),"density":c.density,"last":c.last} for c in sorted(self.cells.values(),key=lambda c:c.id)]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","next_id","next_group","rejected"):setattr(m,k,s[k])
        m.groups=dict(s["groups"])
        m.cells={tuple(c["key"]):Cell(c["id"],tuple(c["key"]),c["density"],c["last"]) for c in s["cells"]}
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds budget")
        return m
