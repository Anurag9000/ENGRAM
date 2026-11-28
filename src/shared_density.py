"""Bounded shared-density microcluster graph, inspired by DBSTREAM.

Every covered microcluster receives fading support and a Gaussian-neighborhood
center update. Pair edges accumulate shared coverage. Macro groups use an
explicit normalized shared-density threshold; this is a named variant, not
a claim of exact reproduction of DBSTREAM cleanup and center constraints.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .utils import vector

@dataclass
class Node:
    id:int
    mean:np.ndarray
    mass:float
    last:int
    def nbytes(self):return 128+self.mean.nbytes

class SharedDensity:
    MODES=("shared_density_micro","shared_density_macro")
    def __init__(self,mode="shared_density_macro",radius=.5,decay=.01,min_mass=2.,
                 edge_threshold=.2,prune_below=.05,maintenance=20,max_nodes=512,
                 max_state_bytes=268435456):
        if mode not in self.MODES or min(radius,decay,min_mass,prune_below)<=0 or not 0<edge_threshold<=1 or min(maintenance,max_nodes)<1 or max_state_bytes<128:
            raise ValueError("Invalid shared-density policy")
        self.params=dict(mode=mode,radius=radius,decay=decay,min_mass=min_mass,edge_threshold=edge_threshold,
                         prune_below=prune_below,maintenance=maintenance,max_nodes=max_nodes,max_state_bytes=max_state_bytes)
        self.nodes=[];self.edges={};self.groups={};self.time=0;self.next_id=0;self.next_group=0;self.dimension=None;self.rejected=0
    @property
    def components(self):
        return self.nodes if self.params["mode"]=="shared_density_micro" else sorted(set(self.groups.values()))
    def nbytes(self):return 128+sum(c.nbytes() for c in self.nodes)+96*len(self.edges)+48*len(self.groups)
    def fade(self,w,last,t):return w*2**(-self.params["decay"]*(t-last))
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _distances(self,x):
        return np.array([np.linalg.norm(x-c.mean) for c in self.nodes])
    def predict(self,x,allow_new=True):
        x=self.prepare(x);d=self._distances(x)
        if not len(d):return {"id":None,"new":True,"score":None,"probabilities":None}
        nearest=self.nodes[int(np.argmin(d))]
        new=bool(allow_new and d.min()>self.params["radius"])
        j=nearest.id if self.params["mode"]=="shared_density_micro" else self.groups.get(nearest.id)
        return {"id":None if new else j,"new":new,"score":float(d.min()),"probabilities":None}
    def _maintenance(self):
        p=self.params;t=self.time
        retired=[c.id for c in self.nodes if self.fade(c.mass,c.last,t)<p["prune_below"]]
        drop=set(retired);self.nodes=[c for c in self.nodes if c.id not in drop]
        self.edges={e:(w,last) for e,(w,last) in self.edges.items() if not drop.intersection(e) and self.fade(w,last,t)>=p["prune_below"]}
        if p["mode"]=="shared_density_micro":return retired
        masses={c.id:self.fade(c.mass,c.last,t) for c in self.nodes}
        eligible={k for k,w in masses.items() if w>=p["min_mass"]}
        neighbors={k:set() for k in eligible}
        for (a,b),(w,last) in self.edges.items():
            if a in eligible and b in eligible:
                overlap=self.fade(w,last,t)/max(masses[a],masses[b])
                if overlap>=p["edge_threshold"]:neighbors[a].add(b);neighbors[b].add(a)
        groups={};seen=set();used=set()
        for a in sorted(eligible):
            if a in seen:continue
            todo=[a];seen.add(a);members=[]
            while todo:
                b=todo.pop();members.append(b)
                for c in sorted(neighbors[b]-seen):seen.add(c);todo.append(c)
            votes={}
            for b in members:
                j=self.groups.get(b)
                if j is not None and j not in used:votes[j]=votes.get(j,0)+1
            if votes:j=min(votes,key=lambda v:(-votes[v],v))
            else:j=self.next_group;self.next_group+=1
            used.add(j)
            for b in members:groups[b]=j
        self.groups=groups
        return retired
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params
        d=self._distances(x);ids=np.flatnonzero(d<=p["radius"])
        self.time+=1;self.dimension=len(x);t=self.time
        dropped_edges=0
        if not len(ids):
            c=Node(self.next_id,x.copy(),1.,t)
            reserve=48*(len(self.nodes)+1) if p["mode"]=="shared_density_macro" else 0
            used=128+sum(a.nbytes() for a in self.nodes)+96*len(self.edges)+reserve
            if len(self.nodes)>=p["max_nodes"] or used+c.nbytes()>p["max_state_bytes"]:
                self.rejected+=1;c=None;kind="capacity_reject"
            else:self.nodes.append(c);self.next_id+=1;kind="birth"
        else:
            covered=[self.nodes[i] for i in ids]
            c=self.nodes[int(np.argmin(d))]
            # Shared coverage is computed before any center moves.
            for a,i in zip(covered,ids):
                w=self.fade(a.mass,a.last,t)
                influence=np.exp(-.5*(d[i]/p["radius"])**2)
                a.mean+=influence/(w+1)*(x-a.mean);a.mass=w+1;a.last=t
            reserve=48*len(self.nodes) if p["mode"]=="shared_density_macro" else 0
            for a,b in combinations(covered,2):
                edge=tuple(sorted((a.id,b.id)))
                if edge not in self.edges and 128+sum(v.nbytes() for v in self.nodes)+96*(len(self.edges)+1)+reserve>p["max_state_bytes"]:
                    dropped_edges+=1;continue
                w,last=self.edges.get(edge,(0.,t));self.edges[edge]=(self.fade(w,last,t)+1,t)
            kind="reinforce"
        retired=self._maintenance() if t%p["maintenance"]==0 else []
        j=None if c is None or c.id in retired else c.id if p["mode"]=="shared_density_micro" else self.groups.get(c.id)
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":kind,"id":j,"micro_id":None if c is None else c.id,"retired":retired,
                "microclusters":len(self.nodes),"macroclusters":len(set(self.groups.values())),"dropped_edges":dropped_edges}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"next_id":self.next_id,"next_group":self.next_group,"rejected":self.rejected,
                "nodes":[{"id":c.id,"mean":c.mean.tolist(),"mass":c.mass,"last":c.last} for c in self.nodes],
                "edges":[[a,b,w,last] for (a,b),(w,last) in sorted(self.edges.items())],"groups":[[a,b] for a,b in sorted(self.groups.items())]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","next_id","next_group","rejected"):setattr(m,k,s[k])
        m.nodes=[Node(c["id"],np.array(c["mean"]),c["mass"],c["last"]) for c in s["nodes"]]
        m.edges={(a,b):(w,last) for a,b,w,last in s["edges"]};m.groups=dict(s["groups"])
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint exceeds budget")
        return m
