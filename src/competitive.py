"""Causal competitive-learning controls, with bounded numeric state.

Fixed-K spherical means, stochastic L1 medians and reservoir medoids are
controls. Growing neural gas has a resource bound, not a semantic count.
"""
from dataclasses import dataclass,field
import numpy as np
from .utils import vector,unit

@dataclass(eq=False)
class Node:
    id:int
    center:np.ndarray
    n:int=1
    error:float=0.
    bank:list=field(default_factory=list)
    def nbytes(self):return 128+self.center.nbytes+sum(x.nbytes for x in self.bank)

class Competitive:
    MODES=("online_spherical_kmeans","online_kmedians","online_kmedoids","growing_neural_gas")
    def __init__(self,mode="online_spherical_kmeans",k=None,rate=.1,bank_size=16,seed=42,
                 max_state_bytes=268435456,max_components=128,neighbor_rate=.006,
                 winner_rate=.05,insert_every=100,max_edge_age=50,error_decay=.995,split_decay=.5):
        if mode not in self.MODES or mode!="growing_neural_gas" and (k is None or k<1):
            raise ValueError("Fixed-K controls require k")
        if not 0<rate<=1 or not 0<neighbor_rate<=1 or not 0<winner_rate<=1 or not 0<error_decay<=1 or not 0<split_decay<=1:
            raise ValueError("Invalid rates")
        if min(bank_size,insert_every,max_edge_age,max_components)<1 or max_state_bytes<128:
            raise ValueError("Invalid resource limits")
        if mode!="growing_neural_gas" and k>max_components:raise ValueError("k exceeds cap")
        if mode=="growing_neural_gas" and max_components<2:raise ValueError("GNG needs two initial nodes")
        self.params=dict(mode=mode,k=k,rate=rate,bank_size=bank_size,seed=seed,max_state_bytes=max_state_bytes,
           max_components=max_components,neighbor_rate=neighbor_rate,winner_rate=winner_rate,
           insert_every=insert_every,max_edge_age=max_edge_age,error_decay=error_decay,split_decay=split_decay)
        self.components=[];self.edges={};self.time=0;self.next_id=0;self.dimension=None;self.rejected=0
    def nbytes(self):
        return 128+sum(c.nbytes() for c in self.components)+48*len(self.edges)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return unit(x) if self.params["mode"]=="online_spherical_kmeans" else x
    def distance(self,x,c):
        mode=self.params["mode"]
        if mode=="online_spherical_kmeans":
            n=np.linalg.norm(c.center)
            return float(1-np.clip(x@c.center/n,-1,1)) if n>0 else 1.
        if mode in ("online_kmedians","online_kmedoids"):return float(np.abs(x-c.center).sum())
        return float(np.sum((x-c.center)**2))
    def predict(self,x,allow_new=True):
        x=self.prepare(x);p=self.params
        warm=2 if p["mode"]=="growing_neural_gas" else p["k"]
        if not self.components or allow_new and len(self.components)<warm and self.next_id<warm:
            return {"id":None,"new":True,"score":None,"probabilities":None}
        c=min(self.components,key=lambda q:self.distance(x,q))
        return {"id":c.id,"new":False,"score":self.distance(x,c),"probabilities":None}
    def _new(self,x,bank=False):
        p=self.params;c=Node(self.next_id,x.copy(),bank=[x.copy()] if bank else [])
        if len(self.components)>=p["max_components"] or self.nbytes()+c.nbytes()>p["max_state_bytes"]:return None
        self.next_id+=1;self.components.append(c);return c
    def _edge(self,a,b):return tuple(sorted((a,b)))
    def _neighbors(self,k):
        return [b if a==k else a for a,b in self.edges if k in (a,b)]
    def _gng(self,x,w):
        p=self.params;other=sorted((q for q in self.components if q.id!=w.id),key=lambda q:self.distance(x,q))
        if not other:return {}
        second=other[0];w.error+=self.distance(x,w)
        neighbors=self._neighbors(w.id)
        for e in list(self.edges):
            if w.id in e:self.edges[e]+=1
        w.center+=p["winner_rate"]*(x-w.center)
        for q in self.components:
            if q.id in neighbors:q.center+=p["neighbor_rate"]*(x-q.center)
        edge=self._edge(w.id,second.id)
        if edge in self.edges or self.nbytes()+48<=p["max_state_bytes"]:self.edges[edge]=0
        self.edges={e:a for e,a in self.edges.items() if a<=p["max_edge_age"]}
        connected={i for e in self.edges for i in e}
        retired=[]
        if connected:
            retired=[q.id for q in self.components if q.id not in connected and q.id!=w.id]
            self.components=[q for q in self.components if q.id not in retired]
        new_id=None
        if self.time%p["insert_every"]==0:
            candidates=[q for q in self.components if self._neighbors(q.id)]
            if candidates:
                a=max(candidates,key=lambda q:q.error);ids=self._neighbors(a.id)
                b=max((q for q in self.components if q.id in ids),key=lambda q:q.error)
                if self.nbytes()+128+a.center.nbytes+48<=p["max_state_bytes"]:
                    c=self._new((a.center+b.center)/2)
                    if c is not None:
                        self.edges.pop(self._edge(a.id,b.id))
                        self.edges[self._edge(a.id,c.id)]=0;self.edges[self._edge(b.id,c.id)]=0
                        a.error*=p["split_decay"];b.error*=p["split_decay"];c.error=a.error;new_id=c.id
        for q in self.components:q.error*=p["error_decay"]
        return {"retired":retired,"inserted":new_id}
    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x);p=self.params;mode=p["mode"]
        if a["new"]:
            c=self._new(x,mode=="online_kmedoids")
            if c is None:self.rejected+=1;return {"kind":"capacity_reject","id":None}
            return {"kind":"birth","id":c.id}
        c=next(q for q in self.components if q.id==a["id"]);c.n+=1
        event={"kind":"reinforce","id":c.id}
        if mode=="online_spherical_kmeans":
            c.center+=(x-c.center)/c.n
        elif mode=="online_kmedians":
            # Robbins-Monro stochastic subgradient of L1 objective.
            c.center+=p["rate"]/np.sqrt(c.n)*np.sign(x-c.center)
        elif mode=="online_kmedoids":
            bank=list(c.bank)
            if len(bank)<p["bank_size"]:
                if self.nbytes()+x.nbytes<=p["max_state_bytes"]:bank.append(x.copy())
            else:
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],c.id,c.n]))
                j=int(rng.integers(c.n))
                if j<len(bank):bank[j]=x.copy()
            z=np.stack(bank);d=np.abs(z[:,None,:]-z[None,:,:]).sum(2)
            # Same L1 dissimilarity for selection and prediction is ensured below.
            c.bank=bank;c.center=z[np.argmin(d.sum(0))].copy()
        else:event.update(self._gng(x,c))
        assert self.nbytes()<=p["max_state_bytes"]
        return event
    def snapshot(self):
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"dimension":self.dimension,"rejected":self.rejected,
                "edges":[[a,b,v] for (a,b),v in sorted(self.edges.items())],
                "components":[{"id":c.id,"center":c.center.tolist(),"n":c.n,"error":c.error,"bank":[x.tolist() for x in c.bank]} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","next_id","dimension","rejected"):setattr(m,k,s[k])
        m.edges={(a,b):v for a,b,v in s["edges"]}
        m.components=[Node(c["id"],np.array(c["center"]),c["n"],c["error"],[np.array(x) for x in c["bank"]]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
