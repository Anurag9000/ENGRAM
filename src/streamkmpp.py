"""Weighted coreset-tree StreamKM++ control.

Implements weighted cost-proportional leaf splitting within binary
merge/reduce buckets, then weighted k-means++ macro extraction.
No claim of certified epsilon-coreset quality or original implementation parity.
Reference: Ackermann et al., https://doi.org/10.1145/2133803.2184450.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from .coreset_stream import MergeReduce,Block

@dataclass
class Leaf:
    rows:np.ndarray
    representative:int
    cost:float
    left:object=None
    right:object=None

def weighted_tree_summary(x,w,ids,capacity,rng):
    x=np.asarray(x,float);w=np.asarray(w,float);ids=np.asarray(ids,np.int64)
    if (x.ndim!=2 or len(x)!=len(w) or w.shape!=ids.shape or len(x)<1 or capacity<1
        or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w<=0)):
        raise ValueError("Invalid weighted coreset")
    def leaf(rows,rep):
        cost=float(np.dot(w[rows],np.sum((x[rows]-x[rep])**2,axis=1)))
        if not np.isfinite(cost):raise ValueError("Nonfinite coreset cost")
        return Leaf(rows,rep,cost)
    root=leaf(np.arange(len(x)),int(rng.choice(len(x),p=w/w.sum())))
    leaves=[root]
    while len(leaves)<capacity and root.cost>0:
        node=root;parents=[]
        while node.left is not None:
            parents.append(node)
            node=node.left if rng.random()*node.cost<node.left.cost else node.right
        rows=node.rows
        cost=w[rows]*np.sum((x[rows]-x[node.representative])**2,axis=1)
        if cost.sum()<=0:raise AssertionError("Selected zero-cost leaf")
        rep=int(rng.choice(rows,p=cost/cost.sum()))
        old=np.sum((x[rows]-x[node.representative])**2,axis=1)
        new=np.sum((x[rows]-x[rep])**2,axis=1)
        take=new<old
        if not take.any() or take.all():raise AssertionError("Empty tree split")
        node.left=leaf(rows[~take],node.representative);node.right=leaf(rows[take],rep)
        node.cost=node.left.cost+node.right.cost
        node.rows=np.empty(0,dtype=int)
        for ancestor in reversed(parents):ancestor.cost=ancestor.left.cost+ancestor.right.cost
        leaves=[v for v in leaves if v is not node]+[node.left,node.right]
    return leaves

class StreamKMPlusPlus(MergeReduce):
    MODES=("streamkmpp",)
    def __init__(self,mode="streamkmpp",capacity=32,max_levels=24,seed=42,
                 max_state_bytes=268435456,max_iter=20,k=5,maintenance=20):
        if mode not in self.MODES or not 1<=k<=capacity or maintenance<1:
            raise ValueError("Invalid StreamKM++ configuration")
        # Base constructor validates its declared mode against self.MODES.
        super().__init__(mode=mode,capacity=capacity,max_levels=max_levels,seed=seed,
                         max_state_bytes=max_state_bytes,max_iter=max_iter)
        self.params.update(k=k,maintenance=maintenance)
        self.centers=np.empty((0,0));self.macro_ids=[];self.next_macro=0
    @property
    def components(self):return list(self.macro_ids)
    def nbytes(self):return super().nbytes()+128+self.centers.nbytes+8*len(self.macro_ids)
    def prepare(self,x):
        x=super().prepare(x);p=self.params
        reserve=256+p["max_levels"]*(128+p["capacity"]*(8*len(x)+16))+p["k"]*(8*len(x)+8)
        if reserve>p["max_state_bytes"]:raise MemoryError("Coreset plus macro reserve exceeds budget")
        return x
    def _compress(self,a,b,level,incoming):
        x=np.concatenate([a.centers,b.centers]);w=np.r_[a.weights,b.weights];ids=np.r_[a.ids,b.ids]
        if len(x)<=self.params["capacity"]:return Block(x,w,ids),incoming,[]
        rng=np.random.default_rng(np.random.SeedSequence([self.params["seed"],self.time,level]))
        leaves=weighted_tree_summary(x,w,ids,self.params["capacity"],rng)
        keep=[];weights=[];retired=[]
        for leaf in leaves:
            j=leaf.representative;rows=leaf.rows;keep.append(j);weights.append(float(w[rows].sum()))
            if incoming in ids[rows]:incoming=int(ids[j])
            retired.extend(int(ids[i]) for i in rows if i!=j)
        return Block(x[keep].copy(),np.array(weights),ids[keep].copy()),incoming,retired
    def _extract(self):
        p=self.params;x=np.concatenate([b.centers for b in self.levels.values()])
        w=np.concatenate([b.weights for b in self.levels.values()])
        k=min(p["k"],len(np.unique(x,axis=0)))
        seed=int(np.random.SeedSequence([p["seed"],self.time,999]).generate_state(1)[0])
        centers=KMeans(k,n_init=1,max_iter=p["max_iter"],random_state=seed).fit(x,sample_weight=w).cluster_centers_
        ids=[None]*len(centers)
        if len(self.centers):
            rows,cols=linear_sum_assignment(cdist(self.centers,centers))
            for a,b in zip(rows,cols):ids[b]=self.macro_ids[a]
        for j in range(len(ids)):
            if ids[j] is None:ids[j]=self.next_macro;self.next_macro+=1
        self.centers=centers;self.macro_ids=ids
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not len(self.centers):return dict(id=None,new=True,score=None,probabilities=None)
        d=np.sum((self.centers-x)**2,axis=1);j=int(np.argmin(d))
        return dict(id=self.macro_ids[j],new=False,score=float(d[j]),probabilities=None)
    def observe(self,x,assignment=None):
        e=super().observe(x,assignment);old=set(self.macro_ids)
        if not len(self.centers) or self.time%self.params["maintenance"]==0:self._extract()
        assert self.nbytes()<=self.params["max_state_bytes"]
        e["representative_id"]=e["id"];e["id"]=self.predict(x,False)["id"]
        e["retired_macro_ids"]=sorted(old-set(self.macro_ids))
        return e
    def snapshot(self):
        s=super().snapshot()
        s.update(centers=self.centers.tolist(),macro_ids=self.macro_ids[:],next_macro=self.next_macro)
        return s
    @classmethod
    def restore(cls,s):
        m=super().restore(s)
        m.centers=np.array(s["centers"],float).reshape(-1,m.dimension or 0) if s["centers"] else np.empty((0,0))
        m.macro_ids=list(s["macro_ids"]);m.next_macro=s["next_macro"]
        if len(m.centers)!=len(m.macro_ids) or m.nbytes()>m.params["max_state_bytes"]:raise ValueError("Invalid macro checkpoint")
        return m
