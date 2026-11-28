"""Causal bounded evolving graph controls.

A sliding graph maintains exact distances for retained samples, adding only
the incoming row/column and deleting expired rows/columns. Community moves
optimize weighted modularity locally. The spectral branch warm-starts
subspace iteration on the changing normalized affinity and aligns shared
coordinates. Neither uses future samples or a supplied task boundary.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from .utils import vector

class RollingDistances:
    def __init__(self,capacity):
        if not isinstance(capacity,int) or capacity<2:raise ValueError("Invalid graph capacity")
        self.capacity=capacity;self.ids=[];self.x=np.empty((0,0));self.D=np.empty((0,0))
    def insert(self,x,id):
        x=vector(x)
        if self.ids and len(x)!=self.x.shape[1]:raise ValueError("Dimension changed")
        removed=None;old_neighbors={}
        if len(self.ids)==self.capacity:
            removed=self.ids[0]
            old_neighbors={k:float(v) for k,v in zip(self.ids[1:],self.D[0,1:])}
            self.ids=self.ids[1:];self.x=self.x[1:].copy();self.D=self.D[1:,1:].copy()
        if not self.ids:self.x=x[None,:].copy();self.D=np.zeros((1,1))
        else:
            d=np.linalg.norm(self.x-x,axis=1)
            if not np.isfinite(d).all():raise ValueError("Nonfinite graph distance")
            self.D=np.block([[self.D,d[:,None]],[d[None,:],np.zeros((1,1))]])
            self.x=np.vstack([self.x,x])
        self.ids.append(int(id))
        return removed,old_neighbors
    def nbytes(self):return 128+self.x.nbytes+self.D.nbytes+8*len(self.ids)
    def snapshot(self):return dict(capacity=self.capacity,ids=self.ids[:],x=self.x.tolist(),D=self.D.tolist())
    @classmethod
    def restore(cls,s):
        g=cls(s["capacity"]);g.ids=list(s["ids"]);n=len(g.ids)
        g.x=np.asarray(s["x"],float) if n else np.empty((0,0))
        g.D=np.asarray(s["D"],float) if n else np.empty((0,0))
        if (len(set(g.ids))!=n or n>g.capacity or g.x.ndim!=2 or len(g.x)!=n or g.D.shape!=(n,n)
            or not np.isfinite(g.x).all() or not np.isfinite(g.D).all() or np.any(g.D<0)
            or not np.allclose(g.D,g.D.T) or not np.allclose(np.diag(g.D),0)):
            raise ValueError("Invalid rolling distance state")
        return g

def match_groups(ids,labels,old,next_group):
    """Maximum overlap identity matching; no ID is recycled."""
    labels=np.asarray(labels,int)
    new=sorted(set(map(int,labels))-{ -1});prior=sorted(set(old.values()))
    votes=np.zeros((len(prior),len(new)),int)
    p={a:i for i,a in enumerate(prior)};q={a:i for i,a in enumerate(new)}
    for j,k in zip(ids,labels):
        if j in old and k>=0:votes[p[old[j]],q[int(k)]]+=1
    m={}
    if votes.size:
        a,b=linear_sum_assignment(-votes)
        m={new[j]:prior[i] for i,j in zip(a,b) if votes[i,j]>0}
    for k in new:
        if k not in m:m[k]=next_group;next_group+=1
    return {i:m[int(k)] for i,k in zip(ids,labels) if k>=0},next_group

def modularity(A,labels):
    d=A.sum(1);m2=float(d.sum())
    if m2<=0:return 0.
    y=np.asarray(labels)
    return float(sum(A[np.ix_(y==k,y==k)].sum()/m2-(d[y==k].sum()/m2)**2 for k in np.unique(y)))

class EvolvingGraph:
    MODES=("incremental_community","spectral_online")
    def __init__(self,mode="incremental_community",window_size=128,radius=.5,sigma=.3,
                 maintenance=10,local_sweeps=4,k=5,subspace_iterations=8,seed=42,
                 max_state_bytes=268435456):
        if (mode not in self.MODES or not np.isfinite([radius,sigma]).all() or min(radius,sigma)<=0
            or min(window_size,maintenance,local_sweeps,k,subspace_iterations)<1
            or window_size<2 or k>window_size or max_state_bytes<256):
            raise ValueError("Invalid evolving graph parameters")
        self.params=dict(mode=mode,window_size=window_size,radius=radius,sigma=sigma,
                         maintenance=maintenance,local_sweeps=local_sweeps,k=k,
                         subspace_iterations=subspace_iterations,seed=seed,max_state_bytes=max_state_bytes)
        self.graph=RollingDistances(window_size);self.groups={};self.next_group=0
        self.basis=np.empty((0,0));self.basis_ids=[];self.time=0;self.dimension=None;self.rejected=0
    @property
    def components(self):return sorted(set(self.groups.values()))
    def nbytes(self):return 256+self.graph.nbytes()+64*len(self.groups)+self.basis.nbytes+8*len(self.basis_ids)
    def prepare(self,x):
        x=vector(x);p=self.params;w=p["window_size"]
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        q=p["k"] if p["mode"]=="spectral_online" else 0
        reserve=384+8*w*(len(x)+w+q+10)
        if reserve>p["max_state_bytes"]:raise MemoryError("Configured rolling graph exceeds byte budget")
        return x
    def adjacency(self):
        d=self.graph.D;p=self.params
        A=np.where(d<=p["radius"],np.exp(-.5*(d/p["sigma"])**2),0.)
        np.fill_diagonal(A,0.)
        return A
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        candidates=[(float(np.linalg.norm(x-v)),j) for i,v in zip(self.graph.ids,self.graph.x)
                    if (j:=self.groups.get(i)) is not None]
        if not candidates:return dict(id=None,new=True,score=None,probabilities=None)
        d,j=min(candidates);new=bool(allow_new and d>self.params["radius"])
        return dict(id=None if new else j,new=new,score=d,probabilities=None)
    def _community(self,A,affected):
        ids=self.graph.ids;labels=np.array([self.groups[j] for j in ids],int)
        d=A.sum(1);m2=float(d.sum());before=modularity(A,labels);moves=0
        if m2<=0:return before,before,moves
        active=set(affected)
        for _ in range(self.params["local_sweeps"]):
            next_active=set()
            for i in sorted(active):
                old=int(labels[i]);neighbors=np.flatnonzero(A[i]>0)
                totals={int(j):float(d[labels==j].sum()) for j in np.unique(labels)}
                wi={int(j):float(A[i,labels==j].sum()) for j in np.unique(labels[neighbors])}
                candidates=sorted(set(wi)|{old})
                if np.count_nonzero(labels==old)>1:candidates.append(self.next_group)
                best=old;gain=0.
                for j in candidates:
                    if j==old:continue
                    delta=wi.get(j,0.)-wi.get(old,0.)-d[i]*(totals.get(j,0.)-totals[old]+d[i])/m2
                    if delta>gain+1e-12:best=j;gain=delta
                if best!=old:
                    labels[i]=best;moves+=1
                    if best==self.next_group:self.next_group+=1
                    next_active.update(map(int,neighbors));next_active.add(i)
            if not next_active:break
            active=next_active
        after=modularity(A,labels)
        if after<before-1e-9:raise AssertionError("Modularity decreased during local moves")
        self.groups={j:int(k) for j,k in zip(ids,labels)}
        return before,after,moves
    def _spectral(self,A):
        p=self.params;n=len(A);q=min(n,p["k"])
        S=A+np.eye(n);d=S.sum(1);S=S/np.sqrt(d[:,None]*d[None,:])
        old_ids=self.basis_ids;old_basis=self.basis;lookup={j:i for i,j in enumerate(old_ids)}
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time]))
        v=rng.normal(size=(n,q));overlap=[]
        for i,j in enumerate(self.graph.ids):
            if j in lookup and old_basis.shape[1]:
                width=min(q,old_basis.shape[1]);v[i,:width]=old_basis[lookup[j],:width]
                overlap.append((i,lookup[j]))
        v=np.linalg.qr(v,mode="reduced")[0]
        for _ in range(p["subspace_iterations"]):
            # Shift avoids selecting large negative eigenvalues by magnitude.
            v=np.linalg.qr(v+S@v,mode="reduced")[0]
        lam,R=np.linalg.eigh(v.T@S@v);order=np.argsort(lam)[::-1];v=v@R[:,order];lam=lam[order]
        residual=float(np.linalg.norm(S@v-v*lam))
        if overlap and old_basis.shape[1]==q and len(overlap)>=q:
            i,j=np.array(overlap).T;u,_,vt=np.linalg.svd(v[i].T@old_basis[j],full_matrices=False)
            v=v@u@vt
        self.basis=v;self.basis_ids=self.graph.ids[:]
        z=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        count=min(q,len(np.unique(z,axis=0)))
        labels=KMeans(count,n_init=1,random_state=p["seed"],max_iter=30).fit_predict(z)
        self.groups,self.next_group=match_groups(self.graph.ids,labels,self.groups,self.next_group)
        return residual
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params;a=self.predict(x) if assignment is None else assignment
        self.time+=1;self.dimension=len(x);old=set(self.groups.values())
        id=self.time-1;removed,old_neighbors=self.graph.insert(x,id)
        if removed is not None:self.groups.pop(removed,None)
        if removed in self.basis_ids:
            j=self.basis_ids.index(removed);self.basis_ids.pop(j);self.basis=np.delete(self.basis,j,axis=0)
        A=self.adjacency();event={}
        if p["mode"]=="incremental_community":
            self.groups[id]=self.next_group;self.next_group+=1
            affected={len(A)-1}|set(map(int,np.flatnonzero(A[-1]>0)))
            affected.update(i for i,j in enumerate(self.graph.ids) if old_neighbors.get(j,np.inf)<=p["radius"])
            if self.time%p["maintenance"]==0:affected=set(range(len(A)))
            before,after,moves=self._community(A,affected)
            event.update(modularity_before=before,modularity_after=after,moves=moves)
        else:
            if a["id"] in self.groups.values():self.groups[id]=a["id"]
            if not len(self.basis) or self.time%p["maintenance"]==0:
                event["spectral_residual"]=self._spectral(A)
        assert self.nbytes()<=p["max_state_bytes"]
        return dict(kind="graph_update",id=self.groups.get(id),evicted=removed,
                    retired_groups=sorted(old-set(self.groups.values())),**event)
    def snapshot(self):
        return dict(params=dict(self.params),time=self.time,dimension=self.dimension,rejected=self.rejected,
                    next_group=self.next_group,graph=self.graph.snapshot(),groups=sorted([k,v] for k,v in self.groups.items()),
                    basis=self.basis.tolist(),basis_ids=self.basis_ids[:],basis_width=self.basis.shape[1])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","next_group"):setattr(m,k,s[k])
        m.graph=RollingDistances.restore(s["graph"]);m.groups=dict(s["groups"])
        m.basis_ids=list(s["basis_ids"]);m.basis=np.asarray(s["basis"],float).reshape(len(m.basis_ids),s["basis_width"])
        if (m.nbytes()>m.params["max_state_bytes"] or not set(m.groups)<=set(m.graph.ids)
            or not set(m.basis_ids)<=set(m.graph.ids) or not np.isfinite(m.basis).all()):
            raise ValueError("Invalid evolving graph checkpoint")
        return m
