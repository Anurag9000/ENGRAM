"""PROCLUS and CHAMELEON algorithmic controls with explicit heuristic choices."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from .manifold_controls import rows
from .graph_transport import knn_graph

def _projected_dimensions(dispersion,l):
    k,d=dispersion.shape
    if d==1:return [np.array([0]) for _ in range(k)]
    mean=dispersion.mean(1,keepdims=True);std=dispersion.std(1,ddof=1,keepdims=True)
    score=np.divide(dispersion-mean,std,out=np.zeros_like(dispersion),where=std>0)
    chosen=[set(np.argsort(score[j],kind="stable")[:min(2,l)]) for j in range(k)]
    total=sum(map(len,chosen))
    for idx in np.argsort(score.ravel(),kind="stable"):
        if total>=k*l:break
        j,s=divmod(int(idx),d)
        if s not in chosen[j]:chosen[j].add(s);total+=1
    return [np.array(sorted(s),int) for s in chosen]

def proclus(x,k,dimensions=2,sample_factor=20,candidate_factor=5,iterations=30,
            min_cluster_fraction=.1,seed=42,max_rows=2048,max_dimension=256,
            detect_outliers=False,return_subspaces=False):
    """Bounded PROCLUS medoid sampling, local z-score dimension allocation,
    iterative bad-medoid replacement and final cluster-based refinement.
    Explicit heuristics for search termination, tie handling and outliers.
    """
    x=rows(x,max_rows);n,d=x.shape
    if not 1<=k<=n or not 1<=dimensions<=d<=max_dimension or min(sample_factor,candidate_factor,iterations)<1 or not 0<=min_cluster_fraction<1:raise ValueError("Invalid PROCLUS controls")
    rng=np.random.default_rng(seed)
    sample=rng.choice(n,min(n,k*sample_factor),replace=False)
    # Greedy farthest-first representative pool, using only sampled rows.
    pool=[int(sample[0])];dist=cdist(x[sample],x[pool]).ravel()
    while len(pool)<min(len(sample),k*candidate_factor):
        eligible=~np.isin(sample,pool)
        j=int(sample[np.argmax(np.where(eligible,dist,-np.inf))]);pool.append(j)
        dist=np.minimum(dist,cdist(x[sample],x[j:j+1]).ravel())
    med=rng.choice(pool,k,replace=False);best=None
    def assign(med,sub):
        D=np.column_stack([np.mean(abs(x[:,s]-x[m,s]),axis=1) for m,s in zip(med,sub)])
        y=D.argmin(1);y[med]=np.arange(k)
        return y,D
    def local(med):
        D=cdist(x,x[med]);M=D[med].copy();np.fill_diagonal(M,np.inf)
        radii=M.min(1)
        dispersion=np.stack([np.mean(abs(x[D[:,j]<=radii[j]]-x[m]),axis=0) for j,m in enumerate(med)])
        return _projected_dimensions(dispersion,dimensions)
    for _ in range(iterations):
        sub=local(med);y,D=assign(med,sub)
        value=float(D[np.arange(n),y].mean())
        if best is None or value<best[0]:best=(value,med.copy(),y.copy(),sub)
        _,med,old,sub=best;med=med.copy()
        counts=np.bincount(old,minlength=k)
        bad=np.flatnonzero(counts<min_cluster_fraction*n/k).tolist()
        # Replace at least the worst average-residual cluster so search can
        # improve even if all current clusters meet minimum support.
        if not bad:
            residual=[np.mean(np.mean(abs(x[old==j][:,s]-x[med[j],s]),axis=1)) for j,s in enumerate(sub)]
            bad=[int(np.argmax(residual))]
        available=[i for i in pool if i not in med]
        for j in bad:
            if not available:break
            q=int(rng.choice(available));available.remove(q);med[j]=q
    _,med,y,sub=best
    dispersion=np.stack([np.mean(abs(x[y==j]-x[m]),axis=0) for j,m in enumerate(med)])
    sub=_projected_dimensions(dispersion,dimensions);y,D=assign(med,sub)
    if detect_outliers and k>1:
        # Local projected distance to nearest alternative medoid defines
        # a separation-based radius; medoid rows are never rejected.
        radii=np.array([min(np.mean(abs(x[m,s]-x[q,s])) for q in med if q!=m) for m,s in zip(med,sub)])
        bad=D[np.arange(n),y]>radii[y];bad[med]=False;y[bad]=-1
    result={"labels":y,"medoids":med,"subspaces":[s.tolist() for s in sub],"objective":float(best[0])}
    return result if return_subspaces else y

def _bisect(A,ids):
    ids=np.asarray(ids,int);n=len(ids)
    if n<2:return ids,ids[:0]
    B=A[np.ix_(ids,ids)];D=B.sum(1)
    L=np.diag(D)-B
    u=eigh(L,subset_by_index=(0,1))[1][:,1]
    order=np.argsort(u,kind="stable");cut=n//2
    return ids[order[:cut]],ids[order[cut:]]

def chameleon(x,k,neighbors=8,initial_parts=12,alpha=2.,gamma=1.,
              max_rows=512,epsilon=1e-12,return_trace=False):
    """CHAMELEON-style two-phase graph partition/relative merge algorithm.

    Balanced spectral bisection substitutes for the original multilevel
    graph partitioner. Merge criterion is relative interconnectivity times
    relative closeness**alpha, with balanced internal cuts as references.
    Singleton/zero internal-cut denominators use a declared numerical floor.
    No merge across completely disconnected graph groups is invented.
    """
    x=rows(x,max_rows);n=len(x)
    if not 1<=k<=initial_parts<=n or not 1<=neighbors<n or alpha<0 or gamma<=0 or epsilon<=0:raise ValueError("Invalid CHAMELEON controls")
    A=knn_graph(x,neighbors,gamma);groups=[np.arange(n)];trace=[]
    while len(groups)<initial_parts:
        j=max(range(len(groups)),key=lambda i:len(groups[i]))
        a,b=_bisect(A,groups.pop(j));groups.extend([a,b])
    def cut(a,b):
        w=A[np.ix_(a,b)];e=float(w.sum());n=int(np.count_nonzero(w))
        return e,e/n if n else 0.
    def internal(a):
        b,c=_bisect(A,a);return cut(b,c)
    while len(groups)>k:
        stats=[internal(g) for g in groups];best=None
        for i,a in enumerate(groups):
            for j in range(i+1,len(groups)):
                b=groups[j];e,w=cut(a,b)
                if e<=0:continue
                ei,wi=stats[i];ej,wj=stats[j]
                ri=2*e/max(ei+ej,epsilon)
                rc=w/max((len(a)*wi+len(b)*wj)/(len(a)+len(b)),epsilon)
                score=np.log(ri)+alpha*np.log(rc)
                if best is None or score>best[0]:best=(score,i,j,ri,rc)
        if best is None:raise ValueError("Requested count would merge disconnected graph components")
        _,i,j,ri,rc=best;a,b=groups[i],groups[j]
        trace.append({"sizes":[len(a),len(b)],"relative_interconnectivity":float(ri),"relative_closeness":float(rc)})
        groups=[g for h,g in enumerate(groups) if h not in (i,j)]+[np.r_[a,b]]
    labels=np.empty(n,int)
    for i,g in enumerate(groups):labels[g]=i
    return {"labels":labels,"merges":trace} if return_trace else labels
