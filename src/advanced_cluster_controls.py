"""Bounded offline Bayesian hierarchy and projected medoid controls."""
import numpy as np
from scipy.special import gammaln
from scipy.spatial.distance import cdist
from .collapsed_partition import moments,marginal
from .manifold_controls import rows

def bayesian_hierarchy(x,alpha=1.,threshold=.5,max_rows=128,m0=0.,kappa0=1.,a0=2.,b0=1.,return_tree=False):
    """Greedy Bayesian hierarchical clustering (DP tree approximation).

    At each merge, use the posterior probability that both children form
    one conjugate Gaussian component versus the recursive tree alternative.
    Cut the resulting tree at the declared posterior threshold.
    """
    x=rows(x,max_rows)
    if min(alpha,kappa0,a0,b0)<=0 or not 0<threshold<1:raise ValueError("Invalid hierarchy prior")
    prior=dict(m0=m0,kappa0=kappa0,a0=a0,b0=b0);n,d=x.shape
    nodes=[dict(ids=[i],logd=np.log(alpha),loge=marginal(moments(x[i:i+1],d),**prior),prob=1.,children=None) for i in range(n)]
    def merge(a,b):
        A,B=nodes[a],nodes[b];ids=A["ids"]+B["ids"]
        t=np.log(alpha)+gammaln(len(ids));u=A["logd"]+B["logd"]
        ld=np.logaddexp(t,u);p=t-ld
        e=p+marginal(moments(x[ids],d),**prior);alt=u-ld+A["loge"]+B["loge"]
        le=np.logaddexp(e,alt)
        return dict(ids=ids,logd=float(ld),loge=float(le),prob=float(np.exp(e-le)),children=[a,b])
    active=list(range(n));cache={}
    while len(active)>1:
        for i,a in enumerate(active):
            for b in active[i+1:]:
                if (a,b) not in cache:cache[a,b]=merge(a,b)
        pair=max(cache,key=lambda p:(cache[p]["prob"],-p[0],-p[1]))
        a,b=pair;q=cache[pair];nodes.append(q)
        active=[i for i in active if i not in pair]+[len(nodes)-1]
        cache={p:v for p,v in cache.items() if not set(p).intersection(pair)}
    labels=np.full(n,-1,int);todo=[active[0]];j=0
    while todo:
        node=nodes[todo.pop()]
        if node["children"] is None or node["prob"]>=threshold:
            labels[node["ids"]]=j;j+=1
        else:todo.extend(reversed(node["children"]))
    return {"labels":labels,"tree":nodes} if return_tree else labels

def projected_medoids(x,k,dimensions=2,iterations=30,seed=42,max_rows=1024,max_dimension=256,return_subspaces=False):
    """PROCLUS-style locality-based projected medoids.

    Each medoid selects its locally lowest-dispersion features using a
    Euclidean neighborhood defined by its nearest other medoid. Assign
    by mean absolute distance over that medoid's selected coordinates.
    This is a bounded alternative, not the original sampling/refinement
    schedule or its outlier test.
    """
    x=rows(x,max_rows);n,d=x.shape
    if not 1<=k<=n or not 1<=dimensions<=d<=max_dimension or iterations<1:raise ValueError("Invalid projected medoid configuration")
    rng=np.random.default_rng(seed);med=rng.choice(n,k,replace=False);old=None
    for _ in range(iterations):
        D=cdist(x,x[med]);M=D[med].copy();np.fill_diagonal(M,np.inf)
        radii=M.min(1) if k>1 else np.array([np.inf])
        sub=[]
        for j in range(k):
            q=x[D[:,j]<=radii[j]]
            dispersion=np.mean(abs(q-x[med[j]]),axis=0)
            sub.append(np.argsort(dispersion,kind="stable")[:dimensions])
        D=np.column_stack([np.mean(abs(x[:,s]-x[m,s]),axis=1) for m,s in zip(med,sub)])
        labels=D.argmin(1);labels[med]=np.arange(k)
        new=[]
        for j,s in enumerate(sub):
            ids=np.flatnonzero(labels==j);z=x[ids][:,s]
            new.append(ids[np.argmin(cdist(z,z,"cityblock").sum(1))])
        if np.array_equal(new,med):break
        med=np.asarray(new)
    # Recompute assignments for final medoids using their last fitted subspaces.
    D=np.column_stack([np.mean(abs(x[:,s]-x[m,s]),axis=1) for m,s in zip(med,sub)])
    labels=D.argmin(1);labels[med]=np.arange(k)
    return {"labels":labels,"medoids":med,"subspaces":[s.tolist() for s in sub]} if return_subspaces else labels

def distribution_barycenters(x,k,grid_size=128,seed=42,max_rows=4096):
    """Exact equal-mass 1D empirical W2 k-barycenter clustering for
    equal-length sample rows. Sorting yields isometric quantile vectors;
    Lloyd means in these coordinates are valid monotone barycenters.
    """
    from sklearn.cluster import KMeans
    x=rows(x,max_rows)
    if not 1<=k<=len(x) or not 2<=grid_size<=4096:raise ValueError("Invalid distribution cluster count")
    # Equal-length empirical samples have exact W2 geometry under sorting.
    z=np.sort(x,axis=1)
    if z.shape[1]>grid_size:raise ValueError("Increase grid_size to cover every empirical quantile")
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

ALGORITHMS={n:globals()[n] for n in ("bayesian_hierarchy","projected_medoids","distribution_barycenters")}
