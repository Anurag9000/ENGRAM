"""Additional offline comparison algorithms. Explicitly transductive when appropriate."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage,fcluster
from .utils import unit

def spherical_kmeans(x,k,seed=42,max_iter=100):
    x=np.stack([unit(v) for v in x])
    if not 1<=k<=len(x): raise ValueError("Invalid k")
    rng=np.random.default_rng(seed)
    centers=x[rng.choice(len(x),k,replace=False)].copy()
    old=None
    for _ in range(max_iter):
        labels=np.argmax(x@centers.T,axis=1)
        if old is not None and np.array_equal(old,labels): break
        old=labels.copy()
        for j in range(k):
            group=x[labels==j]
            if len(group) and np.linalg.norm(group.sum(0))>0: centers[j]=unit(group.sum(0))
            else: centers[j]=x[rng.integers(len(x))]
    return np.argmax(x@centers.T,axis=1)

def kmedoids(x,k,metric="euclidean",seed=42,max_iter=100):
    x=np.asarray(x,float); n=len(x)
    if not 1<=k<=n: raise ValueError("Invalid k")
    d=cdist(x,x,metric=metric)
    if not np.isfinite(d).all(): raise ValueError("Invalid distance matrix")
    rng=np.random.default_rng(seed);med=rng.choice(n,k,replace=False)
    # Alternating assignment and within-cluster medoid, not full PAM swap search.
    for _ in range(max_iter):
        labels=np.argmin(d[:,med],axis=1);new=med.copy()
        for j in range(k):
            ids=np.flatnonzero(labels==j)
            if len(ids): new[j]=ids[np.argmin(d[np.ix_(ids,ids)].sum(0))]
        if np.array_equal(med,new):break
        med=new
    return np.argmin(d[:,med],axis=1)

def fuzzy_cmeans(x,k,m=2.,seed=42,max_iter=100,tol=1e-6):
    x=np.asarray(x,float); n=len(x)
    if not 1<=k<=n or m<=1: raise ValueError("Invalid fuzzy clustering")
    u=np.random.default_rng(seed).dirichlet(np.ones(k),size=n)
    for _ in range(max_iter):
        w=u**m; centers=(w.T@x)/w.sum(0)[:,None]
        d=np.maximum(cdist(x,centers,"sqeuclidean"),1e-30)
        power=d**(-1/(m-1));new=power/power.sum(1,keepdims=True)
        if np.max(np.abs(new-u))<tol: u=new;break
        u=new
    return u.argmax(1)

def kcenter(x,k,seed=42):
    x=np.asarray(x,float)
    if not 1<=k<=len(x):raise ValueError("Invalid k")
    centers=[int(np.random.default_rng(seed).integers(len(x)))]
    while len(centers)<k:
        d=cdist(x,x[centers]).min(1);d[centers]=-1
        centers.append(int(np.argmax(d)))
    return np.argmin(cdist(x,x[centers]),axis=1)

def density_peaks(x,k,percentile=2.):
    """Distance-cutoff density peaks, explicit k (offline control)."""
    x=np.asarray(x,float);n=len(x)
    if not 1<=k<=n or n<2 or not 0<percentile<100:raise ValueError("Invalid density peaks")
    d=cdist(x,x);cut=np.percentile(d[np.triu_indices(n,1)],percentile)
    if cut<=0:raise ValueError("Degenerate cutoff")
    rho=np.exp(-(d/cut)**2).sum(1)-1
    order=np.argsort(-rho,kind="stable");delta=np.empty(n);parent=np.full(n,-1)
    delta[order[0]]=d[order[0]].max()
    for t,i in enumerate(order[1:],1):
        higher=order[:t];j=int(np.argmin(d[i,higher]));parent[i]=higher[j];delta[i]=d[i,parent[i]]
    seeds=np.argsort(-(rho*delta),kind="stable")[:k]
    if order[0] not in seeds:seeds[-1]=order[0]
    labels=np.full(n,-1)
    for j,i in enumerate(seeds):labels[i]=j
    for i in order:
        if labels[i]<0:labels[i]=labels[parent[i]]
    return labels

def linkage_cluster(x,k,method="average",metric="euclidean"):
    x=np.asarray(x,float)
    if not 1<=k<=len(x) or len(x)<2:raise ValueError("Invalid k")
    if method in ("ward","centroid","median") and metric!="euclidean":
        raise ValueError("Euclidean linkage required")
    return fcluster(linkage(x,method=method,metric=metric),k,criterion="maxclust")-1

def ksubspaces(x,k,rank=2,seed=42,max_iter=50):
    """Affine K-subspaces alternating assignments; may converge to local solutions."""
    x=np.asarray(x,float); n,d=x.shape
    if not 1<=k<=n or not 0<=rank<d:raise ValueError("Invalid subspace rank")
    rng=np.random.default_rng(seed);labels=rng.integers(k,size=n)
    for _ in range(max_iter):
        distances=np.empty((n,k))
        for j in range(k):
            a=x[labels==j]
            if not len(a):a=x[rng.choice(n,1)]
            center=a.mean(0);z=x-center
            if rank and len(a)>1:
                basis=np.linalg.svd(a-center,full_matrices=False)[2][:min(rank,len(a)-1)].T
                z=z-z@basis@basis.T
            distances[:,j]=np.sum(z*z,axis=1)
        new=distances.argmin(1)
        if np.array_equal(new,labels):break
        labels=new
    return labels

def graph_communities(x,neighbors=10,method="louvain",seed=42):
    import networkx as nx
    from sklearn.neighbors import NearestNeighbors
    x=np.asarray(x,float)
    if not 1<=neighbors<len(x):raise ValueError("Invalid neighbors")
    d,i=NearestNeighbors(n_neighbors=neighbors+1).fit(x).kneighbors(x)
    g=nx.Graph();g.add_nodes_from(range(len(x)))
    for u in range(len(x)):
        for dd,v in zip(d[u],i[u]):
            if u!=v:g.add_edge(u,int(v),weight=float(np.exp(-dd)))
    if method=="louvain": communities=nx.community.louvain_communities(g,seed=seed,weight="weight")
    elif method=="label_propagation":communities=nx.community.asyn_lpa_communities(g,seed=seed,weight="weight")
    else:raise ValueError("Unknown graph community method")
    out=np.empty(len(x),int)
    for j,c in enumerate(communities):out[list(c)]=j
    return out

ALGORITHMS={"spherical_kmeans":spherical_kmeans,"alternating_kmedoids":kmedoids,
    "fuzzy_cmeans":fuzzy_cmeans,"kcenter":kcenter,"density_peaks":density_peaks,
    "linkage":linkage_cluster,"ksubspaces":ksubspaces,"graph_communities":graph_communities}
