"""Bounded transductive manifold/subspace clustering and graph controls.

These controls operate on the supplied offline matrix only. They must not
be presented as pointwise continual learning or inductive test predictions.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans,SpectralClustering,DBSCAN
from .graph_transport import knn_graph

def rows(x,max_rows):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 2<=len(x)<=max_rows or not x.shape[1] or not np.isfinite(x).all():raise ValueError("Invalid bounded sample matrix")
    return x

def diffusion_map(x,dimension=2,gamma=1.,time=1,alpha=.5,max_rows=2048):
    """Density-normalized diffusion map using a symmetric conjugate eigensystem."""
    x=rows(x,max_rows)
    if not 1<=dimension<len(x) or gamma<=0 or time<1 or int(time)!=time or not 0<=alpha<=1:raise ValueError("Invalid diffusion map")
    K=np.exp(-gamma*cdist(x,x,"sqeuclidean"));q=K.sum(1)**alpha
    A=K/q[:,None]/q[None,:];d=A.sum(1)
    S=A/np.sqrt(d[:,None]*d[None,:])
    v,u=np.linalg.eigh(S);idx=np.argsort(v)[::-1][1:dimension+1]
    out=(u[:,idx]/np.sqrt(d[:,None]))*v[idx]**int(time)
    # Deterministic sign convention; repeated eigenspaces still rotate.
    j=np.argmax(abs(out),axis=0);sign=np.sign(out[j,np.arange(dimension)])
    return out*np.where(sign==0,1,sign)

def diffusion_map_clustering(x,k,dimension=4,gamma=1.,time=1,seed=42,max_rows=2048):
    z=diffusion_map(x,dimension,gamma,time,max_rows=max_rows)
    if not 1<=k<=len(z):raise ValueError("Invalid k")
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def umap_embedding(x,dimension=2,neighbors=15,min_dist=.1,seed=42,max_rows=50000):
    import umap
    x=rows(x,max_rows)
    if not 2<=neighbors<len(x) or dimension<1 or min_dist<0:raise ValueError("Invalid UMAP")
    return umap.UMAP(n_components=dimension,n_neighbors=neighbors,min_dist=min_dist,random_state=seed,n_jobs=1).fit_transform(x)

def umap_clustering(x,k,dimension=2,neighbors=15,min_dist=.1,seed=42,max_rows=50000):
    z=umap_embedding(x,dimension,neighbors,min_dist,seed,max_rows)
    if not 1<=k<=len(z):raise ValueError("Invalid k")
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def isomap_embedding(x,dimension=2,neighbors=5,max_rows=2048):
    from sklearn.manifold import Isomap
    x=rows(x,max_rows)
    if not 1<=dimension<len(x) or not 2<=neighbors<len(x):raise ValueError("Invalid Isomap")
    return Isomap(n_neighbors=neighbors,n_components=dimension).fit_transform(x)

def low_rank_subspace(x,k,regularization=.1,seed=42,max_rows=1000):
    """Ridge self-representation with singular-value shrinkage, spectral readout.
    This is a closed-form regularized representation control, not robust LRR.
    """
    x=rows(x,max_rows);n=len(x)
    if not 1<=k<=n or regularization<=0:raise ValueError("Invalid low-rank control")
    u,s,_=np.linalg.svd(x,full_matrices=False)
    c=(u*(s*s/(s*s+regularization)))@u.T
    a=abs(c)+abs(c.T);np.fill_diagonal(a,0)
    if not np.any(a):raise ValueError("Empty affinity")
    return SpectralClustering(k,affinity="precomputed",random_state=seed,assign_labels="kmeans").fit_predict(a)

def sparse_subspace(x,k,alpha=.01,seed=42,max_rows=512):
    """Lasso self-expression, excluding each target row from its dictionary."""
    from sklearn.linear_model import Lasso
    x=rows(x,max_rows);n=len(x)
    if not 1<=k<=n or alpha<=0:raise ValueError("Invalid sparse subspace")
    norm=np.linalg.norm(x,axis=1)
    if np.any(norm==0):raise ValueError("Zero direction")
    x=x/norm[:,None];C=np.zeros((n,n))
    for i in range(n):
        idx=np.arange(n)!=i
        C[i,idx]=Lasso(alpha=alpha,fit_intercept=False,max_iter=5000,selection="cyclic").fit(x[idx].T,x[i]).coef_
    a=abs(C)+abs(C.T)
    if not np.any(a):raise ValueError("Empty sparse affinity")
    return SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(a)

def spectral_subspace(x,k,rank=4,seed=42,max_rows=2048):
    """Spectral clustering on the shape-interaction matrix from truncated SVD."""
    x=rows(x,max_rows)
    if not 1<=rank<=min(x.shape) or not 1<=k<=len(x):raise ValueError("Invalid shape interaction")
    u=np.linalg.svd(x,full_matrices=False)[0][:,:rank];a=abs(u@u.T)
    return SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(a)

def subclu(x,eps=.3,min_samples=5,max_order=3,max_features=12,max_rows=2000):
    """Enumerate DBSCAN clusters in bounded subspaces with Apriori pruning.
    Returns an overlapping subspace catalog, not a single partition.
    """
    import itertools
    x=rows(x,max_rows);d=x.shape[1]
    if d>max_features or not 1<=max_order<=d or eps<=0 or min_samples<2:raise ValueError("Invalid SUBCLU cap")
    catalog={}
    for order in range(1,max_order+1):
        for cols in itertools.combinations(range(d),order):
            if order>1 and any(c not in catalog for c in itertools.combinations(cols,order-1)):continue
            labels=DBSCAN(eps=eps,min_samples=min_samples).fit_predict(x[:,cols])
            clusters=[np.flatnonzero(labels==j).tolist() for j in np.unique(labels) if j>=0]
            if clusters:catalog[cols]=clusters
    return [{"features":list(cols),"clusters":c} for cols,c in catalog.items()]

def diffusion_clustering(x,k,gamma=1.,time=1,dimension=4,seed=42,max_rows=2048):
    return diffusion_map_clustering(x,k,dimension,gamma,time,seed,max_rows)

ALGORITHMS={n:globals()[n] for n in ("diffusion_map_clustering","diffusion_clustering","umap_clustering","sparse_subspace","spectral_subspace")}
