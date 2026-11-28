"""Aligned vector-view offline comparators; no transductive-to-online claims."""
import numpy as np
from scipy.spatial.distance import cdist,squareform
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.cluster import KMeans,SpectralClustering
from sklearn.mixture import GaussianMixture
from .fusion_rules import weights

def aligned(views,w=None,max_rows=2048):
    a=[np.asarray(v,float) for v in views]
    if len(a)<2 or any(x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all() for x in a):raise ValueError("At least two finite vector views")
    if not 2<=len(a[0])<=max_rows or any(len(x)!=len(a[0]) for x in a):raise ValueError("Aligned bounded rows")
    w=weights(np.ones(len(a)) if w is None else w)
    if len(w)!=len(a):raise ValueError("One weight per view")
    return a,w

def multiview_kmeans(views,k,w=None,seed=42,max_rows=50000):
    a,w=aligned(views,w,max_rows)
    if not 1<=k<=len(a[0]):raise ValueError("Invalid k")
    z=np.concatenate([np.sqrt(q)*x for x,q in zip(a,w) if q>0],axis=1)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def multiview_mixture(views,k,seed=42,max_rows=50000,reg_covar=1e-5):
    """Shared assignment with independent diagonal Gaussian emissions."""
    a,_=aligned(views,None,max_rows)
    if not 1<=k<=len(a[0]) or reg_covar<=0:raise ValueError("Invalid mixture")
    return GaussianMixture(k,covariance_type="diag",reg_covar=reg_covar,random_state=seed).fit_predict(np.concatenate(a,axis=1))

def multiple_kernel(views,w=None,gammas=None,max_rows=2048):
    a,w=aligned(views,w,max_rows);g=np.ones(len(a)) if gammas is None else np.asarray(gammas,float)
    if g.shape!=(len(a),) or not np.isfinite(g).all() or np.any(g<=0):raise ValueError("Positive kernel scales")
    return sum(q*np.exp(-r*cdist(x,x,"sqeuclidean")) for x,q,r in zip(a,w,g))

def multiple_kernel_clustering(views,k,w=None,gammas=None,seed=42,max_rows=2048):
    K=multiple_kernel(views,w,gammas,max_rows)
    if not 1<=k<len(K):raise ValueError("Invalid k")
    return SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(K)

def coassociation(partitions,w=None):
    """Permutation-invariant agreement of complete aligned hard partitions."""
    a=np.asarray(partitions)
    if a.ndim!=2 or not a.shape[0] or not a.shape[1] or a.shape[1]>2048 or np.any(a<0):raise ValueError("Complete aligned partitions required")
    w=weights(np.ones(len(a)) if w is None else w)
    if len(w)!=len(a):raise ValueError("One weight per partition")
    return sum(q*(v[:,None]==v[None,:]) for v,q in zip(a,w))

def consensus_clustering(views,k,w=None,seed=42,max_rows=2048):
    a,w=aligned(views,w,max_rows)
    if not 1<=k<len(a[0]):raise ValueError("Invalid k")
    p=[KMeans(k,n_init=10,random_state=seed+i).fit_predict(x) for i,x in enumerate(a)]
    return SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(coassociation(p,w))

def hierarchical_multiview(views,k,w=None,max_rows=2048):
    a,w=aligned(views,w,max_rows)
    if not 1<=k<=len(a[0]):raise ValueError("Invalid k")
    d=sum(q*cdist(x,x) for x,q in zip(a,w))
    # cut_tree returns exactly k clusters for the finite dendrogram.
    from scipy.cluster.hierarchy import cut_tree
    return cut_tree(linkage(squareform(d,checks=False),method="average"),n_clusters=k).ravel()

def multiview_graph(views,k,w=None,neighbors=5,seed=42,max_rows=2048):
    from .graph_transport import knn_graph
    a,w=aligned(views,w,max_rows)
    if not 1<=k<len(a[0]) or not 1<=neighbors<len(a[0]):raise ValueError("Invalid k/neighbors")
    K=sum(q*knn_graph(x,neighbors) for x,q in zip(a,w))
    return SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(K)

def coregularized_spectral(views,k,w=None,gammas=None,penalty=.5,iterations=10,seed=42,max_rows=512):
    """Pairwise co-regularized spectral objective with alternating top eigenspaces."""
    a,w=aligned(views,w,max_rows);g=np.ones(len(a)) if gammas is None else np.asarray(gammas,float)
    if not 1<=k<len(a[0]) or g.shape!=(len(a),) or np.any(g<=0) or not np.isfinite(g).all() or penalty<0 or iterations<1:raise ValueError("Invalid spectral control")
    from scipy.linalg import eigh
    A=[]
    for x,r in zip(a,g):
        K=np.exp(-r*cdist(x,x,"sqeuclidean"));d=K.sum(1)
        A.append(K/np.sqrt(d[:,None]*d[None,:]))
    n=len(a[0])
    def top(M):return eigh(M,subset_by_index=(n-k,n-1))[1]
    U=[top(M) for M in A]
    for _ in range(iterations):
        for i,M in enumerate(A):
            coupled=sum(w[j]*v@v.T for j,v in enumerate(U) if j!=i)
            U[i]=top(M+penalty*coupled)
    Z=np.concatenate([np.sqrt(q)*v for q,v in zip(w,U) if q>0],axis=1)
    Z/=np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-15)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(Z)

ALGORITHMS={n:globals()[n] for n in ("multiview_kmeans","multiview_mixture","multiple_kernel_clustering","consensus_clustering","hierarchical_multiview","multiview_graph","coregularized_spectral")}

# Import after aligned/coassociation definitions to avoid initialization cycles.
from .expert_multiview import ALGORITHMS as EXPERTS
ALGORITHMS.update(EXPERTS)
