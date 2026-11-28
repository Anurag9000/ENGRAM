"""Finite metric-space representation of sampled manifold geometry.

A connected symmetric k-nearest-neighbor graph is converted to its intrinsic
shortest-path metric. Repeated points are deduplicated explicitly. Independent
samples can be compared by geodesic-distance distributions; this is not a
complete metric-space invariant or a learned manifold atlas.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import wasserstein_distance

def manifold(x,k=3,max_points=512):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or not isinstance(k,int) or not isinstance(max_points,int) or k<1 or max_points<2 or len(x)>max_points:
        raise ValueError("Invalid finite manifold sample or cap")
    x=np.unique(x,axis=0);n=len(x)
    if n<=k or x.shape[1]<1:raise ValueError("Manifold requires more unique points than neighbors")
    d=cdist(x,x)
    if not np.isfinite(d).all() or np.any(d[np.triu_indices(n,1)]<=0):raise ValueError("Degenerate metric")
    np.fill_diagonal(d,np.inf)
    nearest=np.argsort(d,axis=1,kind="stable")[:,:k]
    edges=np.zeros((n,n),bool)
    edges[np.arange(n)[:,None],nearest]=True
    edges|=edges.T
    g=shortest_path(csr_matrix(np.where(edges,d,0.)),directed=False)
    if not np.isfinite(g).all():raise ValueError("Disconnected manifold graph")
    return (g+g.T)/2

def geodesic_profile_distance(a,b):
    def profile(x):
        x=np.asarray(x,float)
        if (x.ndim!=2 or x.shape[0]!=x.shape[1] or len(x)<2 or not np.isfinite(x).all()
            or not np.allclose(x,x.T) or not np.allclose(np.diag(x),0) or np.any(x<0)):
            raise ValueError("Expected finite symmetric geodesic matrix")
        return x[np.triu_indices(len(x),1)]
    return float(wasserstein_distance(profile(a),profile(b)))
