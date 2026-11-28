"""Bounded local sequential PCA and manifold distance signatures."""
import numpy as np
from .utils import vector

def incremental_pca(x,rank=2,batch_size=32,max_rows=50000,max_dimension=2048):
    """Incremental SVD fitting across ordered complete batches; final transform.

    Uses sklearn IncrementalPCA. Fits only supplied rows; output coordinates
    are local to this fitted model and not aligned across independent windows.
    This is not a live global transform updated during pointwise evaluation.
    """
    from sklearn.decomposition import IncrementalPCA
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=rank<=min(x.shape) or not rank<=batch_size or len(x)>max_rows or x.shape[1]>max_dimension or not np.isfinite(x).all():raise ValueError("Invalid bounded incremental PCA")
    m=IncrementalPCA(n_components=rank,batch_size=batch_size)
    m.fit(x)
    return m.transform(x)

def manifold_signature(x,neighbors=5,grid_size=64,max_rows=512):
    """Coordinate-free finite within-cloud geodesic quantile signature.
    Connected kNN graph is required. This is a local manifold representation,
    not an atlas or globally aligned manifold coordinates.
    """
    from .measure_geometry import geodesic_matrix
    if not 2<=grid_size<=4096:raise ValueError("Invalid quantile grid")
    D=geodesic_matrix(x,neighbors,max_rows)
    if not np.isfinite(D).all():raise ValueError("Disconnected manifold graph")
    return np.quantile(D[np.triu_indices(len(D),1)],np.linspace(0,1,grid_size))

def gaussian_mdl_quantized(x,resolution=.01,variance_floor=None):
    """Two-part diagonal Gaussian code-length approximation in nats.

    Explicit observation quantization width, fitted mean/variance parameter
    cost d log(n), and density-times-bin approximation to discrete mass.
    Small-bin approximation; not universal MDL or exact arithmetic coding.
    """
    from .remaining_statistics import mdl_gaussian
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all() or resolution<=0:raise ValueError("Finite quantized matrix required")
    floor=resolution**2 if variance_floor is None else variance_floor
    if floor<resolution**2:raise ValueError("Variance floor must cover bin resolution")
    return float(mdl_gaussian(x,variance_floor=floor)-x.size*np.log(resolution))
