"""Optional upstream KLL/t-digest sketches and recursive discrepancy views.

The adapters use upstream implementations, not renamed fixed compactors.
No deterministic KLL bitwise replay claim: its upstream randomization is
not controlled by the NumPy experiment seed.
"""
import numpy as np
from .utils import vector

def kll_quantiles(x,q=(.1,.5,.9),k=200):
    import datasketches
    x=vector(x);q=vector(q)
    if np.any((q<0)|(q>1)) or not 8<=k<=65535:raise ValueError("Invalid KLL rank/capacity")
    a=datasketches.kll_doubles_sketch(k)
    a.update(np.ascontiguousarray(x,dtype=np.float64))
    return np.asarray(a.get_quantiles(q.tolist()),float)

def tdigest_quantiles(x,q=(.1,.5,.9),compression=100):
    """Upstream Apache DataSketches t-digest, finite centroid approximation."""
    import datasketches
    x=vector(x);q=vector(q)
    if np.any((q<0)|(q>1)) or not 20<=compression<=1000:raise ValueError("Invalid t-digest rank/compression")
    a=datasketches.tdigest_double(compression)
    a.update(np.ascontiguousarray(x,dtype=np.float64))
    a.compress()
    return np.array([a.get_quantile(float(v)) for v in q])

def recursive_divergence(x,window=8,distance="dist.wasserstein1",distance_params=None):
    """Adjacent nonoverlapping blocks of an ordered scalar series.

    Returns a scalar sample of successive discrepancies, suitable for a
    subsequent typed statistic or distributional comparison. Does not use
    rows beyond the supplied observation/window.
    """
    from .registry import resolve
    x=vector(x)
    if window<2 or len(x)<2*window:raise ValueError("Need two complete blocks")
    m=resolve(distance,"distance")
    if m.function is None or m.inputs!=("scalar_sample","scalar_sample"):raise ValueError("Scalar-sample discrepancy required")
    blocks=x[:len(x)//window*window].reshape(-1,window)
    v=np.array([m.function(a,b,**(distance_params or {})) for a,b in zip(blocks[:-1],blocks[1:])])
    if not np.isfinite(v).all() or np.any(v<0):raise ValueError("Finite nonnegative discrepancy required")
    return v
