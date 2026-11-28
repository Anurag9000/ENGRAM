"""Fixed fusion for already comparable scores."""
import numpy as np

def weighted(scores,weights):
    s,w=np.asarray(scores,float),np.asarray(weights,float)
    if s.shape!=w.shape or np.any(w<0) or not np.isfinite(w).all():
        raise ValueError("Invalid fusion inputs")
    good=np.isfinite(s)&(w>0)
    if not good.any(): raise ValueError("No supported view")
    return float(np.dot(s[good],w[good])/w[good].sum())

def robust_standardize(value,reference,eps=1e-8):
    r=np.asarray(reference,float)
    if not len(r) or not np.isfinite(r).all(): raise ValueError("Invalid reference")
    med=np.median(r)
    return float((value-med)/max(1.4826*np.median(np.abs(r-med)),eps))
