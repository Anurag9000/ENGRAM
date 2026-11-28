"""Paired observations must already be aligned by sample identity."""
import numpy as np

def cross_covariance(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2:
        raise ValueError("Aligned sample matrices required")
    return (a-a.mean(0)).T@(b-b.mean(0))/(len(a)-1)

def linear_cka(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    cross=cross_covariance(a,b)
    den=np.linalg.norm(cross_covariance(a,a))*np.linalg.norm(cross_covariance(b,b))
    if den<=0: raise ValueError("Degenerate CKA")
    return float(np.linalg.norm(cross)**2/den)

def joint(*a):
    a=[np.asarray(x) for x in a]
    if not a or any(x.ndim!=2 or len(x)!=len(a[0]) for x in a):
        raise ValueError("Aligned matrices required")
    return np.concatenate(a,axis=1)
