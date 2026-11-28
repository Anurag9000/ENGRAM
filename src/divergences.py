"""Distances; probability and matrix domains are checked, not silently coerced."""
import numpy as np
from scipy import spatial, stats, special, linalg
from .utils import vector, unit

def pair(a,b):
    a,b=vector(a),vector(b)
    if a.shape != b.shape:
        raise ValueError("Dimension mismatch")
    return a,b

def l2(a,b):
    a,b=pair(a,b)
    return float(np.linalg.norm(a-b))

def l2sq(a,b):
    a,b=pair(a,b)
    return float(np.dot(a-b,a-b))

def l1(a,b):
    a,b=pair(a,b)
    return float(np.abs(a-b).sum())

def cosine(a,b):
    a,b=pair(a,b)
    return float(1-np.clip(unit(a)@unit(b),-1,1))

def angular(a,b):
    return float(np.arccos(np.clip(1-cosine(a,b),-1,1)))

def probs(a,b):
    a,b=pair(a,b)
    if np.any(a<0) or np.any(b<0) or not np.isclose(a.sum(),1) or not np.isclose(b.sum(),1):
        raise ValueError("Expected aligned normalized probability masses")
    return a,b

def kl(a,b):
    a,b=probs(a,b)
    return float(np.sum(special.rel_entr(a,b)))

def js(a,b):
    a,b=probs(a,b)
    m=(a+b)/2
    return (kl(a,m)+kl(b,m))/2

def hellinger(a,b):
    a,b=probs(a,b)
    return float(np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2))

def tv(a,b):
    a,b=probs(a,b)
    return float(np.abs(a-b).sum()/2)

def wasserstein1(a,b):
    return float(stats.wasserstein_distance(vector(a),vector(b)))

def ks(a,b):
    return float(stats.ks_2samp(vector(a),vector(b)).statistic)

def empirical(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim != 2 or b.ndim != 2 or not len(a) or not len(b) or a.shape[1]!=b.shape[1]:
        raise ValueError("Expected two nonempty sets in same feature space")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite sample")
    return a,b

def mmd2(a,b,gamma=1.0):
    a,b=empirical(a,b)
    if gamma<=0: raise ValueError("gamma must be positive")
    kernel=lambda x,y: np.exp(-gamma*spatial.distance.cdist(x,y,"sqeuclidean"))
    return float(max(0,kernel(a,a).mean()+kernel(b,b).mean()-2*kernel(a,b).mean()))

def energy2(a,b):
    a,b=empirical(a,b)
    d=spatial.distance.cdist
    return float(max(0,2*d(a,b).mean()-d(a,a).mean()-d(b,b).mean()))

def sliced_wasserstein(a,b, projections=32, seed=0):
    a,b=empirical(a,b)
    if projections<1: raise ValueError("Need projections")
    rng=np.random.default_rng(seed)
    directions=rng.normal(size=(projections,a.shape[1]))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    return float(np.mean([wasserstein1(a@u,b@u) for u in directions]))

def symmetric(a):
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all() or not np.allclose(a,a.T):
        raise ValueError("Expected finite symmetric square matrix")
    return (a+a.T)/2

def psd_root(a):
    a=symmetric(a)
    w,v=np.linalg.eigh(a)
    if w.min() < -1e-9*max(1,np.abs(w).max()):
        raise ValueError("Expected PSD")
    return (v*np.sqrt(np.maximum(w,0)))@v.T

def bures2(a,b):
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape: raise ValueError("Matrix shape mismatch")
    root=psd_root(a)
    psd_root(b)
    return float(max(0,np.trace(a+b-2*psd_root(root@b@root))))

def log_euclidean(a,b):
    def log_spd(x):
        w,v=np.linalg.eigh(symmetric(x))
        if np.any(w<=0): raise ValueError("Expected SPD")
        return (v*np.log(w))@v.T
    a,b=log_spd(a),log_spd(b)
    if a.shape!=b.shape: raise ValueError("Matrix shape mismatch")
    return float(np.linalg.norm(a-b))

def principal_angles(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=2 or b.ndim!=2 or a.shape[0]!=b.shape[0] or a.shape[1]!=b.shape[1]:
        raise ValueError("Equal-dimensional subspaces required")
    if np.linalg.matrix_rank(a)!=a.shape[1] or np.linalg.matrix_rank(b)!=b.shape[1]:
        raise ValueError("Basis must have full column rank")
    return float(np.linalg.norm(linalg.subspace_angles(a,b)))

def dtw(a,b):
    a,b=vector(a),vector(b)
    # Streaming row recurrence; no full cost matrix.
    prev=np.full(len(b)+1,np.inf); prev[0]=0
    for x in a:
        cur=np.full_like(prev,np.inf)
        for j,y in enumerate(b,1):
            cur[j]=abs(x-y)+min(cur[j-1],prev[j],prev[j-1])
        prev=cur
    return float(prev[-1])
