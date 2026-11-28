"""Simple stateless representations; no global fit."""
import numpy as np
from .utils import unit,vector
from .statistics import covariance

def random_projection(x,dimension,seed=0):
    x=vector(x)
    if dimension<1: raise ValueError("Invalid dimension")
    r=np.random.default_rng(seed).normal(size=(dimension,len(x)))/np.sqrt(dimension)
    return r@x

def countsketch(x,dimension,seed=0):
    x=vector(x)
    if dimension<1: raise ValueError("Invalid dimension")
    rng=np.random.default_rng(seed)
    bins=rng.integers(dimension,size=len(x))
    signs=rng.choice([-1,1],size=len(x))
    return np.bincount(bins,weights=signs*x,minlength=dimension)

def histogram(x,edges,smoothing=0.):
    x=vector(x); edges=vector(edges)
    if smoothing<0 or np.any(np.diff(edges)<=0): raise ValueError("Invalid histogram")
    if x.min()<edges[0] or x.max()>edges[-1]: raise ValueError("Out of bounds")
    counts=np.histogram(x,bins=edges)[0]+smoothing
    return counts/counts.sum()

def shrink_covariance(x,shrink=.1,eps=1e-6):
    if not 0<=shrink<=1 or eps<=0: raise ValueError("Invalid regularization")
    c=covariance(x)
    return (1-shrink)*c+(shrink*np.trace(c)/len(c)+eps)*np.eye(len(c))
