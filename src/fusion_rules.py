"""Absolute and relative multi-view fusion; relative scores cannot establish novelty."""
import numpy as np
from scipy.stats import rankdata

def weights(w):
    w=np.asarray(w,float)
    if w.ndim!=1 or not len(w) or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:raise ValueError("Invalid weights")
    return w/w.sum()

def aggregate(d,w,mode="fixed"):
    w=weights(w);d=np.asarray(d,float)
    if d.shape!=w.shape or np.isnan(d).any() or np.any(d<0):raise ValueError("Invalid distances")
    active=w>0;d=d[active];w=w[active]
    if mode=="maximum":return float(d.max())
    if mode=="median":
        i=np.argsort(d,kind="stable")
        return float(d[i[np.searchsorted(np.cumsum(w[i]),.5,side="left")]])
    if mode=="bounded_distance":d=np.divide(d,1+d,out=np.ones_like(d),where=np.isfinite(d))
    return float(d@w)

def rank_aggregation(scores,w):
    w=weights(w);s=np.asarray(scores,float)
    if s.ndim!=2 or s.shape[1]!=len(w) or not len(s) or np.isnan(s).any() or np.any(s<0):raise ValueError("Invalid scores")
    r=rankdata(s[:,w>0],axis=0,method="average")
    return ((r-1)/max(1,len(s)-1))@w[w>0]

def consensus(scores,w):
    """Weighted vote disagreement; ties share votes."""
    w=weights(w);s=np.asarray(scores,float)
    if s.ndim!=2 or s.shape[1]!=len(w) or not len(s) or np.isnan(s).any() or np.any(s<0):raise ValueError("Invalid scores")
    s=s[:,w>0];w=w[w>0];best=s==s.min(0)
    return 1-(best/best.sum(0))@w


def pareto_front(scores,w):
    """Nondominated membership in positively weighted view coordinates."""
    w=weights(w);s=np.asarray(scores,float)
    if s.ndim!=2 or not len(s) or s.shape[1]!=len(w) or np.isnan(s).any() or np.any(s<0):raise ValueError("Invalid score matrix")
    s=s[:,w>0];out=np.ones(len(s),bool)
    for i,x in enumerate(s):
        out[i]=not np.any(np.all(s<=x,axis=1)&np.any(s<x,axis=1))
    return out
