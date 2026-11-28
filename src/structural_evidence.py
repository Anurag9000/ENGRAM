"""Retained-bank structural evidence, separate from semantic labels.

Bank holdouts are not independent population samples: representative selection
may have affected them. These are practical effect/gain checks, not p-values
or guarantees of equivalence. All computation uses available past/current state.
"""
import numpy as np
from scipy.spatial.distance import cdist

def bank_mmd(a,b,bandwidth=1.):
    if not np.isfinite(bandwidth) or bandwidth<=0:raise ValueError("Positive bandwidth")
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b):raise ValueError("Vector banks required")
    def K(x,y):return np.exp(-cdist(x,y,"sqeuclidean")/(2*bandwidth**2))
    return max(0.,float(K(a,a).mean()+K(b,b).mean()-2*K(a,b).mean()))

def medoid(bank,distance):
    return min(range(len(bank)),key=lambda j:sum(distance(v,bank[j]) for v in bank))

def split_holdout(bank,distance,minimum):
    # Fixed holdout partition; no optimization of holdout membership.
    if len(bank)<2*minimum+2:return None
    fit=list(bank[::2]);test=list(bank[1::2])
    if len(fit)<2 or len(test)<2:return None
    D=np.asarray([[distance(a,b) for b in fit] for a in fit])
    if not np.isfinite(D).all():return None
    a,b=np.unravel_index(np.argmax(D+D.T),D.shape)
    if a==b:return None
    labels=np.argmin(D[:,[a,b]],axis=1)
    groups=[[v for v,j in zip(fit,labels) if j==k] for k in (0,1)]
    if not all(groups):return None
    reps=[g[medoid(g,distance)] for g in groups];single=fit[medoid(fit,distance)]
    old=float(np.mean([distance(v,single) for v in test]))
    new=float(np.mean([min(distance(v,r) for r in reps) for v in test]))
    if not np.isfinite([old,new]).all() or old<=0:return None
    # Rebuild only from retained observations; no unseen history partition.
    assignment=[int(np.argmin([distance(v,r) for r in reps])) for v in bank]
    rebuilt=[[i for i,j in enumerate(assignment) if j==k] for k in (0,1)]
    if min(map(len,rebuilt))<minimum:return None
    return rebuilt,{"holdout_gain":float((old-new)/old),"holdout_old":old,"holdout_new":new,
                    "fit_count":len(fit),"holdout_count":len(test)}

def merge_holdout(a,b,distance,min_support,bandwidth,max_mmd,loss_tolerance):
    if min(len(a),len(b))<min_support:return None
    af,at=a[::2],a[1::2];bf,bt=b[::2],b[1::2]
    if not at or not bt:return None
    scores=[]
    for j in range(len(a[0])):
        x=np.stack([v[j] for v in af]);y=np.stack([v[j] for v in bf])
        if x.ndim!=2 or y.ndim!=2:return None
        scores.append(bank_mmd(x,y,bandwidth))
    if max(scores)>max_mmd:return None
    old_a=af[medoid(af,distance)];old_b=bf[medoid(bf,distance)]
    fit=af+bf;merged=fit[medoid(fit,distance)]
    old=float(np.mean([distance(v,old_a) for v in at]+[distance(v,old_b) for v in bt]))
    new=float(np.mean([distance(v,merged) for v in at+bt]))
    if not np.isfinite([old,new]).all() or new-old>loss_tolerance:return None
    return {"mmd2_by_view":scores,"holdout_old":old,"holdout_new":new,"holdout_count":len(at)+len(bt)}
