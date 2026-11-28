"""Deterministic central-plus-diverse exemplar selection."""
import numpy as np

def retain(exemplars,x,mean,capacity):
    if capacity<=0: return []
    candidates=[np.asarray(y).copy() for y in exemplars]+[np.asarray(x).copy()]
    if len(candidates)<=capacity: return candidates
    pool=np.stack(candidates)
    first=int(np.argmin(((pool-mean)**2).sum(axis=1)))
    chosen=[first]
    while len(chosen)<capacity:
        d=((pool[:,None,:]-pool[chosen][None,:,:])**2).sum(axis=2).min(axis=1)
        d[chosen]=-np.inf
        chosen.append(int(np.argmax(d)))
    return [pool[i].copy() for i in chosen]


def select_bank(exemplars,x,mean,capacity,policy="central_diverse",seed=42,step=1):
    """Bounded candidate-set selection, not a whole-history optimal coreset."""
    if capacity<=0:return []
    if policy=="central_diverse":return retain(exemplars,x,mean,capacity)
    bank=[np.asarray(e).copy() for e in exemplars];x=np.asarray(x).copy()
    if policy=="reservoir":
        if len(bank)<capacity:return bank+[x]
        j=int(np.random.default_rng(np.random.SeedSequence([seed,step])).integers(max(step,len(bank))))
        if j<capacity:bank[j]=x
        return bank
    pool=np.stack(bank+[x])
    if len(pool)<=capacity:return [a.copy() for a in pool]
    if policy=="boundary":
        # Farthest from current center; may overrepresent outliers.
        idx=np.argsort(np.sum((pool-mean)**2,axis=1),kind="stable")[-capacity:]
    elif policy=="density":
        # Choose smallest mean neighbor distance within retained candidates.
        d=np.sum((pool[:,None,:]-pool[None,:,:])**2,axis=-1)
        np.fill_diagonal(d,np.inf);k=min(3,len(pool)-1)
        score=np.sort(d,axis=1)[:,:k].mean(1)
        idx=np.argsort(score,kind="stable")[:capacity]
    elif policy=="kcenter":
        # Farthest-first over candidate set, deterministic first representative.
        idx=[0];d=np.sum((pool-pool[0])**2,axis=1)
        while len(idx)<capacity:
            d[idx]=-np.inf;j=int(np.argmax(d));idx.append(j)
            d=np.minimum(d,np.sum((pool-pool[j])**2,axis=1))
    elif policy=="central":
        idx=np.argsort(np.sum((pool-mean)**2,axis=1),kind="stable")[:capacity]
    else:raise ValueError("Unknown exemplar selection policy")
    return [pool[i].copy() for i in idx]
