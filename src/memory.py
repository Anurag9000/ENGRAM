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
