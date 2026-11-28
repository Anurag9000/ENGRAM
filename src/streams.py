"""Evaluator-side ordering. Learner only receives vectors in the resulting order."""
import numpy as np

def order_indices(ids,labels,kind="iid",seed=42):
    ids=np.asarray(ids,dtype=int)
    rng=np.random.default_rng(seed)
    if kind=="iid": return rng.permutation(ids)
    classes=rng.permutation(np.unique(labels[ids]))
    groups=[rng.permutation(ids[labels[ids]==c]).tolist() for c in classes]
    if kind=="class_blocks":
        return np.asarray([i for g in groups for i in g],dtype=int)
    if kind=="recurrence":
        pieces=[np.array_split(g,3) for g in groups]
        return np.concatenate([p[j] for j in range(3) for p in pieces]).astype(int)
    if kind=="emergence_overlap":
        result=[]
        for j in range(len(groups)):
            active=groups[:j+1]
            quota=sum(len(g) for g in active)//(len(groups)-j)
            for _ in range(quota):
                avail=[g for g in active if g]
                if not avail: break
                result.append(avail[int(rng.integers(len(avail)))].pop())
        result.extend(rng.permutation([i for g in groups for i in g]).tolist())
        return np.asarray(result,dtype=int)
    raise ValueError("Unknown stream kind: "+kind)
