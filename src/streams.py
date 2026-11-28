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
    if kind=="gradual":
        # Each phase shifts the sampling preference to an adjacent class,
        # while all classes retain a positive sampling probability.
        result=[];n=len(ids)
        for t in range(n):
            p=t/max(1,n-1)*(len(groups)-1);centers=np.arange(len(groups))
            w=np.exp(-.5*((centers-p)/.75)**2)+.03
            w*=np.array([bool(g) for g in groups]);w/=w.sum()
            j=int(rng.choice(len(groups),p=w));result.append(groups[j].pop())
        return np.array(result)
    if kind=="prior_shift":
        # Change class sampling probabilities without replacing/duplicating IDs.
        result=[];n=len(ids)
        for t in range(n):
            favored=0 if t<n//2 else len(groups)-1
            w=np.ones(len(groups));w[favored]=8.;w*=np.array([bool(g) for g in groups]);w/=w.sum()
            result.append(groups[int(rng.choice(len(groups),p=w))].pop())
        return np.asarray(result,int)
    if kind=="support_disappearance":
        # One group is absent in the middle and recurs at the end.
        first,late=np.array_split(groups[0],2)
        middle=rng.permutation([v for g in groups[1:] for v in g])
        return np.r_[first,middle,late].astype(int)
    if kind=="rare_bursts":
        # Release a subset of each class late; no duplication or omitted IDs.
        delayed=[];normal=[]
        for j,g in enumerate(groups):
            cut=len(g)//2 if j==0 else len(g)//10
            delayed.extend(g[:cut]);normal.extend(g[cut:])
        a=rng.permutation(normal);b=rng.permutation(delayed)
        t=len(a)*2//3
        return np.r_[a[:t],b,a[t:]].astype(int)
    raise ValueError("Unknown stream kind: "+kind)
