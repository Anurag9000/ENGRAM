"""Small bounded offline hierarchical and density comparators.

No labels, no test data, no causal claims. Dense pairwise methods are
deliberately capped; CURE uses the full supplied subset, not its optional
sampling/partition acceleration.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.cluster import KMeans,DBSCAN

def data(x,max_samples):
    a=np.asarray(x,float)
    if a.ndim!=2 or not 1<=len(a)<=max_samples or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Invalid data or sample cap")
    return a

def cure(x,k,representatives=5,shrink=.2,max_samples=500):
    """Representative-point agglomeration with shrinkage toward group means."""
    x=data(x,max_samples);n=len(x)
    if not 1<=k<=n or representatives<1 or not 0<=shrink<=1:raise ValueError("Invalid CURE configuration")
    groups={i:np.array([i]) for i in range(n)};reps={i:x[i:i+1] for i in range(n)}
    distances={(i,j):float(np.linalg.norm(x[i]-x[j])) for i in range(n) for j in range(i+1,n)}
    def representative(ids):
        z=x[ids];mean=z.mean(0);chosen=[int(np.argmax(np.sum((z-mean)**2,axis=1)))]
        d=np.sum((z-z[chosen[0]])**2,axis=1)
        while len(chosen)<min(representatives,len(z)):
            d[chosen]=-1;j=int(np.argmax(d));chosen.append(j)
            d=np.minimum(d,np.sum((z-z[j])**2,axis=1))
        return (1-shrink)*z[chosen]+shrink*mean
    while len(groups)>k:
        a,b=min(distances,key=lambda p:(distances[p],p))
        groups[a]=np.r_[groups[a],groups.pop(b)];reps[a]=representative(groups[a]);reps.pop(b)
        distances={p:v for p,v in distances.items() if a not in p and b not in p}
        for j in groups:
            if j!=a:distances[tuple(sorted((a,j)))]=float(cdist(reps[a],reps[j]).min())
    labels=np.empty(n,int)
    for j,ids in enumerate(groups.values()):labels[ids]=j
    return labels

def rock(x,k,theta=.5,radius=1.,max_samples=700):
    """ROCK link goodness on a thresholded Euclidean similarity graph.

    The radius defines neighbors; theta defines the ROCK size normalization.
    Stop if no positive cross-group links remain, possibly above requested k.
    """
    x=data(x,max_samples);n=len(x)
    if not 1<=k<=n or not 0<theta<1 or radius<=0:raise ValueError("Invalid ROCK configuration")
    A=(cdist(x,x)<=radius).astype(float);np.fill_diagonal(A,0)
    L=A@A;np.fill_diagonal(L,0)
    exponent=1+2*(1-theta)/(1+theta)
    groups={i:[i] for i in range(n)}
    def goodness(a,b,links):
        na,nb=len(groups[a]),len(groups[b])
        return links/((na+nb)**exponent-na**exponent-nb**exponent)
    links={(i,j):L[i,j] for i in range(n) for j in range(i+1,n) if L[i,j]>0}
    while len(groups)>k and links:
        a,b=max(links,key=lambda p:(goodness(*p,links[p]),-p[0],-p[1]))
        updates={}
        for j in groups:
            if j in (a,b):continue
            v=links.get(tuple(sorted((a,j))),0)+links.get(tuple(sorted((b,j))),0)
            if v>0:updates[tuple(sorted((a,j)))]=v
        groups[a].extend(groups.pop(b))
        links={p:v for p,v in links.items() if a not in p and b not in p}
        links.update(updates)
    labels=np.empty(n,int)
    for j,ids in enumerate(groups.values()):labels[ids]=j
    return labels

def shared_neighbor(x,neighbors=10,shared_min=3,min_samples=4,max_samples=3000):
    """SNN density clustering on mutual kNN links, using DBSCAN core rules."""
    x=data(x,max_samples);n=len(x)
    if not 1<=shared_min<=neighbors<n or min_samples<1:raise ValueError("Invalid SNN parameters")
    D=cdist(x,x);np.fill_diagonal(D,np.inf)
    ids=np.argsort(D,axis=1,kind="stable")[:,:neighbors]
    A=np.zeros((n,n),dtype=np.float32);A[np.arange(n)[:,None],ids]=1
    shared=A@A.T
    connected=(A>0)&(A.T>0)&(shared>=shared_min)
    dissimilarity=np.where(connected,0.,1.);np.fill_diagonal(dissimilarity,0.)
    return DBSCAN(eps=.5,min_samples=min_samples,metric="precomputed").fit_predict(dissimilarity)

def possibilistic_cmeans(x,k,m=2.,iterations=100,tol=1e-6,seed=42,eta=None,eta_scale=1.,max_samples=50000):
    """Fixed-scale PCM with K-means initialization; no normalized memberships.

    Typicalities are independent across centers. Coincident clusters are a
    known possibility, and the returned hard assignment is only a readout.
    """
    x=data(x,max_samples)
    if not 1<=k<=len(x) or m<=1 or iterations<1 or tol<0 or eta_scale<=0:raise ValueError("Invalid PCM")
    km=KMeans(k,n_init=10,random_state=seed).fit(x);c=km.cluster_centers_.copy()
    if eta is None:
        D=cdist(x,c,"sqeuclidean")
        eta=np.array([max(1e-10,D[km.labels_==j,j].mean()) if np.any(km.labels_==j) else max(1e-10,D[:,j].mean()) for j in range(k)])*eta_scale
    else:eta=np.broadcast_to(np.asarray(eta,float),(k,))
    if np.any(eta<=0) or not np.isfinite(eta).all():raise ValueError("Positive typicality scales")
    for _ in range(iterations):
        u=1/(1+(cdist(x,c,"sqeuclidean")/eta)**(1/(m-1)))
        w=u**m;new=(w.T@x)/np.maximum(w.sum(0)[:,None],1e-300)
        if np.linalg.norm(new-c)<=tol:c=new;break
        c=new
    return np.argmax(1/(1+(cdist(x,c,"sqeuclidean")/eta)**(1/(m-1))),axis=1)

ALGORITHMS={n:globals()[n] for n in ("cure","rock","shared_neighbor","possibilistic_cmeans")}
