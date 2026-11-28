"""Bounded aligned-view clustering with explicit generative expert conventions."""
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans,SpectralClustering
def aligned(*a,**k):
    from .multiview_controls import aligned as fn
    return fn(*a,**k)
def coassociation(*a,**k):
    from .multiview_controls import coassociation as fn
    return fn(*a,**k)
from .graph_transport import knn_graph

def expert_fit(views,k,mode="product",iterations=100,seed=42,reg=1e-5,max_rows=2048,tol=1e-6):
    """Shared component labels, independent diagonal Gaussian view emissions.

    Product: p(x|c)=prod_v p_v(x_v|c).
    Mixture: p(x|c)=sum_v w_cv p_v(x_v|c) prod_{u!=v} q_u(x_u).
    q_u is a fixed broad, label-free fitted Gaussian background. This
    normalized density handles different view dimensions without adding
    incomparable marginal likelihoods. EM uses joint component/expert
    responsibilities in the mixture case.
    """
    x,_=aligned(views,None,max_rows);n=len(x[0]);V=len(x)
    if not 1<=k<n or mode not in ("product","mixture") or reg<=0 or iterations<1 or tol<0:raise ValueError("Invalid expert model")
    y=KMeans(k,n_init=10,random_state=seed).fit_predict(np.concatenate(x,1))
    means=[np.stack([a[y==j].mean(0) if np.any(y==j) else a[j] for j in range(k)]) for a in x]
    variances=[np.stack([a[y==j].var(0)+reg if np.sum(y==j)>1 else a.var(0)+reg for j in range(k)]) for a in x]
    priors=np.maximum(np.bincount(y,minlength=k),1).astype(float);priors/=priors.sum()
    mix=np.full((k,V),1/V)
    def ll(a,m,v):return -.5*(np.log(2*np.pi*v).sum(-1)[None,:]+((a[:,None,:]-m[None,:,:])**2/v[None,:,:]).sum(-1))
    background=np.stack([ll(a,a.mean(0)[None,:],(4*a.var(0)+reg)[None,:])[:,0] for a in x],1)
    def estep():
        L=np.stack([ll(a,m,v) for a,m,v in zip(x,means,variances)],2)
        if mode=="product":
            score=L.sum(2)+np.log(priors);normal=logsumexp(score,1)
            R=np.exp(score-normal[:,None]);return R,np.broadcast_to(R[:,:,None],(n,k,V)),float(normal.sum())
        score=L+background.sum(1)[:,None,None]-background[:,None,:]+np.log(priors)[None,:,None]+np.log(mix)[None,:,:]
        normal=logsumexp(score.reshape(n,-1),1);Q=np.exp(score-normal[:,None,None])
        return Q.sum(2),Q,float(normal.sum())
    trace=[]
    for _ in range(iterations):
        R,Q,L=estep();trace.append(L)
        if len(trace)>1 and abs(trace[-1]-trace[-2])<=tol*(1+abs(trace[-2])):break
        nk=R.sum(0);priors=np.maximum(nk,1e-12);priors/=priors.sum()
        if mode=="mixture":
            mix=np.maximum(Q.sum(0),1e-12);mix/=mix.sum(1,keepdims=True)
        for v,a in enumerate(x):
            r=Q[:,:,v]
            for j in range(k):
                mass=r[:,j].sum()
                if mass<1e-12:continue
                means[v][j]=r[:,j]@a/mass
                variances[v][j]=np.maximum(r[:,j]@(a-means[v][j])**2/mass,reg)
    R,Q,L=estep()
    return {"labels":R.argmax(1),"responsibilities":R,"weights":mix,"log_likelihood":L,"trace":trace}

def product_experts(views,k,**params):return expert_fit(views,k,mode="product",**params)["labels"]
def mixture_experts(views,k,**params):return expert_fit(views,k,mode="mixture",**params)["labels"]

def evidence_accumulation(views,k,base_counts=(2,3,4),repeats=3,seed=42,max_rows=2048):
    """Repeated base partitions of different granularities, average linkage
    on coassociation dissimilarity, not vote over unaligned label IDs."""
    from scipy.cluster.hierarchy import linkage,cut_tree
    from scipy.spatial.distance import squareform
    x,_=aligned(views,None,max_rows);n=len(x[0])
    if not 1<=k<=n or not base_counts or any(not 1<=c<=n for c in base_counts) or not 1<=repeats<=20:raise ValueError("Invalid ensemble")
    p=[KMeans(c,n_init=1,random_state=seed+i*1000+j*20+r).fit_predict(a) for i,a in enumerate(x) for j,c in enumerate(base_counts) for r in range(repeats)]
    d=np.clip(1-coassociation(p),0,1);np.fill_diagonal(d,0)
    return cut_tree(linkage(squareform(d,checks=False),method="average"),n_clusters=k).ravel()

def multiplex_clustering(views,k,neighbors=5,coupling=1.,gamma=1.,seed=42,max_rows=512,max_vertices=2048):
    """Supra-adjacency spectral clustering with aligned identity interlinks.
    Embed all layer vertices, concatenate each observation's layer rows,
    then cluster the single common observation identity."""
    from scipy.linalg import eigh
    x,_=aligned(views,None,max_rows);n=len(x[0]);V=len(x)
    if not 1<=k<n or not 1<=neighbors<n or coupling<=0 or gamma<=0 or n*V>max_vertices:raise ValueError("Invalid bounded multiplex graph")
    A=np.zeros((n*V,n*V));I=np.eye(n)*coupling
    for i,a in enumerate(x):
        for j in range(V):
            A[i*n:(i+1)*n,j*n:(j+1)*n]=knn_graph(a,neighbors,gamma) if i==j else I
    d=A.sum(1);S=A/np.sqrt(d[:,None]*d[None,:])
    U=eigh(S,subset_by_index=(n*V-k,n*V-1))[1]
    Z=U.reshape(V,n,k).transpose(1,0,2).reshape(n,V*k)
    Z/=np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-15)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(Z)

def multiobjective_clustering(views,k,iterations=50,seed=42,max_rows=2048):
    """Pareto nondominated centroid assignments with equal-weight tie-break.
    Local heuristic, not a guarantee of a global Pareto-optimal partition."""
    from .fusion_rules import pareto_front
    x,_=aligned(views,None,max_rows);n=len(x[0])
    if not 1<=k<=n or iterations<1:raise ValueError("Invalid multiobjective control")
    rng=np.random.default_rng(seed);idx=rng.choice(n,k,replace=False)
    centers=[a[idx].copy() for a in x];old=None
    for _ in range(iterations):
        D=np.stack([((a[:,None,:]-c[None,:,:])**2).mean(2) for a,c in zip(x,centers)],2)
        y=np.array([np.argmin(np.where(pareto_front(d,np.ones(len(x))),d.mean(1),np.inf)) for d in D])
        for j in sorted(set(range(k))-set(y)):
            count=np.bincount(y,minlength=k);i=int(np.argmax(np.where(count[y]>1,D[np.arange(n),y].mean(1),-np.inf)));y[i]=j
        if old is not None and np.array_equal(old,y):break
        centers=[np.stack([a[y==j].mean(0) for j in range(k)]) for a in x];old=y.copy()
    return y

ALGORITHMS={n:globals()[n] for n in ("product_experts","mixture_experts","evidence_accumulation","multiplex_clustering","multiobjective_clustering")}
