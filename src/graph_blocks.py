"""Bounded offline block-model controls and positive Bregman clustering."""
import numpy as np
from scipy.special import betaln,gammaln,logsumexp
from sklearn.cluster import KMeans
from .graph_transport import knn_graph

def bregman_clustering(x,k,kind="kl",iterations=100,seed=42,max_rows=20000):
    """Right-sided separable Bregman divergences with arithmetic centroids."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=k<=len(x)<=max_rows or not np.isfinite(x).all() or iterations<1 or kind not in ("kl","is","squared"):
        raise ValueError("Invalid Bregman data")
    if kind!="squared" and np.any(x<=0):raise ValueError("Positive-domain divergence")
    rng=np.random.default_rng(seed);c=x[rng.choice(len(x),k,replace=False)].copy();old=None
    for _ in range(iterations):
        a=x[:,None,:];b=c[None,:,:]
        if kind=="kl":d=np.sum(a*np.log(a/b)-a+b,axis=2)
        elif kind=="is":
            r=a/b;d=np.sum(r-np.log(r)-1,axis=2)
        else:d=np.sum((a-b)**2,axis=2)
        y=d.argmin(1)
        for j in sorted(set(range(k))-set(y)):
            counts=np.bincount(y,minlength=k)
            i=int(np.argmax(np.where(counts[y]>1,d[np.arange(len(y)),y],-np.inf)))
            y[i]=j
        if old is not None and np.array_equal(old,y):break
        c=np.stack([x[y==j].mean(0) for j in range(k)]);old=y.copy()
    return y

def graph(x,neighbors,max_rows):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 2<=len(x)<=max_rows or not np.isfinite(x).all() or not 1<=neighbors<len(x):
        raise ValueError("Bounded finite graph input")
    return (knn_graph(x,neighbors)>0).astype(float)

def block_counts(a,z):
    ids,inv=np.unique(z,return_inverse=True);k=len(ids);n=np.bincount(inv)
    h=np.eye(k)[inv];e=h.T@a@h
    pairs=n[:,None]*n[None,:]
    pairs=pairs.astype(float);np.fill_diagonal(pairs,n*(n-1)/2)
    e=e.copy();np.fill_diagonal(e,np.diag(e)/2)
    i,j=np.triu_indices(k)
    return e[i,j],pairs[i,j],n,e,h

def collapsed_score(a,z,beta_a=.5,beta_b=.5,alpha=None):
    """Integrated undirected Bernoulli block likelihood; optional CRP prior."""
    e,n,counts,_,_=block_counts(a,z)
    value=np.sum(betaln(e+beta_a,n-e+beta_b)-betaln(beta_a,beta_b))
    if alpha is not None:value+=len(counts)*np.log(alpha)+np.sum(gammaln(counts))
    return float(value)

def dc_score(a,z):
    """Profile Poisson degree-corrected block objective (multigraph convention).
    Constants depending only on observed degrees are omitted."""
    _,_,_,_,h=block_counts(a,z);e=h.T@a@h;d=e.sum(1);norm=d[:,None]*d[None,:]
    keep=e>0
    return float(.5*np.sum(e[keep]*np.log(e[keep]/norm[keep])))

def _fixed(x,k,neighbors,iterations,seed,max_rows,score):
    a=graph(x,neighbors,max_rows);n=len(a)
    if not 1<=k<=n or iterations<1:raise ValueError("Invalid fixed block model")
    rng=np.random.default_rng(seed)
    z=KMeans(k,n_init=10,random_state=seed).fit_predict(x)
    if len(set(z))!=k:z=rng.permutation(np.arange(n)%k)
    for _ in range(iterations):
        changes=0
        for i in rng.permutation(n):
            old=z[i]
            if np.count_nonzero(z==old)==1:continue
            v=score(a,z);best=old
            for j in range(k):
                if j==old:continue
                z[i]=j;s=score(a,z)
                if s>v+1e-10:v=s;best=j
            z[i]=best;changes+=best!=old
        if not changes:break
    return z

def stochastic_block(x,k,neighbors=5,iterations=20,seed=42,max_rows=256,beta_a=.5,beta_b=.5):
    if min(beta_a,beta_b)<=0:raise ValueError("Proper beta prior")
    return _fixed(x,k,neighbors,iterations,seed,max_rows,lambda a,z:collapsed_score(a,z,beta_a,beta_b))

def degree_corrected_block(x,k,neighbors=5,iterations=20,seed=42,max_rows=256):
    return _fixed(x,k,neighbors,iterations,seed,max_rows,dc_score)

def nonparametric_block(x,neighbors=5,sweeps=20,alpha=1.,beta_a=.5,beta_b=.5,seed=42,max_rows=128):
    """Collapsed Gibbs sampler with CRP partition and beta-Bernoulli edges."""
    a=graph(x,neighbors,max_rows);n=len(a)
    if min(alpha,beta_a,beta_b)<=0 or sweeps<1:raise ValueError("Proper priors and positive sweeps")
    rng=np.random.default_rng(seed);z=np.zeros(n,int)
    for _ in range(sweeps):
        for i in rng.permutation(n):
            choices=list(np.unique(np.delete(z,i)));choices.append(int(z.max())+1);q=[]
            for k in choices:
                z[i]=k;q.append(collapsed_score(a,z,beta_a,beta_b,alpha))
            q=np.array(q);p=np.exp(q-logsumexp(q));z[i]=rng.choice(choices,p=p/p.sum())
        z=np.unique(z,return_inverse=True)[1]
    return z

ALGORITHMS={n:globals()[n] for n in ("bregman_clustering","stochastic_block","degree_corrected_block","nonparametric_block")}
