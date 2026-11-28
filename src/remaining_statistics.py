"""Finite, explicitly bounded numerical estimators for typed views."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from .utils import vector
from .dependence import matrix,paired

def _graph(a):
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not len(a) or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a,a.T) or np.any(np.diag(a)!=0):
        raise ValueError("Nonnegative symmetric loop-free adjacency required")
    return a

def modularity(a,labels,resolution=1.):
    a=_graph(a);labels=np.asarray(labels)
    if labels.shape!=(len(a),) or resolution<=0:raise ValueError("Aligned partition required")
    d=a.sum(1);m=d.sum()
    if m==0:raise ValueError("Modularity undefined for empty graph")
    return float(sum(a[np.ix_(labels==k,labels==k)].sum()-resolution*d[labels==k].sum()**2/m for k in np.unique(labels))/m)

def geodesic_dimension(x,neighbors=8,k=5,max_rows=1024):
    """Mean local Levina-Bickel dimension estimate in kNN path geometry."""
    x=matrix(x);n=len(x)
    if not 2<=k<=neighbors<n<=max_rows:raise ValueError("Invalid graph/dimension support")
    d=cdist(x,x);np.fill_diagonal(d,np.inf)
    idx=np.argsort(d,axis=1,kind="stable")[:,:neighbors]
    edges=np.full((n,n),np.inf);edges[np.arange(n)[:,None],idx]=d[np.arange(n)[:,None],idx]
    edges=np.minimum(edges,edges.T)
    if np.any(edges==0):raise ValueError("Duplicate points need explicit handling")
    np.fill_diagonal(edges,0)
    g=shortest_path(edges,directed=False)
    r=np.sort(g,axis=1)[:,1:k+1]
    if not np.isfinite(r).all() or np.any(r<=0):raise ValueError("Insufficient connected neighbors")
    z=np.log(r[:,-1,None]/r[:,:-1]).mean(1)
    if np.any(z<=0):raise ValueError("Degenerate local dimension")
    return float(np.mean(1/z))

def hartigan_dip(x):
    """Optional diptest implementation; returns statistic, not p-value."""
    import diptest
    x=vector(x)
    if len(x)<4:raise ValueError("Dip requires at least four observations")
    return float(diptest.dipstat(x))

def silverman_modality(x,modes=1,tol=1e-4,max_rows=2048,grid_size=1024):
    """Approximate Gaussian KDE critical bandwidth via finite grid mode counts.
    Finite-grid statistic only, not a calibrated Silverman test.
    """
    x=vector(x)
    if not 4<=len(x)<=max_rows or modes<1 or tol<=0 or not 64<=grid_size<=4096:raise ValueError("Invalid modality support")
    scale=x.std()
    if scale==0:return 0.
    z=(x-x.mean())/scale
    def count(h):
        grid=np.linspace(z.min()-3*h,z.max()+3*h,grid_size)
        f=np.exp(-.5*((grid[:,None]-z)/h)**2).mean(1)
        return int(np.sum((f[1:-1]>f[:-2])&(f[1:-1]>=f[2:])))
    lo,hi=max(tol,4*np.ptp(z)/grid_size),max(1.,np.ptp(z))
    if count(lo)<=modes:return lo*scale
    while hi-lo>tol:
        mid=(lo+hi)/2
        if count(mid)>modes:lo=mid
        else:hi=mid
    return float(hi*scale)

def mdl_gaussian(x,variance_floor=1e-6):
    """Two-part BIC-style Gaussian codelength in nats, not universal MDL."""
    x=matrix(x)
    if len(x)<2 or variance_floor<=0:raise ValueError("Insufficient Gaussian support")
    n,d=x.shape;v=np.maximum(x.var(0),variance_floor)
    return float(.5*np.sum(n*np.log(2*np.pi*v)+((x-x.mean(0))**2/v).sum(0))+d*np.log(n))

def state_innovation(x,lag=1,ridge=1e-3,train_fraction=.5):
    """Fit a linear autoregressive predictor on a prefix, return suffix residuals."""
    x=matrix(x);n,d=x.shape;cut=int(n*train_fraction)
    if lag<1 or ridge<=0 or not 0<train_fraction<1 or cut<=lag or cut>=n:raise ValueError("Invalid innovation support")
    rows=np.array([x[t-lag:t].ravel() for t in range(lag,n)])
    rows=np.c_[np.ones(len(rows)),rows];y=x[lag:];a=rows[:cut-lag]
    w=np.linalg.solve(a.T@a+ridge*np.eye(a.shape[1]),a.T@y[:cut-lag])
    return y[cut-lag:]-rows[cut-lag:]@w

def lyapunov(x,lag=1,embedding=3,theiler=5,horizon=8,max_rows=2048):
    """Rosenstein-style finite divergence slope per sample, not proof of chaos."""
    x=vector(x)
    if min(lag,embedding,horizon)<1 or theiler<0 or len(x)>max_rows:raise ValueError("Invalid embedding")
    n=len(x)-(embedding-1)*lag-horizon
    if n<=2*theiler+2:raise ValueError("Insufficient separated trajectories")
    z=np.array([x[i:i+(embedding-1)*lag+1:lag] for i in range(n+horizon)])
    d=cdist(z[:n],z[:n]);i=np.arange(n)
    d[np.abs(i[:,None]-i)<=theiler]=np.inf;d[d<=0]=np.inf
    j=d.argmin(1);valid=np.isfinite(d[i,j]);i,j=i[valid],j[valid]
    if not len(i):raise ValueError("No nonidentical neighbors")
    values=[]
    for t in range(horizon+1):
        dist=np.linalg.norm(z[i+t]-z[j+t],axis=1);values.append(np.log(np.maximum(dist,1e-15)).mean())
    return float(np.polyfit(np.arange(horizon+1),values,1)[0])

def pwcca(a,b,regularization=1e-6):
    """Directional projection-weighted CCA; weights use original first view."""
    a,b=paired(a,b)
    if regularization<=0:raise ValueError("Positive ridge required")
    a=a-a.mean(0);b=b-b.mean(0);n=len(a)
    def whiten(x):
        c=x.T@x/(n-1)+regularization*np.eye(x.shape[1])
        s,u=np.linalg.eigh(c);return (u/np.sqrt(s))@u.T
    wa,wb=whiten(a),whiten(b)
    u,s,_=np.linalg.svd(wa@(a.T@b/(n-1))@wb,full_matrices=False)
    h=a@wa@u
    norms=np.linalg.norm(h,axis=0);valid=norms>1e-12
    if not valid.any():raise ValueError("Degenerate canonical variates")
    h=h[:,valid]/norms[valid]
    weights=np.abs(h.T@a).sum(1)
    if weights.sum()<=0:raise ValueError("Undefined projection weights")
    return float(np.clip(weights@s[valid]/weights.sum(),0,1))

def cca_distance(a,b,regularization=1e-6):
    from .advanced_statistics import cca
    return float(1-np.clip(np.mean(cca(a,b,regularization=regularization)),0,1))

def svcca_distance(a,b,variance=.99,regularization=1e-6):
    from .dependence import svcca
    return float(1-np.clip(np.mean(svcca(a,b,variance=variance,regularization=regularization)),0,1))

def pwcca_distance(a,b,regularization=1e-6):
    return 1-pwcca(a,b,regularization)

def community_distance(a,b):
    """Variation of information of two partitions on the same ordered IDs."""
    from sklearn.metrics import mutual_info_score
    a,b=vector(a),vector(b)
    if a.shape!=b.shape:raise ValueError("Aligned partitions required")
    def ent(x):
        _,c=np.unique(x,return_counts=True);p=c/c.sum();return -p@np.log(p)
    return float(max(0.,ent(a)+ent(b)-2*mutual_info_score(a,b)))

def euler_distance(a,b,grid,dimension=0):
    """L2 Euler-curve comparison for diagrams in one declared homology degree."""
    from .graph_transport import betti
    if dimension<0:raise ValueError("Invalid degree")
    return float(np.linalg.norm((-1)**dimension*(betti(a,grid)-betti(b,grid))))

def vmf_density(x,direction,kappa=1.):
    """Normalized density at a batch of unit directions, using stable normalizer."""
    from scipy.special import ive,gammaln
    x=np.asarray(x,float);mu=vector(direction);d=len(mu)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError("Finite unit-direction rows required")
    if d<2 or x.shape[1]!=d or kappa<0 or not np.allclose(np.linalg.norm(x,axis=1),1.) or not np.isclose(np.linalg.norm(mu),1.):raise ValueError("Unit directions required")
    if kappa==0:logc=gammaln(d/2)-np.log(2)-d/2*np.log(np.pi)
    else:
        v=d/2-1;b=ive(v,kappa)
        if b<=0:raise ValueError("Bessel normalizer underflow; use smaller dimension or stable log implementation")
        logc=v*np.log(kappa)-d/2*np.log(2*np.pi)-np.log(b)-kappa
    return np.exp(logc+kappa*x@mu)
