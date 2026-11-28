"""Graph/topology and transport operators with explicit finite approximations.

Optional POT, networkx, ripser and persim are only imported inside callers.
"""
import numpy as np
from scipy import spatial,linalg,stats
from .divergences import empirical,symmetric,probs
from .utils import vector

def sinkhorn(a,b,reg=.1,max_iter=1000,tol=1e-8):
    """Entropy-inclusive debiased entropic OT, squared Euclidean ground cost.

    Objective: <P,C> + reg * KL(P || outer(u,v)). For probability marginals,
    constants depending only on marginals cancel in the debiased divergence.
    """
    import ot
    from scipy.special import rel_entr
    a,b=empirical(a,b)
    if reg<=0 or max_iter<1 or tol<=0:raise ValueError("Invalid Sinkhorn parameters")
    def cost(x,y):
        u=np.full(len(x),1/len(x));v=np.full(len(y),1/len(y))
        C=spatial.distance.cdist(x,y,"sqeuclidean")
        P=ot.sinkhorn(u,v,C,reg,method="sinkhorn_log",numItermax=max_iter,stopThr=tol)
        if not np.isfinite(P).all() or np.max(abs(P.sum(1)-u))>10*tol or np.max(abs(P.sum(0)-v))>10*tol:
            raise FloatingPointError("Sinkhorn marginal convergence failed")
        return float(np.sum(P*C)+reg*np.sum(rel_entr(P,np.outer(u,v))))
    value=cost(a,b)-.5*(cost(a,a)+cost(b,b))
    if value<-100*tol:raise FloatingPointError("Negative debiased divergence beyond tolerance")
    return float(max(0,value))

def gromov_wasserstein(a,b,max_iter=100,seed=42):
    """POT squared-loss GW on intra-cloud Euclidean distances; local solution."""
    import ot
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or min(len(a),len(b))<1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Two nonempty point clouds")
    C1=spatial.distance.cdist(a,a);C2=spatial.distance.cdist(b,b)
    u=np.full(len(a),1/len(a));v=np.full(len(b),1/len(b))
    value=ot.gromov.gromov_wasserstein2(C1,C2,u,v,loss_fun="square_loss",max_iter=max_iter)
    if not np.isfinite(value):raise FloatingPointError("GW failed")
    return float(max(0,value))

def fused_gromov_wasserstein(a,b,alpha=.5,max_iter=100):
    import ot
    a,b=empirical(a,b)
    if not 0<=alpha<=1:raise ValueError("alpha in [0,1]")
    M=spatial.distance.cdist(a,b,"sqeuclidean")
    C1=spatial.distance.cdist(a,a);C2=spatial.distance.cdist(b,b)
    u=np.full(len(a),1/len(a));v=np.full(len(b),1/len(b))
    value=ot.gromov.fused_gromov_wasserstein2(M,C1,C2,u,v,loss_fun="square_loss",alpha=alpha,max_iter=max_iter)
    if not np.isfinite(value):raise FloatingPointError("FGW failed")
    return float(max(0,value))

def partial_ot(a,b,mass=.8):
    """Cost to transport specified common fraction; no penalty for leftover mass."""
    import ot
    a,b=empirical(a,b)
    if not 0<mass<=1:raise ValueError("mass in (0,1]")
    u=np.full(len(a),1/len(a));v=np.full(len(b),1/len(b))
    C=spatial.distance.cdist(a,b,"sqeuclidean")
    return float(ot.partial.partial_wasserstein2(u,v,C,m=mass))

def unbalanced_ot(a,b,reg=.1,reg_mass=1.):
    """Unbalanced entropic transport plan ground cost, not debiased metric."""
    import ot
    a,b=empirical(a,b)
    if min(reg,reg_mass)<=0:raise ValueError("Positive penalties")
    u=np.full(len(a),1/len(a));v=np.full(len(b),1/len(b))
    C=spatial.distance.cdist(a,b,"sqeuclidean")
    P=ot.unbalanced.sinkhorn_unbalanced(u,v,C,reg,reg_mass)
    if not np.isfinite(P).all():raise FloatingPointError("Unbalanced transport failed")
    return float(np.sum(P*C))

def knn_graph(x,k=5,gamma=1.):
    """Symmetric weighted kNN union, no self edges."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=k<len(x) or gamma<=0:raise ValueError("Invalid graph parameters")
    D=spatial.distance.cdist(x,x,"sqeuclidean");np.fill_diagonal(D,np.inf)
    idx=np.argsort(D,axis=1,kind="stable")[:,:k]
    A=np.zeros_like(D)
    rows=np.arange(len(x))[:,None]
    A[rows,idx]=np.exp(-gamma*D[rows,idx])
    return np.maximum(A,A.T)

def graph_degree(a):
    a=symmetric(a)
    if np.any(a<0):raise ValueError("Nonnegative adjacency")
    return a.sum(1)

def _laplacian(a,normalized=True):
    a=symmetric(a)
    if np.any(a<0):raise ValueError("Nonnegative adjacency")
    d=a.sum(1)
    if not normalized:return np.diag(d)-a
    inv=np.divide(1,np.sqrt(d),out=np.zeros_like(d),where=d>0)
    return np.diag((d>0).astype(float))-inv[:,None]*a*inv[None,:]

def netlsd(a,b,times=None):
    """Normalized Laplacian heat trace comparison; normalized by graph order."""
    t=np.logspace(-2,2,64) if times is None else vector(times)
    if np.any(t<=0):raise ValueError("Positive diffusion times")
    def signature(x):
        lam=np.linalg.eigvalsh(_laplacian(x))
        return np.exp(-np.outer(t,np.maximum(0,lam))).mean(1)
    return float(np.linalg.norm(signature(a)-signature(b)))

def deltacon(a,b,epsilon=None):
    """DeltaCon root-Euclidean affinity distance for aligned graphs."""
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape or min(a.min(),b.min())<0:raise ValueError("Aligned nonnegative graphs")
    maxd=max(a.sum(1).max(),b.sum(1).max())
    e=1/(1+maxd) if epsilon is None else epsilon
    if e<=0:raise ValueError("Positive epsilon")
    def affinity(x):
        n=len(x);s=linalg.solve(np.eye(n)+e*e*np.diag(x.sum(1))-e*x,np.eye(n))
        if s.min()<-1e-8:raise ValueError("Invalid affinity: choose smaller epsilon")
        return np.sqrt(np.maximum(0,s))
    return float(np.linalg.norm(affinity(a)-affinity(b)))

def graph_edit(a,b,timeout=10.):
    """NetworkX unweighted graph edit distance, possibly upper bound at timeout."""
    import networkx as nx
    a,b=symmetric(a),symmetric(b)
    g=nx.from_numpy_array((a!=0).astype(int));h=nx.from_numpy_array((b!=0).astype(int))
    value=nx.graph_edit_distance(g,h,timeout=timeout)
    if value is None:raise RuntimeError("Graph edit search did not return a solution")
    return float(value)

def wl_features(a,iterations=3):
    """Degree-initialized unweighted Weisfeiler–Lehman subtree counts.
    Strings recursively encode multisets; avoid per-graph relabel mismatch.
    """
    from collections import Counter
    import hashlib
    a=symmetric(a);adj=(a!=0);np.fill_diagonal(adj,False)
    labels=[str(v) for v in adj.sum(1)]
    out=Counter(("0",v) for v in labels)
    for i in range(1,iterations+1):
        labels=[hashlib.sha256(repr((v,sorted(labels[j] for j in np.flatnonzero(adj[k])))).encode()).hexdigest()
                for k,v in enumerate(labels)]
        out.update((str(i),v) for v in labels)
    return out

def wl_kernel(a,b,iterations=3):
    a,b=wl_features(a,iterations),wl_features(b,iterations)
    return float(sum(n*b.get(k,0) for k,n in a.items()))

def wl_distance(a,b,iterations=3):
    v=wl_kernel(a,a,iterations)+wl_kernel(b,b,iterations)-2*wl_kernel(a,b,iterations)
    return float(np.sqrt(max(0,v)))

def betti(diagram,grid):
    """Betti curve from a single homological dimension's persistence diagram."""
    d=np.asarray(diagram,float);grid=vector(grid)
    if d.ndim!=2 or d.shape[1]!=2 or np.any(d[:,1]<d[:,0]):raise ValueError("Invalid diagram")
    return ((d[:,0,None]<=grid)&(grid<d[:,1,None])).sum(0).astype(float)

def persistence_entropy(diagram):
    d=np.asarray(diagram,float)
    if d.ndim!=2 or d.shape[1]!=2 or not np.isfinite(d).all():raise ValueError("Finite diagram")
    life=d[:,1]-d[:,0]
    if np.any(life<0) or life.sum()<=0:raise ValueError("Positive lifetime mass")
    p=life[life>0]/life.sum()
    return float(-np.sum(p*np.log(p)))

def persistence_landscape(diagram,grid,levels=3):
    d=np.asarray(diagram,float);grid=vector(grid)
    if d.ndim!=2 or d.shape[1]!=2 or not np.isfinite(d).all() or levels<1 or np.any(d[:,1]<d[:,0]):
        raise ValueError("Finite diagram and positive levels")
    tents=np.maximum(0,np.minimum(grid[None,:]-d[:,0,None],d[:,1,None]-grid[None,:]))
    ordered=np.sort(tents,axis=0)[::-1]
    out=np.zeros((levels,len(grid)));out[:min(levels,len(d))]=ordered[:levels]
    return out.ravel()

def persistence_image(diagram,birth_grid,persistence_grid,sigma=.1):
    """Gaussian density sampled on a fixed birth/lifetime grid, lifetime weighted."""
    d=np.asarray(diagram,float);u=vector(birth_grid);v=vector(persistence_grid)
    if d.ndim!=2 or d.shape[1]!=2 or not np.isfinite(d).all() or sigma<=0 or np.any(d[:,1]<d[:,0]):
        raise ValueError("Invalid persistence image")
    out=np.zeros((len(u),len(v)))
    for birth,death in d:
        life=death-birth
        out+=life*np.exp(-((u[:,None]-birth)**2+(v[None,:]-life)**2)/(2*sigma*sigma))/(2*np.pi*sigma*sigma)
    return out.ravel()
