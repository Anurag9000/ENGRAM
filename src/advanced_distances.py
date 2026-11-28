"""Additional mathematically typed discrepancies with explicit conventions."""
import numpy as np
from scipy import special,spatial,stats,linalg
from .divergences import probs,kl,empirical,symmetric
from .utils import vector

def reverse_kl(a,b):return kl(b,a)

def chernoff(a,b):
    from scipy.optimize import minimize_scalar
    a,b=probs(a,b);mask=(a>0)&(b>0)
    if not mask.any():return float("inf")
    u,v=np.log(a[mask]),np.log(b[mask])
    f=lambda t: float(special.logsumexp(t*u+(1-t)*v))
    r=minimize_scalar(f,bounds=(0,1),method="bounded")
    return float(max(0,-min(r.fun,f(0),f(1))))

def neyman_chi_square(a,b):
    from .extended_distances import chi_square
    return chi_square(b,a)

def cressie_read(a,b,lam=.5):
    from .extended_distances import renyi
    a,b=probs(a,b)
    if lam==0:return kl(a,b)
    if lam==-1:return kl(b,a)
    if (lam>0 and np.any((a>0)&(b==0))) or (lam<-1 and np.any((b>0)&(a==0))):return float("inf")
    mask=(a>0)&(b>0)
    value=np.sum(a[mask]**(lam+1)*b[mask]**(-lam))
    return float(max(0,(value-1)/(lam*(lam+1))))

def amari_alpha(a,b,alpha=0.):
    a,b=probs(a,b)
    if alpha==1:return kl(b,a)
    if alpha==-1:return kl(a,b)
    if not -1<alpha<1:raise ValueError("alpha in [-1,1]")
    return float(max(0,4/(1-alpha**2)*(1-np.sum(a**((1-alpha)/2)*b**((1+alpha)/2)))))

def beta_divergence(a,b,beta=2.):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape or np.any(a<=0) or np.any(b<=0):raise ValueError("Aligned positive vectors")
    if beta==1:return float(np.sum(a*np.log(a/b)-a+b))
    if beta==0:return float(np.sum(a/b-np.log(a/b)-1))
    return float(max(0,np.sum((a**beta+(beta-1)*b**beta-beta*a*b**(beta-1))/(beta*(beta-1)))))

def itakura_saito(a,b):return beta_divergence(a,b,0.)

def psi(a,b):
    a,b=probs(a,b)
    return kl(a,b)+kl(b,a)

def histogram_intersection(a,b):
    a,b=probs(a,b)
    return float(max(0,1-np.minimum(a,b).sum()))

def spectral_wasserstein(a,b):
    return float(stats.wasserstein_distance(np.linalg.eigvalsh(symmetric(a)),np.linalg.eigvalsh(symmetric(b))))

def _basis(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or np.linalg.matrix_rank(x)!=x.shape[1]:raise ValueError("Full-column-rank basis required")
    return np.linalg.qr(x)[0]

def grassmann(a,b):
    a,b=_basis(a),_basis(b)
    if a.shape!=b.shape:raise ValueError("Equal subspace dimension")
    return float(np.linalg.norm(linalg.subspace_angles(a,b)))

def projector(a,b):
    a,b=_basis(a),_basis(b)
    if a.shape[0]!=b.shape[0]:raise ValueError("Same ambient space")
    return float(np.linalg.norm(a@a.T-b@b.T))

def chordal(a,b):
    a,b=_basis(a),_basis(b)
    if a.shape!=b.shape:raise ValueError("Equal subspace dimension")
    return float(np.linalg.norm(np.sin(linalg.subspace_angles(a,b))))

def procrustes(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError("Aligned matrices required")
    return float(spatial.procrustes(a,b)[2])

def logdet(a,b):
    """Burg divergence tr(B^-1 A)-log det(B^-1 A)-d."""
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape or min(np.linalg.eigvalsh(a).min(),np.linalg.eigvalsh(b).min())<=0:raise ValueError("Aligned SPD")
    v=linalg.eigvalsh(a,b)
    return float(max(0,np.sum(v-np.log(v)-1)))

def von_neumann(a,b):
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape:raise ValueError("Aligned SPD")
    def log(x):
        s,v=np.linalg.eigh(x)
        if s.min()<=0:raise ValueError("SPD required")
        return (v*np.log(s))@v.T
    return float(max(0,np.trace(a@(log(a)-log(b))-a+b)))

def max_sliced_wasserstein(a,b,projections=64,seed=42):
    a,b=empirical(a,b)
    if projections<1:raise ValueError("Positive projection count")
    directions=np.random.default_rng(seed).normal(size=(projections,a.shape[1]))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    return float(max(stats.wasserstein_distance(a@u,b@u) for u in directions))

def characteristic_distance(a,b,frequencies):
    from .extended_statistics import characteristic
    x=characteristic(a,frequencies);y=characteristic(b,frequencies)
    return float(np.sqrt(np.mean(abs(x-y)**2)))

def footrule(a,b):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape:raise ValueError("Aligned rankings")
    return float(np.abs(stats.rankdata(a)-stats.rankdata(b)).sum())

def kendall_distance(a,b):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape or len(a)<2 or len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b):
        raise ValueError("Aligned strict rankings required")
    return float((1-stats.kendalltau(a,b).statistic)*len(a)*(len(a)-1)/4)

def levenshtein(a,b):
    a,b=list(a),list(b)
    prev=np.arange(len(b)+1)
    for i,x in enumerate(a,1):
        cur=np.empty_like(prev);cur[0]=i
        for j,y in enumerate(b,1):cur[j]=min(cur[j-1]+1,prev[j]+1,prev[j-1]+(x!=y))
        prev=cur
    return float(prev[-1])

def frechet(a,b):
    a,b=empirical(a,b)
    d=spatial.distance.cdist(a,b)
    prev=np.full(len(b),np.inf)
    for i,row in enumerate(d):
        cur=np.empty(len(b))
        for j,x in enumerate(row):
            if i==0 and j==0:cur[j]=x
            else:cur[j]=max(x,min(prev[j],cur[j-1] if j else np.inf,prev[j-1] if j else np.inf))
        prev=cur
    return float(prev[-1])

def functional_lp(a,b,p=2.):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape or p<1:raise ValueError("Aligned grid and p>=1")
    return float(np.mean(abs(a-b)**p)**(1/p))

def sobolev(a,b,spacing=1.):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape or len(a)<2 or spacing<=0:raise ValueError("Aligned grid")
    x=a-b
    return float(np.sqrt(np.mean(x*x)+np.mean((np.diff(x)/spacing)**2)))

def graph_heat(a,b,times=(.1,1.,10.)):
    """Normalized heat traces of undirected nonnegative adjacency graphs."""
    def sig(x):
        x=symmetric(x)
        if np.any(x<0):raise ValueError("Nonnegative adjacency")
        lam=np.linalg.eigvalsh(np.diag(x.sum(1))-x)
        t=vector(times)
        if np.any(t<=0):raise ValueError("Positive heat times")
        return np.exp(-np.outer(t,lam)).mean(1)
    return float(np.linalg.norm(sig(a)-sig(b)))

def persistence_wasserstein(a,b):
    from persim import wasserstein
    return float(wasserstein(np.asarray(a),np.asarray(b)))
