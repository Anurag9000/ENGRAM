"""Additional typed distances. Optional dependencies imported inside functions."""
import numpy as np
from scipy import stats, spatial, linalg, special
from .divergences import pair,probs,empirical,symmetric,psd_root,kl,hellinger
from .utils import vector

def minkowski(a,b,p=2.):
    a,b=pair(a,b)
    if p<1: raise ValueError("Metric order >=1")
    return float(np.linalg.norm(a-b,ord=p))

def mahalanobis(a,b,variance,eps=1e-8):
    a,b=pair(a,b); v=vector(variance)
    if v.shape!=a.shape or np.any(v<0) or eps<=0: raise ValueError("Invalid diagonal variance")
    return float(np.sqrt(np.sum((a-b)**2/(v+eps))))

def point(a,b,metric):
    a,b=pair(a,b)
    if metric in ("jaccard","dice","hamming") and (not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all()):
        raise ValueError("Binary vectors required")
    if metric=="braycurtis" and (np.any(a<0) or np.any(b<0)): raise ValueError("Nonnegative inputs required")
    if metric=="correlation" and (np.std(a)==0 or np.std(b)==0): raise ValueError("Constant vector")
    val=getattr(spatial.distance,metric)(a,b)
    if not np.isfinite(val): raise ValueError("Undefined distance")
    return float(val)

def aitchison(a,b):
    a,b=probs(a,b)
    if np.any(a<=0) or np.any(b<=0): raise ValueError("Strictly positive compositions")
    la,lb=np.log(a),np.log(b)
    return float(np.linalg.norm((la-la.mean())-(lb-lb.mean())))

def jeffreys(a,b):
    return kl(a,b)+kl(b,a)

def renyi(a,b,alpha=2.):
    a,b=probs(a,b)
    if alpha<=0: raise ValueError("Positive alpha required")
    if alpha==1: return kl(a,b)
    mask=a>0
    if alpha>1 and np.any(b[mask]==0): return float("inf")
    mask=mask&(b>0)
    terms=alpha*np.log(a[mask])+(1-alpha)*np.log(b[mask])
    return float(special.logsumexp(terms)/(alpha-1))

def bhattacharyya(a,b):
    a,b=probs(a,b)
    bc=np.dot(np.sqrt(a),np.sqrt(b))
    return float(-np.log(min(bc,1))) if bc>0 else float("inf")

def chi_square(a,b):
    a,b=probs(a,b)
    if np.any((b==0)&(a>0)): return float("inf")
    mask=b>0
    return float(np.sum((a[mask]-b[mask])**2/b[mask]))

def triangular(a,b):
    a,b=probs(a,b)
    good=a+b>0
    return float(np.sum((a[good]-b[good])**2/(a[good]+b[good])))

def cauchy_schwarz(a,b):
    a,b=probs(a,b)
    c=(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
    return float(-np.log(min(c,1))) if c>0 else float("inf")

def tsallis(a,b,q=2.):
    a,b=probs(a,b)
    if q<=0: raise ValueError("Positive q required")
    if q==1: return kl(a,b)
    if q>1 and np.any((b==0)&(a>0)): return float("inf")
    mask=(a>0)&(b>0)
    return float((np.sum(a[mask]**q*b[mask]**(1-q))-1)/(q-1))

def cramer_von_mises(a,b):
    return float(stats.cramervonmises_2samp(vector(a),vector(b)).statistic)

def kuiper(a,b):
    a,b=np.sort(vector(a)),np.sort(vector(b))
    x=np.unique(np.r_[a,b])
    diff=np.searchsorted(a,x,side="right")/len(a)-np.searchsorted(b,x,side="right")/len(b)
    return float(diff.max()-diff.min())

def quantile_distance(a,b,p=2.,n=128):
    a,b=vector(a),vector(b)
    if p<1 or n<2: raise ValueError("Invalid quantile approximation")
    q=(np.arange(n)+.5)/n
    return float(np.mean(np.abs(np.quantile(a,q)-np.quantile(b,q))**p)**(1/p))

def hausdorff(a,b):
    a,b=empirical(a,b)
    d=spatial.distance.cdist(a,b)
    return float(max(d.min(0).max(),d.min(1).max()))

def chamfer(a,b):
    a,b=empirical(a,b)
    d=spatial.distance.cdist(a,b,"sqeuclidean")
    return float(d.min(0).mean()+d.min(1).mean())

def frobenius(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape: raise ValueError("Aligned matrices required")
    return float(np.linalg.norm(a-b))

def affine_invariant(a,b):
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape: raise ValueError("Shape mismatch")
    if np.linalg.eigvalsh(a).min()<=0 or np.linalg.eigvalsh(b).min()<=0: raise ValueError("SPD required")
    return float(np.linalg.norm(np.log(linalg.eigvalsh(b,a))))

def stein(a,b):
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape or min(np.linalg.eigvalsh(a).min(),np.linalg.eigvalsh(b).min())<=0:
        raise ValueError("Aligned SPD required")
    return float(max(0,np.linalg.slogdet((a+b)/2)[1]-(np.linalg.slogdet(a)[1]+np.linalg.slogdet(b)[1])/2))

def gaussian_kl(m0,c0,m1,c1):
    m0,m1=pair(m0,m1); c0,c1=symmetric(c0),symmetric(c1)
    if c0.shape!=c1.shape or len(m0)!=len(c0): raise ValueError("Shape mismatch")
    l0,l1=linalg.cholesky(c0,lower=True),linalg.cholesky(c1,lower=True)
    trace=np.trace(linalg.cho_solve((l1,True),c0))
    delta=m1-m0
    q=delta@linalg.cho_solve((l1,True),delta)
    return float(max(0,(trace+q-len(m0)+2*(np.log(np.diag(l1)).sum()-np.log(np.diag(l0)).sum()))/2))

def gaussian_w2sq(m0,c0,m1,c1):
    from .divergences import bures2,l2sq
    return l2sq(m0,m1)+bures2(c0,c1)

def wasserstein_p(a,b,p=2.):
    """Exact one-dimensional empirical W_p with uniform sample weights."""
    a,b=np.sort(vector(a)),np.sort(vector(b))
    if p<1: raise ValueError("p >=1 required")
    edges=np.unique(np.r_[np.arange(len(a)+1)/len(a),np.arange(len(b)+1)/len(b)])
    mid=(edges[1:]+edges[:-1])/2
    ai=np.minimum((mid*len(a)).astype(int),len(a)-1)
    bi=np.minimum((mid*len(b)).astype(int),len(b)-1)
    return float(np.dot(np.diff(edges),np.abs(a[ai]-b[bi])**p)**(1/p))

def sinkhorn(a,b,reg=.1):
    """Debiased entropic cost using POT sinkhorn2 (transport-cost convention).
    Not the entropy-inclusive Sinkhorn divergence; name specifies cost."""
    import ot
    a,b=empirical(a,b)
    if reg<=0: raise ValueError("Positive regularization")
    def cost(x,y):
        return float(ot.sinkhorn2(np.full(len(x),1/len(x)),np.full(len(y),1/len(y)),
                          spatial.distance.cdist(x,y,"sqeuclidean"),reg))
    return cost(a,b)-(cost(a,a)+cost(b,b))/2

def graph_spectrum(a,b):
    """W1 on eigenvalues of symmetric adjacency matrices (possibly different sizes)."""
    a,b=symmetric(a),symmetric(b)
    return float(stats.wasserstein_distance(np.linalg.eigvalsh(a),np.linalg.eigvalsh(b)))

def persistence_bottleneck(a,b):
    from persim import bottleneck
    return float(bottleneck(np.asarray(a),np.asarray(b)))
