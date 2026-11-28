"""Additional comparison operators. Fixed grids and estimator assumptions are explicit."""
import numpy as np
from scipy import stats, special, spatial, signal
from .utils import vector
from .divergences import probs,empirical,mmd2
from .dependence import paired,svcca

def general_f(a,b,f="kl"):
    a,b=probs(a,b)
    from .divergences import kl
    from .extended_distances import chi_square
    from .divergences import hellinger
    if f=="kl":return kl(a,b)
    if f=="pearson":return chi_square(a,b)
    if f=="hellinger":return 2*hellinger(a,b)**2
    raise ValueError("Unsupported f generator")

def density_power(a,b,beta=1.):
    """Basu density-power divergence on aligned PMFs."""
    a,b=probs(a,b)
    if beta<0:raise ValueError("Nonnegative beta")
    if beta==0:
        from .divergences import kl
        return kl(a,b)
    return float(max(0,np.sum(b**(1+beta)-(1+1/beta)*a*b**beta+a**(1+beta)/beta)))

def gamma_divergence(a,b,gamma=1.):
    a,b=probs(a,b)
    if gamma<=0:raise ValueError("Positive gamma")
    cross=np.dot(a,b**gamma)
    if cross==0:return float("inf")
    return float(max(0,(-np.log(cross)+np.log(np.sum(a**(1+gamma)))/(1+gamma)+gamma*np.log(np.sum(b**(1+gamma)))/(1+gamma))/gamma))

def bregman(a,b,generator="quadratic"):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape:raise ValueError("Aligned vectors")
    if generator=="quadratic":return float(.5*np.sum((a-b)**2))
    if generator=="entropy":
        from .advanced_distances import beta_divergence
        return beta_divergence(a,b,1.)
    if generator=="negative_log":
        from .advanced_distances import itakura_saito
        return itakura_saito(a,b)
    raise ValueError("Unknown generator")

def multikernel_mmd(a,b,gammas=(.1,1.,10.),weights=None):
    g=vector(gammas);w=np.ones_like(g) if weights is None else vector(weights)
    if w.shape!=g.shape or np.any(g<=0) or np.any(w<0) or w.sum()==0:raise ValueError("Invalid kernels")
    return float(np.dot(w,[mmd2(a,b,gamma=v) for v in g])/w.sum())

def laplace_distance(a,b,frequencies=(.1,.5,1.)):
    a,b=vector(a),vector(b);f=vector(frequencies)
    x=np.exp(-np.outer(f,a)).mean(1);y=np.exp(-np.outer(f,b)).mean(1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("Transform overflow")
    return float(np.linalg.norm(x-y))

def mgf_distance(a,b,frequencies=(.1,.5,1.)):
    return laplace_distance(a,b,-vector(frequencies))

def cumulant_distance(a,b,order=4):
    from .advanced_statistics import cumulants
    return float(np.linalg.norm(cumulants(a,order)-cumulants(b,order)))

def copula_distance(a,b):
    from .extended_statistics import empirical_copula
    a,b=empirical(a,b)
    return mmd2(empirical_copula(a),empirical_copula(b))

def rv(a,b):
    a,b=paired(a,b);a=a-a.mean(0);b=b-b.mean(0)
    den=np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b)
    if den==0:raise ValueError("Degenerate RV coefficient")
    return float(max(0,1-np.linalg.norm(a.T@b)**2/den))

def acf_distance(a,b,lag=5):
    from .extended_statistics import autocorrelation
    return float(np.linalg.norm([autocorrelation(a,i)-autocorrelation(b,i) for i in range(1,lag+1)]))

def transition_distance(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or np.any(a<0) or np.any(b<0):raise ValueError("Aligned transition matrices")
    if not np.allclose(a.sum(1),1) or not np.allclose(b.sum(1),1):raise ValueError("Row stochastic matrices required")
    return float(np.mean(np.abs(a-b).sum(1)/2))

def betti_distance(a,b,grid):
    from .graph_transport import betti
    return float(np.linalg.norm(betti(a,grid)-betti(b,grid)))

def landscape_distance(a,b,grid,levels=3):
    from .graph_transport import persistence_landscape
    return float(np.linalg.norm(persistence_landscape(a,grid,levels)-persistence_landscape(b,grid,levels)))

def survival_distance(a,b,grid):
    a,b=np.sort(vector(a)),np.sort(vector(b));g=vector(grid)
    return float(np.linalg.norm(np.searchsorted(a,g,side="right")/len(a)-np.searchsorted(b,g,side="right")/len(b)))

def levy(a,b,tol=1e-7):
    """Lévy distance of 1D empirical CDFs by bisection over jump constraints."""
    a,b=np.sort(vector(a)),np.sort(vector(b))
    if tol<=0:raise ValueError("Positive tolerance")
    def feasible(e):
        x=np.unique(np.r_[a-e,a+e,b])
        for z in (x,np.nextafter(x,-np.inf)):
            f=np.searchsorted(b,z,side="right")/len(b)
            lo=np.searchsorted(a,z-e,side="right")/len(a)-e
            hi=np.searchsorted(a,z+e,side="right")/len(a)+e
            if np.any(f<lo-1e-14) or np.any(f>hi+1e-14):return False
        return True
    lo,hi=0.,1.
    while hi-lo>tol:
        m=(lo+hi)/2
        if feasible(m):hi=m
        else:lo=m
    return hi

def kernel_cka(a,b,gamma=1.):
    from .extended_statistics import hsic
    den=np.sqrt(hsic(a,a,gamma,gamma)*hsic(b,b,gamma,gamma))
    if den<=0:raise ValueError("Degenerate kernel")
    return float(max(0,1-hsic(a,b,gamma,gamma)/den))
