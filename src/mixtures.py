"""Collapsed predictive models for sequential MAP (SUGS-style) allocation."""
import numpy as np
from scipy.special import gammaln, ive
from scipy.stats import t
from .utils import unit

def nig_predictive(x, moments, m0=0., kappa0=1., a0=2., b0=1.):
    if min(kappa0,a0,b0)<=0:
        raise ValueError("NIG prior parameters must be positive")
    n=moments.n
    k=kappa0+n
    m=(kappa0*m0+n*moments.mean)/k
    a=a0+n/2
    b=b0+moments.m2/2+kappa0*n*(moments.mean-m0)**2/(2*k)
    scale=np.sqrt(b*(k+1)/(a*k))
    return float(t.logpdf(x,df=2*a,loc=m,scale=scale).sum())

def log_vmf_c(d,k):
    """log normalizer; series handles underflow of scaled Bessel."""
    if d<2 or k<0 or not np.isfinite(k):
        raise ValueError("Invalid vMF dimension/concentration")
    nu=d/2-1
    if k==0:
        return float(gammaln(d/2)-np.log(2)-d/2*np.log(np.pi))
    v=ive(nu,k)
    if v>0 and np.isfinite(v):
        return float(nu*np.log(k)-d/2*np.log(2*np.pi)-np.log(v)-k)
    # I_nu(k) = (k/2)^nu/Gamma(nu+1) * sum_j (...)
    # Accumulate series in log-space with an explicit convergence check.
    logterm=0.; logsum=0.
    for j in range(1,100000):
        logterm+=2*np.log(k/2)-np.log(j)-np.log(nu+j)
        logsum=np.logaddexp(logsum,logterm)
        if logterm-logsum < -36 and j*(nu+j)>k*k/4:
            return float(log_vmf_c(d,0)-logsum)
    raise FloatingPointError("vMF normalizer series did not converge")

def vmf_predictive(x, moments, kappa=20.):
    """Fixed likelihood concentration; uniform prior on unknown direction."""
    x=unit(x)
    if kappa<0: raise ValueError("Invalid kappa")
    d=len(x)
    v=kappa*moments.n*moments.mean
    return log_vmf_c(d,kappa)+log_vmf_c(d,np.linalg.norm(v))-log_vmf_c(d,np.linalg.norm(v+kappa*x))


def nig_predictive_many(x,moments,m0=0.,kappa0=1.,a0=2.,b0=1.,batch_size=64,max_work_bytes=67108864):
    """Exact diagonal NIG predictive, vectorized over bounded component blocks.

    Temporary allocation estimate uses a conservative per-coordinate multiplier;
    it is not a process peak-memory guarantee. Outputs match scalar Student-t
    log-density up to floating-point reduction differences.
    """
    x=np.asarray(x,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or min(kappa0,a0,b0)<=0 or batch_size<1:
        raise ValueError("Invalid vectorized predictive inputs")
    # Bound working shape before stacking means/scatters; one block may still
    # have implementation-dependent NumPy/SciPy allocator overhead.
    per=8*len(x)*20
    if max_work_bytes<per:raise MemoryError("Predictive work budget below one component")
    block=min(batch_size,max_work_bytes//per)
    result=np.empty(len(moments),float)
    for i in range(0,len(moments),block):
        group=moments[i:i+block]
        n=np.array([s.n for s in group],float)[:,None]
        mu=np.stack([s.mean for s in group]);M2=np.stack([s.m2 for s in group])
        k=kappa0+n;m=(kappa0*m0+n*mu)/k
        a=a0+n/2;b=b0+M2/2+kappa0*n*(mu-m0)**2/(2*k)
        scale2=b*(k+1)/(a*k);df=2*a
        z=(x-m)**2/(scale2*df)
        ll=gammaln((df+1)/2)-gammaln(df/2)-.5*(np.log(df*np.pi)+np.log(scale2))-.5*(df+1)*np.log1p(z)
        result[i:i+len(group)]=ll.sum(1)
    if not np.isfinite(result).all():raise FloatingPointError("Nonfinite predictive scores")
    return result
