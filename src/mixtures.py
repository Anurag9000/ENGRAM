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
