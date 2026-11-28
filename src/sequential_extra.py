"""Sequential evidence with declared parametric assumptions and finite windows."""
from collections import deque
import numpy as np

class GaussianGLR:
    """Maximum one-change Gaussian mean GLR over a trailing bounded window.

    Known null mean and variance; post-change mean is unrestricted unless
    positive_only is set. Thresholds need sequential/null-path calibration.
    """
    def __init__(self,mean0=0.,sigma=1.,window=64,min_support=3,positive_only=False):
        if sigma<=0 or not 1<=min_support<=window:raise ValueError("Invalid Gaussian GLR")
        self.mean0=mean0;self.sigma=sigma;self.window=window;self.min_support=min_support;self.positive_only=positive_only
        self.reset()
    def reset(self):self.values=deque(maxlen=self.window)
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Nonfinite observation")
        self.values.append((x-self.mean0)/self.sigma)
        if len(self.values)<self.min_support:return None
        s=np.cumsum(list(self.values)[::-1])
        if self.positive_only:s=np.maximum(0,s)
        return float(np.max(.5*s[self.min_support-1:]**2/np.arange(self.min_support,len(s)+1)))

class GaussianMeanE:
    """Normal mixture likelihood-ratio e-process for an iid Gaussian null.

    Null X ~ N(mean0,sigma²), alternative fixed mean offset with Gaussian prior
    N(0,prior_sigma²). No restart or optional re-fitting. Log e-values may
    be negative. Ville threshold log(1/alpha) requires the specified null.
    """
    def __init__(self,mean0=0.,sigma=1.,prior_sigma=1.):
        if min(sigma,prior_sigma)<=0:raise ValueError("Positive scales")
        self.mean0=mean0;self.sigma=sigma;self.prior_sigma=prior_sigma;self.reset()
    def reset(self):self.n=0;self.s=0.
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Nonfinite observation")
        self.n+=1;self.s+=x-self.mean0
        v=(self.prior_sigma/self.sigma)**2
        return float(-.5*np.log1p(self.n*v)+.5*v*(self.s/self.sigma)**2/(1+self.n*v))
    def threshold(self,alpha):
        if not 0<alpha<1:raise ValueError("alpha in (0,1)")
        return float(-np.log(alpha))

class MultivariateEWMA:
    """Squared MEWMA score with specified known covariance under iid null."""
    def __init__(self,mean=(0.,),covariance=((1.,),),rate=.1):
        self.mean=np.asarray(mean,float);self.cov=np.asarray(covariance,float)
        if self.mean.ndim!=1 or self.cov.shape!=(len(self.mean),len(self.mean)) or not 0<rate<=1 or not np.isfinite(self.cov).all() or not np.allclose(self.cov,self.cov.T):
            raise ValueError("Invalid MEWMA reference")
        self.chol=np.linalg.cholesky(self.cov);self.rate=rate;self.reset()
    def reset(self):self.z=np.zeros_like(self.mean);self.n=0
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.shape!=self.mean.shape or not np.isfinite(x).all():raise ValueError("Shape or finite mismatch")
        self.n+=1;r=self.rate;self.z=(1-r)*self.z+r*(x-self.mean)
        scale=r/(2-r)*(1-(1-r)**(2*self.n))
        u=np.linalg.solve(self.chol,self.z)
        return float(u@u/scale)

class DirectionalMCUSUM:
    """Multivariate Gaussian likelihood-ratio CUSUM for specified mean shift."""
    def __init__(self,mean=(0.,),shift=(1.,),covariance=((1.,),)):
        self.mean=np.asarray(mean,float);self.shift=np.asarray(shift,float);C=np.asarray(covariance,float)
        if self.mean.ndim!=1 or self.shift.shape!=self.mean.shape or C.shape!=(len(self.mean),len(self.mean)) or not np.isfinite(C).all() or not np.allclose(C,C.T):
            raise ValueError("Invalid covariance or shape")
        np.linalg.cholesky(C);self.w=np.linalg.solve(C,self.shift);self.bias=.5*self.shift@self.w
        if self.bias<=0:raise ValueError("Nonzero shift required")
        self.reset()
    def reset(self):self.value=0.
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.shape!=self.mean.shape or not np.isfinite(x).all():raise ValueError("Invalid observation")
        self.value=max(0.,self.value+float((x-self.mean)@self.w-self.bias))
        return self.value

class BoundedWindowScan:
    """ADWIN-inspired full-cut window scan with explicit finite memory.

    Observations must be in [0,1]. Score is a maximum standardized mean gap,
    not a p-value. On alarm external caller may shrink/reset; this helper
    never silently changes its reference using an uncalibrated threshold.
    """
    def __init__(self,max_window=128,min_window=8):
        if min_window<2 or max_window<2*min_window:raise ValueError("Invalid window")
        self.max_window=max_window;self.min_window=min_window;self.reset()
    def reset(self):self.values=deque(maxlen=self.max_window)
    def update(self,x):
        x=float(x)
        if not 0<=x<=1:raise ValueError("Bounded scan requires [0,1]")
        self.values.append(x);n=len(self.values);m=self.min_window
        if n<2*m:return None
        cuts=np.arange(m,n-m+1);s=np.cumsum(self.values)
        diff=np.abs(s[cuts-1]/cuts-(s[-1]-s[cuts-1])/(n-cuts))
        return float(np.max(diff/np.sqrt(1/cuts+1/(n-cuts))))
