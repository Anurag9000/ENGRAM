"""Specified-null sequential monitors, without hidden refits or semantic labels."""
from collections import deque
import numpy as np
from scipy.special import logsumexp
from scipy.stats import ks_2samp
from .utils import vector

class KSWINScore:
    """KSWIN-style random older reference vs most recent r observations.
    Returns KS statistic; finite-horizon threshold uses full-path calibration.
    The first-alarm experiment terminates before any post-alarm reset.
    """
    def __init__(self,window=64,recent=16,seed=42):
        if not 2<=recent<=window//2:raise ValueError("Need two disjoint reference/recent samples")
        self.window=window;self.recent=recent;self.seed=seed;self.reset()
    def reset(self):
        self.values=deque(maxlen=self.window);self.rng=np.random.default_rng(self.seed)
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Finite scalar")
        self.values.append(x)
        if len(self.values)<self.window:return None
        a=np.asarray(self.values);r=self.recent
        return float(ks_2samp(self.rng.choice(a[:-r],r,replace=False),a[-r:]).statistic)

class CrosierCUSUM:
    """Whitened vector CUSUM with radial shrinkage; reference covariance fixed."""
    def __init__(self,mean=(0.,),covariance=((1.,),),allowance=.5):
        self.mean=vector(mean);c=np.asarray(covariance,float)
        if c.shape!=(len(self.mean),len(self.mean)) or not np.isfinite(c).all() or not np.allclose(c,c.T) or allowance<0:raise ValueError("Invalid reference covariance/allowance")
        self.L=np.linalg.cholesky(c);self.allowance=allowance;self.reset()
    def reset(self):self.s=np.zeros_like(self.mean)
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.shape!=self.mean.shape or not np.isfinite(x).all():raise ValueError("Observation shape")
        u=self.s+np.linalg.solve(self.L,x-self.mean)
        norm=np.linalg.norm(u)
        self.s=u*max(0.,1-self.allowance/norm) if norm>0 else u
        return float(np.linalg.norm(self.s))

class BoundedMeanE:
    """Hoeffding supermartingale mixture for conditional mean null and X in [0,1].
    Fixed positive/negative bets; no restarts. Returns log e-value.
    """
    def __init__(self,mean0=.5,bets=(-4.,-2.,-1.,-.5,.5,1.,2.,4.)):
        self.bets=vector(bets)
        if not 0<=mean0<=1 or not np.any(self.bets):raise ValueError("Invalid bounded null")
        self.mean0=mean0;self.reset()
    def reset(self):self.n=0;self.s=0.
    def update(self,x):
        x=float(x)
        if not 0<=x<=1:raise ValueError("Bounded observations")
        self.n+=1;self.s+=x-self.mean0
        return float(logsumexp(self.bets*self.s-self.n*self.bets**2/8)-np.log(len(self.bets)))
    def threshold(self,alpha):
        if not 0<alpha<1:raise ValueError("alpha in (0,1)")
        return float(-np.log(alpha))

class BoundedMeanCS:
    """Time-uniform Hoeffding confidence sequence by alpha spending.
    Conditional mean is fixed; range [0,1]. Not a tight mixture boundary.
    """
    def __init__(self,alpha=.05,mean0=.5):
        if not 0<alpha<1 or not 0<=mean0<=1:raise ValueError("Invalid alpha/null")
        self.alpha=alpha;self.mean0=mean0;self.reset()
    def reset(self):self.n=0;self.s=0.;self.interval=(0.,1.)
    def update(self,x):
        x=float(x)
        if not 0<=x<=1:raise ValueError("Bounded observations")
        self.n+=1;self.s+=x
        delta=self.alpha/(self.n*(self.n+1))
        r=np.sqrt(np.log(2/delta)/(2*self.n));m=self.s/self.n
        self.interval=(float(max(0,m-r)),float(min(1,m+r)))
        return float(abs(m-self.mean0)/r)

class LinearGaussianInnovation:
    """Kalman filter normalized innovation squared under fixed linear model."""
    def __init__(self,F=((1.,),),H=((1.,),),Q=((.1,),),R=((1.,),),mean=(0.,),covariance=((1.,),)):
        self.F,self.H,self.Q,self.R,self.mean,self.P0=map(lambda x:np.asarray(x,float),(F,H,Q,R,mean,covariance))
        d=len(self.mean);m=self.H.shape[0]
        if self.mean.ndim!=1 or self.F.shape!=(d,d) or self.H.shape!=(m,d) or self.Q.shape!=(d,d) or self.P0.shape!=(d,d) or self.R.shape!=(m,m):raise ValueError("Invalid Kalman shapes")
        if not all(np.isfinite(x).all() for x in (self.F,self.H,self.Q,self.R,self.mean,self.P0)):raise ValueError("Finite model required")
        for c in (self.Q,self.P0,self.R):
            if not np.allclose(c,c.T) or np.linalg.eigvalsh(c).min()<-1e-10:raise ValueError("PSD covariance required")
        np.linalg.cholesky(self.R);self.reset()
    def reset(self):self.m=self.mean.copy();self.P=self.P0.copy()
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.shape!=(self.H.shape[0],) or not np.isfinite(x).all():raise ValueError("Observation shape")
        p=self.F@self.P@self.F.T+self.Q;m=self.F@self.m
        z=x-self.H@m;S=self.H@p@self.H.T+self.R
        K=np.linalg.solve(S,self.H@p).T
        self.m=m+K@z;I=np.eye(len(m))-K@self.H
        self.P=I@p@I.T+K@self.R@K.T
        self.P=(self.P+self.P.T)/2
        return float(z@np.linalg.solve(S,z))

class GaussianHMMEvidence:
    """Known finite Gaussian HMM filtering. Score is negative predictive log density.
    No unsupervised training or unknown state count; separate detector control.
    """
    def __init__(self,means=((0.,),(2.,)),variances=((1.,),(1.,)),transition=((.99,.01),(.01,.99)),initial=(.5,.5)):
        self.means=np.asarray(means,float);self.var=np.asarray(variances,float);T=np.asarray(transition,float);p=vector(initial)
        if self.means.ndim!=2 or self.var.shape!=self.means.shape or np.any(self.var<=0) or T.shape!=(len(p),len(p)) or len(p)!=len(self.means) or np.any(T<0) or np.any(p<0) or not np.allclose(T.sum(1),1) or not np.isclose(p.sum(),1) or not np.isfinite(self.means).all() or not np.isfinite(self.var).all():raise ValueError("Proper finite HMM required")
        with np.errstate(divide="ignore"):self.logT=np.log(T);self.logp0=np.log(p)
        self.reset()
    def reset(self):self.logp=self.logp0.copy();self.n=0
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.shape!=(self.means.shape[1],) or not np.isfinite(x).all():raise ValueError("Observation shape")
        prior=self.logp if not self.n else logsumexp(self.logp[:,None]+self.logT,axis=0)
        lp=prior-.5*np.sum(np.log(2*np.pi*self.var)+(x-self.means)**2/self.var,axis=1)
        norm=float(logsumexp(lp));self.logp=lp-norm;self.n+=1
        return -norm


class PredictableBettingE:
    """Two-sided bounded-mean betting martingale with predictable adaptive bets.

    For E[X_t | past]=mean0, X_t in [0,1], each factor has conditional
    expectation one. Bets depend only on previous observations, are clipped
    strictly inside nonnegative-wealth bounds, and are never reset implicitly.
    Returns log of an equally weighted mixture of two wealth processes.
    """
    def __init__(self,mean0=.5,ridge=1.,fraction=.9):
        if not 0<mean0<1 or ridge<=0 or not 0<fraction<1:raise ValueError("Interior mean, positive ridge and fraction in (0,1)")
        self.mean0=mean0;self.ridge=ridge;self.fraction=fraction;self.reset()
    def reset(self):
        self.s=0.;self.q=self.ridge;self.log_wealth=np.zeros(2)
    def update(self,x):
        x=float(x)
        if not 0<=x<=1:raise ValueError("Bounded observations")
        z=x-self.mean0
        pos=min(self.fraction/self.mean0,max(0.,self.s/self.q))
        neg=max(-self.fraction/(1-self.mean0),min(0.,self.s/self.q))
        self.log_wealth+=np.log1p(np.array([pos,neg])*z)
        self.s+=z;self.q+=z*z
        return float(logsumexp(self.log_wealth)-np.log(2))
