"""Causal sequential detectors with explicit null/alternative assumptions.

Alarm thresholds are not universal p-values. BOCPD uses a bounded run-length
posterior and drops tail mass beyond max_run (reported approximation).
"""
from collections import deque
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t,norm,ks_2samp
from .divergences import mmd2,energy2
from .utils import vector

class BOCPD:
    def __init__(self,hazard=.01,max_run=200,mean0=0.,kappa0=1.,a0=2.,b0=1.,recent=3):
        if not 0<hazard<1 or max_run<2 or not 1<=recent<max_run or min(kappa0,a0,b0)<=0:raise ValueError("Invalid BOCPD prior")
        self.hazard=hazard;self.max_run=max_run;self.recent=recent
        self.prior=(mean0,kappa0,a0,b0)
        self.reset()
    def reset(self):
        self.logp=np.array([0.])
        self.mean,self.kappa,self.a,self.b=(np.array([x],float) for x in self.prior)
        self.dropped_mass=0.
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Nonfinite input")
        scale=np.sqrt(self.b*(self.kappa+1)/(self.a*self.kappa))
        pred=t.logpdf(x,df=2*self.a,loc=self.mean,scale=scale)
        growth=self.logp+pred+np.log1p(-self.hazard)
        reset=logsumexp(self.logp+pred)+np.log(self.hazard)
        lp=np.r_[reset,growth]
        normal=logsumexp(lp)
        self.dropped_mass=float(np.exp(lp[self.max_run+1:]-normal).sum())
        lp=lp[:self.max_run+1]
        self.logp=lp-logsumexp(lp)
        m,k,a,b=self.mean,self.kappa,self.a,self.b
        self.mean=np.r_[self.prior[0],(k*m+x)/(k+1)][:len(lp)]
        self.kappa=np.r_[self.prior[1],k+1][:len(lp)]
        self.a=np.r_[self.prior[2],a+.5][:len(lp)]
        self.b=np.r_[self.prior[3],b+k*(x-m)**2/(2*(k+1))][:len(lp)]
        return float(np.exp(self.logp[:self.recent+1]).sum())

class WindowEvidence:
    def __init__(self,method="mosum",window=32,regularization=1e-5,gamma=1.):
        if method not in ("mosum","kswin_fixed","kernel_change","energy_change","hotelling") or window<2 or min(regularization,gamma)<=0:
            raise ValueError("Invalid window detector")
        self.method=method;self.window=window;self.reg=regularization;self.gamma=gamma
        self.values=deque(maxlen=2*window)
    def reset(self):self.values.clear()
    def update(self,x):
        x=np.atleast_1d(x).astype(float)
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError("Invalid observation")
        self.values.append(x.copy())
        if len(self.values)<2*self.window:return None
        a,b=np.split(np.stack(self.values),2)
        if self.method=="mosum":
            return float(np.linalg.norm(a.mean(0)-b.mean(0)))
        if self.method=="kswin_fixed":
            if a.shape[1]!=1:raise ValueError("Scalar KS detector")
            return float(ks_2samp(a[:,0],b[:,0]).statistic)
        if self.method=="kernel_change":return mmd2(a,b,gamma=self.gamma)
        if self.method=="energy_change":return energy2(a,b)
        c=(np.atleast_2d(np.cov(a,rowvar=False))+np.atleast_2d(np.cov(b,rowvar=False)))/2
        delta=a.mean(0)-b.mean(0)
        return float(self.window/2*delta@np.linalg.solve(c+self.reg*np.eye(len(delta)),delta))

class GaussianLR:
    """Simple fixed Gaussian hypotheses, common known variance."""
    def __init__(self,method="sprt",mu0=0.,mu1=1.,sigma=1.,hazard=.01):
        if method not in ("sprt","shiryaev","shiryaev_roberts") or sigma<=0 or mu0==mu1 or not 0<hazard<1:
            raise ValueError("Invalid simple hypotheses")
        self.method=method;self.mu0=mu0;self.mu1=mu1;self.sigma=sigma;self.hazard=hazard;self.reset()
    def reset(self):self.value=0. if self.method=="sprt" else -np.inf
    def update(self,x):
        x=float(x)
        if not np.isfinite(x):raise ValueError("Nonfinite input")
        lr=((x-self.mu0)**2-(x-self.mu1)**2)/(2*self.sigma**2)
        if self.method=="sprt":self.value+=lr
        elif self.method=="shiryaev_roberts":self.value=np.logaddexp(0,self.value)+lr
        else:self.value=np.logaddexp(np.log(self.hazard),self.value)-np.log1p(-self.hazard)+lr
        return float(self.value)

def detector(spec):
    spec=dict(spec);name=spec.pop("id")
    if name=="bocpd":return BOCPD(**spec)
    from .sequential_extra import GaussianGLR,GaussianMeanE,MultivariateEWMA,DirectionalMCUSUM,BoundedWindowScan
    extra={"glr":GaussianGLR,"gaussian_mean_e":GaussianMeanE,"mewma":MultivariateEWMA,"mcusum_directional":DirectionalMCUSUM,"bounded_window_scan":BoundedWindowScan}
    if name in extra:return extra[name](**spec)
    from .temporal_models import KSWINScore,CrosierCUSUM,BoundedMeanE,BoundedMeanCS,LinearGaussianInnovation,GaussianHMMEvidence
    monitors={"kswin_score":KSWINScore,"mcusum":CrosierCUSUM,"bounded_mean_e":BoundedMeanE,"confidence_sequence":BoundedMeanCS,"state_space_detector":LinearGaussianInnovation,"hmm_detector":GaussianHMMEvidence}
    if name=="e_process":
        from .temporal_models import PredictableBettingE
        return PredictableBettingE(**spec)
    if name in monitors:return monitors[name](**spec)
    from .drift_adapters import ADWIN,KSWIN,GraphChange
    native={"adwin":ADWIN,"kswin":KSWIN,"graph_change":GraphChange}
    if name in native:return native[name](**spec)
    if name in ("sprt","shiryaev","shiryaev_roberts"):return GaussianLR(method=name,**spec)
    return WindowEvidence(method=name,**spec)

def path_scores(spec,x):
    d=detector(spec)
    return [d.update(v) for v in x]

def calibrate_max(spec,null_paths,alpha=.05):
    """Empirical finite-horizon familywise alarm threshold via split rank.

    Exchangeable independent null paths required for rank guarantee. No
    assumption of independence among overlapping windows within each path.
    """
    if not 0<alpha<1:raise ValueError("alpha in (0,1)")
    maxima=[]
    for x in null_paths:
        scores=[s for s in path_scores(spec,x) if s is not None]
        if not scores:raise ValueError("Null horizon too short")
        maxima.append(max(scores))
    n=len(maxima);rank=int(np.ceil((n+1)*(1-alpha)))
    if rank>n:raise ValueError("Insufficient independent null paths")
    return float(np.sort(maxima)[rank-1])

def first_alarm(spec,x,threshold):
    d=detector(spec)
    for i,v in enumerate(x):
        score=d.update(v)
        if score is not None and score>threshold:return i
    return None
