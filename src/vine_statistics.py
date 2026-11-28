"""Specified-order simplified C-vine copulas and finite alphabet coding."""
import numpy as np
from scipy.special import ndtr,ndtri,gammaln
from scipy.stats import kendalltau,rankdata

def pair(u,v,family,theta,eps=1e-10):
    """Return log density and conditional CDF of v given u."""
    u=np.clip(u,eps,1-eps);v=np.clip(v,eps,1-eps)
    if family=="independence":return np.zeros_like(u),v
    if family=="gaussian":
        r=theta;a,b=ndtri(u),ndtri(v);s=1-r*r
        if not -1<r<1:raise ValueError("Gaussian correlation")
        return -.5*np.log(s)-(r*r*(a*a+b*b)-2*r*a*b)/(2*s),np.clip(ndtr((b-r*a)/np.sqrt(s)),eps,1-eps)
    if family=="clayton":
        if theta<=0:raise ValueError("Positive Clayton parameter")
        # Stable calculation of u^-theta + v^-theta - 1.
        a=-theta*np.log(u);b=-theta*np.log(v)
        m=np.maximum(a,b);S=m+np.log(np.exp(a-m)+np.exp(b-m)-np.exp(-m))
        logc=np.log1p(theta)-(theta+1)*(np.log(u)+np.log(v))-(2+1/theta)*S
        h=np.exp(-(theta+1)*np.log(u)-(1+1/theta)*S)
        return logc,np.clip(h,eps,1-eps)
    raise ValueError("Unsupported pair family")

def fit_cvine(x,order=None,family="gaussian",max_rows=10000,max_dimension=32):
    """Sequential method-of-moments fit with fixed root order.

    Fit pair parameters by Kendall tau on conditional pseudo-observations.
    Clayton is allowed only for positive dependence; negative pairs use
    Gaussian in auto mode. No automatic vine structure search or joint MLE.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or not 4<=len(x)<=max_rows or not 2<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or family not in ("gaussian","clayton","auto"):raise ValueError("Bounded finite vine rows")
    d=x.shape[1];order=list(range(d)) if order is None else list(order)
    if sorted(order)!=list(range(d)):raise ValueError("Root order must permute columns")
    if np.any(x.std(0)==0):raise ValueError("Constant copula margin")
    u=(rankdata(x[:,order],axis=0)-.5)/len(x);levels=[]
    for i in range(d-1):
        level=[]
        for j in range(i+1,d):
            tau=float(kendalltau(u[:,i],u[:,j]).statistic)
            if not np.isfinite(tau):raise ValueError("Degenerate conditional margin")
            f=family
            if f=="auto":f="clayton" if tau>.05 else "gaussian"
            if f=="clayton" and tau<=0:f="independence"
            if f=="gaussian":theta=float(np.clip(np.sin(np.pi*tau/2),-.98,.98))
            elif f=="clayton":theta=float(np.clip(2*tau/max(1e-12,1-tau),.001,20))
            else:theta=0.
            _,u[:,j]=pair(u[:,i],u[:,j],f,theta);level.append({"family":f,"theta":theta})
        levels.append(level)
    return {"order":order,"levels":levels,"dimension":d,"fit":"sequential Kendall tau; rank pseudo-observations"}

def cvine_log_density(u,model):
    """Evaluate the joint copula density on supplied interior marginal CDFs."""
    u=np.asarray(u,float);d=model["dimension"]
    if u.ndim!=2 or u.shape[1]!=d or not np.isfinite(u).all() or np.any((u<=0)|(u>=1)):raise ValueError("Interior aligned uniform coordinates")
    u=u[:,model["order"]].copy();out=np.zeros(len(u))
    for i,level in enumerate(model["levels"]):
        for j,p in enumerate(level,i+1):
            logc,u[:,j]=pair(u[:,i],u[:,j],p["family"],p["theta"]);out+=logc
    return out

def vine_copula(x,family="gaussian",order=None):
    """Fit a specified-order C-vine and return mean in-sample log copula density.

    Descriptive fitted statistic, not unbiased mutual information or a test.
    """
    model=fit_cvine(x,order,family)
    u=(rankdata(x,axis=0)-.5)/len(x)
    return float(cvine_log_density(u,model).mean())

def mdl(symbols,alphabet_size):
    """Enumerative multinomial two-part code length in nats.

    Known finite alphabet and length. Encode count composition uniformly
    among C(n+k-1,k-1) possibilities, then sequence uniformly within its
    type class. Exact idealized code length, not general universal MDL.
    """
    x=np.asarray(symbols,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or np.any(x!=np.floor(x)) or not isinstance(alphabet_size,int) or not 1<=alphabet_size<=1000000 or np.any((x<0)|(x>=alphabet_size)):raise ValueError("Known finite integer alphabet required")
    n=len(x);counts=np.unique(x,return_counts=True)[1];k=alphabet_size
    return float(gammaln(n+k)-gammaln(k)-np.sum(gammaln(counts+1)))

def state_space_innovation(x,**params):
    """Standardized one-step innovation rows of specified linear Gaussian model.

    Resets at the start of the supplied ordered window. No fitting or
    future smoothing. Output uses the Cholesky-whitened innovation.
    """
    from .temporal_models import LinearGaussianInnovation
    m=LinearGaussianInnovation(**params);x=np.asarray(x,float)
    if x.ndim!=2 or not len(x) or x.shape[1]!=m.H.shape[0] or not np.isfinite(x).all():raise ValueError("Ordered observation rows")
    out=[]
    for row in x:
        pred=m.F@m.m;p=m.F@m.P@m.F.T+m.Q
        S=m.H@p@m.H.T+m.R
        out.append(np.linalg.solve(np.linalg.cholesky(S),row-m.H@pred))
        m.update(row)
    return np.stack(out)
