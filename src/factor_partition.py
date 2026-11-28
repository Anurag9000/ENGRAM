"""Offline DP mixture of Gaussian factor analyzers via partially collapsed Gibbs.

Each observation has an independent N(0,I) factor. Each occupied component
has its own diagonal residual variances and Gaussian regression coefficients
(intercept + loading matrix) with normal-inverse-gamma conjugate priors.
No fixed semantic K. Resource caps apply to the supplied offline matrix.
"""
import numpy as np
from scipy.special import gammaln
from .dependent_partition import draw
from .collapsed_partition import canonical

def posterior(x,h,mean_precision=1.,loading_precision=1.,a0=2.,b0=1.):
    """Shared coefficient precision; one independent NIG per output coordinate."""
    x=np.asarray(x,float);h=np.asarray(h,float)
    if x.ndim!=2 or h.ndim!=2 or len(x)!=len(h) or min(mean_precision,loading_precision,a0,b0)<=0:raise ValueError("Proper regression prior and paired rows")
    H=np.c_[np.ones(len(h)),h];d=x.shape[1];p=H.shape[1]
    prior=np.diag(np.r_[mean_precision,np.full(p-1,loading_precision)])
    A=prior+H.T@H;B=np.linalg.solve(A,H.T@x)
    residual=x-H@B
    b=b0+.5*((residual**2).sum(0)+np.sum(B*(prior@B),axis=0))
    return A,B,a0+len(x)/2,b,prior

def log_marginal(x,h,**prior):
    A,B,a,b,P=posterior(x,h,**prior);n,d=x.shape
    a0=prior.get("a0",2.);b0=prior.get("b0",1.)
    ld=np.linalg.slogdet(P)[1]-np.linalg.slogdet(A)[1]
    return float(d*(gammaln(a)-gammaln(a0)+a0*np.log(b0)+.5*ld-.5*n*np.log(2*np.pi))-a*np.log(b).sum())

def factor_gibbs(x,rank=2,alpha=1.,sweeps=20,seed=42,mean_precision=1.,
                 loading_precision=1.,a0=2.,b0=1.,max_samples=512,max_dimension=128):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=rank<x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(alpha,mean_precision,loading_precision,a0,b0)<=0 or sweeps<1:raise ValueError("Invalid bounded DP factor model")
    n,d=x.shape;z=np.zeros(n,int);rng=np.random.default_rng(seed);h=rng.normal(size=(n,rank));trace=[]
    prior=dict(mean_precision=mean_precision,loading_precision=loading_precision,a0=a0,b0=b0)
    for _ in range(sweeps):
        for i in rng.permutation(n):
            z[i]=-1;ids=np.unique(z[z>=0]);q=[]
            for j in ids:
                mask=z==j;old=log_marginal(x[mask],h[mask],**prior);mask[i]=True
                q.append(np.log(mask.sum()-1)+log_marginal(x[mask],h[mask],**prior)-old)
            q.append(np.log(alpha)+log_marginal(x[i:i+1],h[i:i+1],**prior))
            j=draw(q,rng);z[i]=ids[j] if j<len(ids) else int(z.max())+1
        z=canonical(z)
        # Sample regression parameters and then latent factors given those
        # parameters. Discard parameters before next collapsed label sweep.
        for j in np.unique(z):
            ids=np.flatnonzero(z==j);A,B,a,b,_=posterior(x[ids],h[ids],**prior)
            v=1/rng.gamma(a,1/b)
            L=np.linalg.cholesky(A)
            W=B+np.linalg.solve(L.T,rng.normal(size=B.shape))*np.sqrt(v)[None,:]
            mu=W[0];load=W[1:]
            C=np.eye(rank)+(load/v)@load.T
            m=np.linalg.solve(C,(load/v)@(x[ids]-mu).T).T
            LC=np.linalg.cholesky(C)
            h[ids]=m+np.linalg.solve(LC.T,rng.normal(size=(rank,len(ids)))).T
        if not np.isfinite(h).all():raise FloatingPointError("Nonfinite latent factors")
        trace.append({"components":len(np.unique(z)),"latent_second_moment":float(np.mean(h*h))})
    return {"labels":z,"latent_factors":h,"trace":trace,"note":"One posterior sample; factor rotations are not identifiable"}

def dp_factor_model(x,**params):return factor_gibbs(x,**params)["labels"]
