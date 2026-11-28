"""Offline blocked Gaussian HMM and finite weak-limit sticky HDP-HMM.

Finite truncation K is a capacity, not a known semantic count. The weak-limit
hierarchy uses beta ~ Dir(gamma/K,...), pi_j ~ Dir(alpha beta + kappa e_j).
All historical states are resampled by forward filtering/backward sampling.
The implementation is not a truncation-free infinite-state sampler.
"""
import numpy as np
from scipy.special import logsumexp
from .collapsed_partition import moments
from .dependent_partition import draw

def ffbs(log_emission,transition,initial,rng):
    L=np.asarray(log_emission,float);T=np.asarray(transition,float);p=np.asarray(initial,float)
    if L.ndim!=2 or not len(L) or T.shape!=(L.shape[1],)*2 or p.shape!=(L.shape[1],) or not np.isfinite(L).all() or np.any(T<0) or np.any(p<0) or not np.allclose(T.sum(1),1) or not np.isclose(p.sum(),1):raise ValueError("Invalid finite HMM")
    with np.errstate(divide="ignore"):lt=np.log(T);lp=np.log(p)
    f=np.empty_like(L);q=lp+L[0];norm=logsumexp(q);f[0]=q-norm;ll=norm
    for t in range(1,len(L)):
        q=L[t]+logsumexp(f[t-1,:,None]+lt,axis=0);norm=logsumexp(q)
        if not np.isfinite(norm):raise FloatingPointError("No valid state path")
        f[t]=q-norm;ll+=norm
    z=np.empty(len(L),int);z[-1]=draw(f[-1],rng)
    for t in range(len(L)-2,-1,-1):z[t]=draw(f[t]+lt[:,z[t+1]],rng)
    return z,float(ll)

def tables(counts,beta,alpha,sticky,rng):
    """Antoniak table counts; sticky self tables split into base/sticky."""
    K=len(beta);base=np.zeros((K,K),int)
    for j in range(K):
        for k in range(K):
            n=counts[j,k]
            if n==0:continue
            b=alpha*beta[k];s=sticky if j==k else 0.
            a=b+s
            # First customer opens a table even when concentration tiny.
            m=1+int(np.sum(rng.random(n-1)<a/(a+np.arange(1,n))))
            base[j,k]=rng.binomial(m,b/a)
    return base

def proper_dirichlet(a,rng):
    # Very tiny Dirichlet concentrations can underflow in float64. Fail
    # explicitly rather than change the intended posterior with a floor.
    a=np.asarray(a,float)
    if np.any(a<=0) or not np.isfinite(a).all():raise FloatingPointError("Dirichlet parameter underflow")
    z=rng.dirichlet(a)
    if np.any(z<=0) or not np.isfinite(z).all():raise FloatingPointError("Dirichlet draw underflow; reduce truncation or increase concentration")
    return z

def blocked_hmm(x,capacity=6,alpha=5.,gamma=5.,sticky=5.,hierarchical=True,sweeps=30,seed=42,
                m0=0.,kappa0=1.,a0=2.,b0=1.,max_samples=4096,max_dimension=128):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or not 1<=capacity<=64 or min(alpha,gamma,kappa0,a0,b0)<=0 or sticky<0 or sweeps<1:raise ValueError("Invalid bounded HMM")
    n,d=x.shape;K=capacity;rng=np.random.default_rng(seed)
    # Explicit, strictly positive draws. For extreme hyperparameters the
    # bounded numerical implementation may reject an underflowing draw.
    beta=np.full(K,1/K);z=rng.integers(K,size=n);trace=[]
    for _ in range(sweeps):
        counts=np.zeros((K,K),int)
        np.add.at(counts,(z[:-1],z[1:]),1)
        if hierarchical:
            M=tables(counts,beta,alpha,sticky,rng)
            b=gamma/K+M.sum(0).astype(float);b[z[0]]+=1
            beta=proper_dirichlet(b,rng)
        # Fixed finite model uses uniform initial prior and independent
        # transition rows; hierarchical model draws initial state from beta.
        T=np.stack([proper_dirichlet(alpha*beta+sticky*np.eye(K)[j]+counts[j],rng) for j in range(K)])
        mu=[];var=[]
        for j in range(K):
            s=moments(x[z==j],d);k=kappa0+s.n;a=a0+s.n/2
            m=(kappa0*m0+s.n*s.mean)/k
            b=b0+s.m2/2+kappa0*s.n*(s.mean-m0)**2/(2*k)
            v=1/rng.gamma(a,1/b,size=d)
            var.append(v);mu.append(rng.normal(m,np.sqrt(v/k)))
        mu,var=np.stack(mu),np.stack(var)
        L=-.5*(np.log(2*np.pi*var)[None,:,:]+(x[:,None,:]-mu[None,:,:])**2/var[None,:,:]).sum(2)
        z,ll=ffbs(L,T,beta,rng)
        trace.append({"occupied":len(np.unique(z)),"conditional_log_likelihood":ll})
    return {"labels":z,"global_weights":beta,"transition":T,"means":mu,"variances":var,"trace":trace,
            "capacity":K,"note":"Final posterior path draw; not MAP or mixing certificate"}

def temporal_mixture(x,k=5,**params):return blocked_hmm(x,capacity=k,hierarchical=False,**params)["labels"]
def hdp_hmm_weak_limit(x,**params):return blocked_hmm(x,sticky=0.,**params)["labels"]
def sticky_hdp_hmm_weak_limit(x,**params):return blocked_hmm(x,**params)["labels"]
