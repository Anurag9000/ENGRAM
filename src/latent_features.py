"""Offline Indian buffet process latent-feature inference.

Collapsed linear-Gaussian model X=ZA+noise; rows may have multiple or zero
features. Gibbs binary updates and prior-proposal MH for singleton counts.
A finite resource cap rejects over-cap proposals (truncated target).
This is not an exclusive clustering partition or a causal learner.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit

def log_likelihood(x,z,sigma_x=.5,sigma_a=1.):
    x=np.asarray(x,float);z=np.asarray(z,float)
    if x.ndim!=2 or z.ndim!=2 or len(x)!=len(z) or min(sigma_x,sigma_a)<=0:
        raise ValueError("Invalid Gaussian feature model")
    n,d=x.shape;k=z.shape[1];v=sigma_x**2;a=sigma_a**2
    sq=float(np.sum(x*x))/v;logdet=n*np.log(v)
    if k:
        mat=np.eye(k)/a+z.T@z/v
        L=cho_factor(mat,lower=True,check_finite=False)
        zx=z.T@x/v
        sq-=float(np.sum(zx*cho_solve(L,zx,check_finite=False)))
        logdet+=k*np.log(a)+2*np.log(np.diag(L[0])).sum()
    return float(-.5*(n*d*np.log(2*np.pi)+d*logdet+sq))

def posterior_weights(x,z,sigma_x,sigma_a):
    if not z.shape[1]:return np.empty((0,x.shape[1]))
    return np.linalg.solve(z.T@z+(sigma_x/sigma_a)**2*np.eye(z.shape[1]),z.T@x)

def indian_buffet(x,alpha=1.,sigma_x=.5,sigma_a=1.,sweeps=30,seed=42,
                   max_features=64,max_samples=256,max_dimension=128):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(alpha,sigma_x,sigma_a)<=0 or min(sweeps,max_features)<1:
        raise ValueError("Invalid bounded IBP specification")
    n=len(x);rng=np.random.default_rng(seed);z=np.zeros((n,0),dtype=np.int8)
    trace=[];cap_rejects=0;accepted_new=0
    ll=lambda v:log_likelihood(x,v,sigma_x,sigma_a)
    for _ in range(sweeps):
        for i in rng.permutation(n):
            count=z.sum(0)-z[i]
            singleton=(count==0)
            old_count=int(z[i,singleton].sum())
            z=z[:,~singleton].copy()
            for k,m in enumerate(count[~singleton]):
                z[i,k]=0;l0=ll(z)
                z[i,k]=1;l1=ll(z)
                odds=np.log(m)-np.log(n-m)
                z[i,k]=rng.random()<expit(l1-l0+odds)
            def with_singletons(k):
                new=np.zeros((n,k),dtype=np.int8);new[i,:]=1
                return np.concatenate([z,new],axis=1)
            # Existing singleton columns have the same row support; their
            # posterior conditional count has Poisson(alpha/n) prior.
            proposed=int(rng.poisson(alpha/n));old=with_singletons(old_count)
            if z.shape[1]+proposed>max_features:
                cap_rejects+=1;z=old
            else:
                new=with_singletons(proposed)
                # Independence proposal equals the prior, so its probability
                # cancels the prior ratio. Rejection preserves the bounded target.
                if np.log(rng.random())<min(0.,ll(new)-ll(old)):
                    z=new;accepted_new+=1
                else:z=old
        trace.append({"features":z.shape[1],"log_likelihood":ll(z)})
    weights=posterior_weights(x,z,sigma_x,sigma_a)
    return {"features":z,"weights":weights,"trace":trace,"cap_rejects":cap_rejects,
            "singleton_proposal_accepts":accepted_new,
            "reconstruction_mse":float(np.mean((x-z@weights)**2))}
