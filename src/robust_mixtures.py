"""Offline EM controls with explicit dimensions and likelihood definitions.

Student-t uses a shared fixed degrees-of-freedom parameter and a full latent
scale per observation/component (diagonal scale matrices). Factor analyzers
and PPCA use Gaussian latent factors and diagonal/isotropic residual noise.
All methods are transductive and require fixed K, not unknown-K learners.
"""
import numpy as np
from scipy.special import gammaln,logsumexp
from sklearn.cluster import KMeans

def _data(x,k,iterations,regularization):
    a=np.asarray(x,float)
    if a.ndim!=2 or not 1<=k<=len(a) or not np.isfinite(a).all() or iterations<1 or regularization<=0:
        raise ValueError("Invalid mixture observations/configuration")
    return a

def _init(x,k,seed,reg):
    labels=KMeans(k,n_init=10,random_state=seed).fit_predict(x)
    means=np.stack([x[labels==j].mean(0) if np.any(labels==j) else x[j] for j in range(k)])
    weights=np.maximum(np.bincount(labels,minlength=k),1).astype(float);weights/=weights.sum()
    var=np.stack([x[labels==j].var(0)+reg if np.sum(labels==j)>1 else x.var(0)+reg for j in range(k)])
    return means,weights,var

def student_t_fit(x,k,df=5.,iterations=100,regularization=1e-5,tol=1e-6,seed=42):
    """Diagonal multivariate Student-t mixture, fixed df, EM/ECM."""
    x=_data(x,k,iterations,regularization);n,d=x.shape
    if df<=0 or tol<0:raise ValueError("Positive df/nonnegative tolerance")
    means,weights,var=_init(x,k,seed,regularization)
    trace=[]
    def estep():
        dist=np.stack([np.sum((x-m)**2/v,axis=1) for m,v in zip(means,var)],axis=1)
        logp=(gammaln((df+d)/2)-gammaln(df/2)-.5*d*np.log(df*np.pi)
              -.5*np.log(var).sum(1)[None,:]-.5*(df+d)*np.log1p(dist/df)+np.log(weights)[None,:])
        normal=logsumexp(logp,axis=1)
        return np.exp(logp-normal[:,None]),(df+d)/(df+dist),float(normal.sum())
    for _ in range(iterations):
        r,u,ll=estep();trace.append(ll)
        if len(trace)>1 and abs(trace[-1]-trace[-2])<=tol*(1+abs(trace[-2])):break
        nk=r.sum(0);ru=r*u;mass=ru.sum(0)
        for j in range(k):
            if nk[j]<1e-12 or mass[j]<1e-12:continue
            means[j]=ru[:,j]@x/mass[j]
            var[j]=np.maximum((ru[:,j,None]*(x-means[j])**2).sum(0)/nk[j],regularization)
        weights=np.maximum(nk,1e-12);weights/=weights.sum()
    r,_,ll=estep()
    return {"labels":r.argmax(1),"responsibilities":r,"means":means,"scales":var,"weights":weights,
            "log_likelihood":ll,"trace":trace,"df":df}

def student_t_mixture(x,k,**params):return student_t_fit(x,k,**params)["labels"]

def factor_fit(x,k,rank=2,iterations=100,regularization=1e-5,tol=1e-6,seed=42,isotropic=False,
               max_dimension=256,max_samples=50000):
    """Gaussian mixture of factor analyzers; PPCA if residuals isotropic.

    E-step uses exact conditional Gaussian latent moments. M-step jointly
    estimates means/loadings using augmented latent sufficient statistics,
    then diagonal/isotropic residual variance. Floors are explicit.
    """
    x=_data(x,k,iterations,regularization);n,d=x.shape
    if not 1<=rank<d<=max_dimension or n>max_samples or tol<0:raise ValueError("Invalid factor rank or resource cap")
    means,weights,var=_init(x,k,seed,regularization)
    rng=np.random.default_rng(seed)
    load=rng.normal(size=(k,d,rank))*np.sqrt(var[:,:,None]/rank)*.3
    noise=np.maximum(var*.8,regularization)
    if isotropic:noise=np.repeat(noise.mean(1,keepdims=True),d,axis=1)
    trace=[];I=np.eye(rank)
    def estep():
        lp=[];latent=[];post_cov=[]
        for j in range(k):
            L=load[j];psi=noise[j];v=x-means[j]
            A=I+(L.T/psi)@L;C=np.linalg.solve(A,I)
            m=(v/psi)@L@C
            ld=np.log(psi).sum()+np.linalg.slogdet(A)[1]
            q=(v*v/psi).sum(1)-np.sum(m*(v/psi@L),axis=1)
            lp.append(np.log(weights[j])-.5*(d*np.log(2*np.pi)+ld+np.maximum(0,q)))
            latent.append(m);post_cov.append(C)
        lp=np.stack(lp,axis=1);z=logsumexp(lp,axis=1)
        return np.exp(lp-z[:,None]),latent,post_cov,float(z.sum())
    for _ in range(iterations):
        r,latent,post_cov,ll=estep();trace.append(ll)
        if len(trace)>1 and abs(trace[-1]-trace[-2])<=tol*(1+abs(trace[-2])):break
        nk=r.sum(0)
        for j in range(k):
            w=r[:,j];mass=nk[j]
            if mass<1e-10:continue
            m=latent[j];C=post_cov[j]
            H=np.c_[np.ones(n),m]
            S=H.T@(H*w[:,None]);S[1:,1:]+=mass*C
            XH=x.T@(H*w[:,None])
            W=np.linalg.solve(S,XH.T).T
            means[j]=W[:,0];load[j]=W[:,1:]
            resid=(w[:,None]*x*x).sum(0)-2*np.sum(W*XH,axis=1)+np.sum((W@S)*W,axis=1)
            v=np.maximum(resid/mass,regularization)
            noise[j]=np.full(d,v.mean()) if isotropic else v
        weights=np.maximum(nk,1e-12);weights/=weights.sum()
    r,_,_,ll=estep()
    return {"labels":r.argmax(1),"responsibilities":r,"means":means,"loadings":load,"noise":noise,
            "weights":weights,"log_likelihood":ll,"trace":trace}

def mixture_factor_analyzers(x,k,**params):return factor_fit(x,k,**params)["labels"]
def mixture_ppca(x,k,**params):return factor_fit(x,k,isotropic=True,**params)["labels"]
