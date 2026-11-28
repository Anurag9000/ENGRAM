"""Bounded offline nonexchangeable link and robust mixture posterior samplers."""
import numpy as np
from scipy.special import gammaln,logsumexp
from .collapsed_partition import moments,marginal,canonical
from .utils import vector

def draw(q,rng):
    q=np.asarray(q,float);p=np.exp(q-logsumexp(q))
    return int(rng.choice(len(q),p=p/p.sum()))

def link_partition(links):
    """Connected components of directed links, ignoring orientation."""
    a=np.asarray(links,int);n=len(a)
    if a.ndim!=1 or np.any(a<0) or np.any(a>=n):raise ValueError("Invalid link indices")
    parent=np.arange(n)
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in enumerate(a):parent[root(i)]=root(j)
    return canonical([root(i) for i in range(n)])

def ddcrp(x,alpha=1.,scale=10.,kernel="exponential",sweeps=15,seed=42,max_samples=256,max_dimension=128,
          m0=0.,kappa0=1.,a0=2.,b0=1.):
    """Sequential-link ddCRP with exponential or hard index-distance decay.

    Link i chooses self or an earlier observation. Gibbs evaluates full
    connected-component collapsed likelihood for each candidate link.
    Offline posterior on the whole provided sequence; not a causal filter.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(alpha,scale,kappa0,a0,b0)<=0 or sweeps<1 or kernel not in ("exponential","window"):
        raise ValueError("Invalid bounded ddCRP")
    n,d=x.shape;prior=dict(m0=m0,kappa0=kappa0,a0=a0,b0=b0)
    rng=np.random.default_rng(seed);links=np.arange(n);trace=[]
    def score(z):
        return sum(marginal(moments(x[z==k],d),**prior) for k in np.unique(z))
    for _ in range(sweeps):
        for i in rng.permutation(n):
            candidates=np.arange(i+1)
            if kernel=="window":candidates=candidates[i-candidates<=scale]
            logprior=-(i-candidates)/scale if kernel=="exponential" else np.zeros(len(candidates))
            logprior[-1]=np.log(alpha)
            q=[]
            for j,w in zip(candidates,logprior):
                links[i]=j;q.append(w+score(link_partition(links)))
            links[i]=candidates[draw(q,rng)]
        z=link_partition(links)
        trace.append({"components":len(np.unique(z)),"log_emission_marginal":score(z)})
    return {"labels":link_partition(links),"links":links,"trace":trace}

def distance_dependent_crp(x,**params):return ddcrp(x,**params)["labels"]

def weighted_stats(x,w,m0,kappa0,a0,b0):
    """Shared latent precision per vector; diagonal Gaussian emissions."""
    n,d=x.shape;mass=w.sum();k=kappa0+mass
    m=(kappa0*m0+(w[:,None]*x).sum(0))/k
    b=b0+.5*((w[:,None]*(x-m)**2).sum(0)+kappa0*(m-m0)**2)
    return k,m,a0+n/2,b

def weighted_marginal(x,w,m0=0.,kappa0=1.,a0=2.,b0=1.):
    n,d=x.shape;k,m,a,b=weighted_stats(x,w,m0,kappa0,a0,b0)
    return float(d*(gammaln(a)-gammaln(a0)+a0*np.log(b0)+.5*np.log(kappa0/k)-n/2*np.log(2*np.pi)+.5*np.log(w).sum())-a*np.log(b).sum())

def dp_student_gibbs(x,alpha=1.,df=4.,sweeps=30,seed=42,max_samples=512,max_dimension=128,
                     m0=0.,kappa0=1.,a0=2.,b0=1.):
    """Exact conditional Gibbs updates for DP mixture of multivariate Student-t
    emissions with fixed df, diagonal scale, shared Gamma precision per row,
    and independent coordinate NIG priors. Final posterior draw only.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(alpha,df,kappa0,a0,b0)<=0 or sweeps<1:
        raise ValueError("Invalid bounded DP Student-t")
    n,d=x.shape;rng=np.random.default_rng(seed);z=np.zeros(n,int);w=np.ones(n);trace=[]
    prior=dict(m0=m0,kappa0=kappa0,a0=a0,b0=b0)
    for _ in range(sweeps):
        # Collapsed label conditional given latent precisions.
        for i in rng.permutation(n):
            z[i]=-1;ids=np.unique(z[z>=0]);q=[]
            for j in ids:
                mask=z==j;v=weighted_marginal(x[mask],w[mask],**prior)
                mask[i]=True
                q.append(np.log(mask.sum()-1)+weighted_marginal(x[mask],w[mask],**prior)-v)
            q.append(np.log(alpha)+weighted_marginal(x[i:i+1],w[i:i+1],**prior))
            j=draw(q,rng);z[i]=ids[j] if j<len(ids) else int(z.max())+1
        z=canonical(z)
        # Draw emission parameters given labels/scales, then conditional Gamma
        # scales given those parameters. Parameters discarded before next
        # collapsed label sweep (partially collapsed Gibbs ordering).
        for j in np.unique(z):
            mask=z==j;k,m,a,b=weighted_stats(x[mask],w[mask],**prior)
            variance=1/rng.gamma(a,1/b)
            mu=rng.normal(m,np.sqrt(variance/k))
            delta=((x[mask]-mu)**2/variance).sum(1)
            w[mask]=rng.gamma((df+d)/2,2/(df+delta))
        if not np.isfinite(w).all() or np.any(w<=0):raise FloatingPointError("Invalid sampled precision")
        trace.append({"components":len(np.unique(z)),"mean_precision":float(w.mean())})
    return {"labels":z,"precisions":w,"trace":trace}

def dp_student_offline(x,**params):return dp_student_gibbs(x,**params)["labels"]
