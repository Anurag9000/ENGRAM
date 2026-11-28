"""Offline collapsed DP Gaussian partition MCMC.

Independent coordinate NIG prior. Gibbs sweeps and reversible anchored random
split/merge proposals preserve the collapsed posterior (up to roundoff).
Random splits are deliberately simpler and often less efficient than
restricted-Gibbs proposals. No posterior convergence guarantee is implied.
"""
import numpy as np
from scipy.special import gammaln,logsumexp
from .statistics import Moments
from .mixtures import nig_predictive

def moments(x,d):
    if not len(x):return Moments.empty(d)
    mean=x.mean(0)
    return Moments(len(x),mean,((x-mean)**2).sum(0))

def marginal(s,m0=0.,kappa0=1.,a0=2.,b0=1.):
    if min(kappa0,a0,b0)<=0:raise ValueError("Proper NIG prior required")
    n=s.n;d=len(s.mean);k=kappa0+n;a=a0+n/2
    b=b0+s.m2/2+kappa0*n*(s.mean-m0)**2/(2*k)
    return float(d*(gammaln(a)-gammaln(a0)+a0*np.log(b0)+.5*np.log(kappa0/k)-.5*n*np.log(2*np.pi))-a*np.log(b).sum())

def partition_score(x,labels,alpha=1.,**prior):
    x=np.asarray(x,float);labels=np.asarray(labels)
    if x.ndim!=2 or labels.shape!=(len(x),) or alpha<=0:raise ValueError("Invalid partition")
    return sum(np.log(alpha)+gammaln(len(ids))+marginal(moments(x[ids],x.shape[1]),**prior)
               for j in np.unique(labels) for ids in [np.flatnonzero(labels==j)])+gammaln(alpha)-gammaln(alpha+len(x))

def canonical(labels):
    mapping={};out=[]
    for j in labels:
        if j not in mapping:mapping[j]=len(mapping)
        out.append(mapping[j])
    return np.array(out,int)

def split_merge(x,labels,rng,alpha=1.,**prior):
    n=len(x)
    if n<2:return labels.copy(),False
    i,j=rng.choice(n,2,replace=False)
    a,b=labels[i],labels[j];proposal=labels.copy()
    ids=np.flatnonzero((labels==a)|(labels==b))
    log_reverse_forward=(len(ids)-2)*np.log(2.)
    if a==b:
        k=int(labels.max())+1
        other=ids[(ids!=i)&(ids!=j)]
        proposal[j]=k;proposal[other[rng.random(len(other))<.5]]=k
    else:
        proposal[labels==b]=a
        log_reverse_forward=-log_reverse_forward
    delta=partition_score(x,proposal,alpha,**prior)-partition_score(x,labels,alpha,**prior)+log_reverse_forward
    accept=np.log(rng.random())<min(0.,delta)
    return canonical(proposal if accept else labels),bool(accept)

def fit_partition(x,alpha=1.,sweeps=30,split_merge_moves=0,m0=0.,kappa0=1.,a0=2.,b0=1.,
                  seed=42,max_samples=1024,max_dimension=128):
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension or not np.isfinite(x).all() or min(alpha,kappa0,a0,b0)<=0 or sweeps<1 or split_merge_moves<0:
        raise ValueError("Invalid offline partition MCMC")
    n,d=x.shape;prior=dict(m0=m0,kappa0=kappa0,a0=a0,b0=b0)
    rng=np.random.default_rng(seed);labels=np.zeros(n,int);trace=[];accepted=0
    empty=Moments.empty(d)
    for _ in range(sweeps):
        for i in rng.permutation(n):
            labels[i]=-1
            ids=np.unique(labels[labels>=0])
            s=[moments(x[labels==k],d) for k in ids]
            q=[np.log(v.n)+nig_predictive(x[i],v,**prior) for v in s]
            q.append(np.log(alpha)+nig_predictive(x[i],empty,**prior))
            q=np.array(q);p=np.exp(q-logsumexp(q))
            j=int(rng.choice(len(p),p=p/p.sum()))
            labels[i]=int(ids[j]) if j<len(ids) else int(labels.max())+1
        labels=canonical(labels)
        for _ in range(split_merge_moves):
            labels,ok=split_merge(x,labels,rng,alpha,**prior);accepted+=ok
        trace.append({"components":len(np.unique(labels)),"log_partition_joint":partition_score(x,labels,alpha,**prior)})
    return {"labels":labels,"trace":trace,"split_merge_accepted":accepted,"split_merge_proposed":sweeps*split_merge_moves,
            "note":"Final MCMC sample, not posterior MAP or convergence certificate"}

def dp_gibbs_offline(x,**params):return fit_partition(x,**params)["labels"]
def dp_split_merge_offline(x,split_merge_moves=2,**params):return fit_partition(x,split_merge_moves=split_merge_moves,**params)["labels"]
