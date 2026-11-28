"""Retrospective slice inference for HDP-HMM and explicit-duration HDP-HSMM.

Global posterior weights retain an uninstantiated residual, and transition
rows split residual mass as new states become slice-accessible. A safety
limit raises rather than silently truncating the infinite-state model.
The HSMM uses a declared finite categorical duration support and augments
rejected self transitions. Last durations are right censored.

References: Van Gael et al. (2008), doi:10.1145/1390156.1390293;
Johnson & Willsky (2013), https://jmlr.org/papers/v14/johnson13a.html.
Offline posterior path sampling, not causal learning.
"""
import numpy as np
from scipy.special import logsumexp

def log_dirichlet(a,rng):
    """Log-domain Gamma normalization, including shapes below one."""
    a=np.asarray(a,float)
    if not np.isfinite(a).all() or np.any(a<=0):raise FloatingPointError("Invalid Dirichlet concentration")
    shape=np.where(a<1,a+1,a)
    g=rng.gamma(shape)
    if np.any(g<=0):raise FloatingPointError("Gamma draw underflow")
    logg=np.log(g)
    small=a<1
    logg[small]+=np.log(np.maximum(rng.random(np.count_nonzero(small)),np.finfo(float).tiny))/a[small]
    if not np.isfinite(logg).all():raise FloatingPointError("Log Gamma draw overflow")
    return logg-logsumexp(logg)

def _draw(logp,rng):
    v=np.asarray(logp,float).ravel();norm=logsumexp(v)
    if not np.isfinite(norm):raise FloatingPointError("No feasible slice path")
    p=np.exp(v-norm);return int(rng.choice(len(p),p=p/p.sum()))

def _normalized(logp):
    n=logsumexp(logp)
    if not np.isfinite(n):raise FloatingPointError("No feasible slice path")
    return logp-n

def _nojump_self(rows):
    t=rows.copy()
    t[np.arange(len(t)),np.arange(len(t))]=-np.inf
    return t-logsumexp(t,axis=1,keepdims=True)

def beam_ffbs(L,logT,logbeta,logu,rng,logdur=None,max_work_bytes=268435456):
    """Conditional slice path draw. Transition probabilities cancel against
    the uniform auxiliary density, leaving feasibility indicators."""
    n,K=L.shape
    if logdur is None:
        if 8*(n*K+4*K*K)>max_work_bytes:raise MemoryError("HMM slice workspace")
        f=np.empty((n,K));f[0]=_normalized(np.where(logbeta>logu[0],L[0],-np.inf))
        for t in range(1,n):
            mask=np.where(logT>logu[t],0.,-np.inf)
            f[t]=_normalized(L[t]+logsumexp(f[t-1,:,None]+mask,axis=0))
        z=np.empty(n,int);z[-1]=_draw(f[-1],rng)
        for t in range(n-2,-1,-1):
            z[t]=_draw(np.where(logT[:,z[t+1]]>logu[t+1],f[t],-np.inf),rng)
        return z,None
    D=logdur.shape[1]
    if 8*(n*K*D+6*K*K*D)>max_work_bytes:raise MemoryError("HSMM slice workspace")
    jump=logT[:,:,None]+logdur[None,:,:]
    f=np.empty((n,K,D))
    f[0]=_normalized(np.where(logbeta[:,None]+logdur>logu[0],L[0,:,None],-np.inf))
    for t in range(1,n):
        valid=np.where(jump>logu[t],0.,-np.inf)
        entry=logsumexp(f[t-1,:,0,None,None]+valid,axis=0)
        countdown=np.full((K,D),-np.inf);countdown[:,:-1]=f[t-1,:,1:]
        f[t]=_normalized(L[t,:,None]+np.logaddexp(entry,countdown))
    z=np.empty(n,int);r=np.empty(n,int)
    z[-1],r[-1]=divmod(_draw(f[-1],rng),D)
    for t in range(n-2,-1,-1):
        prior=np.full((K,D),-np.inf)
        prior[:,0]=np.where(jump[:,z[t+1],r[t+1]]>logu[t+1],f[t,:,0],-np.inf)
        if r[t+1]+1<D:prior[z[t+1],r[t+1]+1]=f[t,z[t+1],r[t+1]+1]
        z[t],r[t]=divmod(_draw(prior,rng),D)
    return z,r

def _emission(rows,d,rng,m0,kappa0,a0,b0):
    n=len(rows);mean=rows.mean(0) if n else np.zeros(d)
    scatter=np.sum((rows-mean)**2,axis=0) if n else np.zeros(d)
    k=kappa0+n;a=a0+n/2
    m=(kappa0*m0+n*mean)/k
    b=b0+scatter/2+kappa0*n*(mean-m0)**2/(2*k)
    v=1/rng.gamma(a,1/b,size=d)
    mu=rng.normal(m,np.sqrt(v/k))
    if not np.isfinite(v).all() or np.any(v<=0) or not np.isfinite(mu).all():raise FloatingPointError("Emission draw invalid")
    return mu,v

def _transition_rows(logbeta,counts,alpha,sticky,rng):
    base=alpha*np.exp(logbeta);K=len(base)-1
    rows=[]
    for j in range(K):
        a=base.copy();a[:-1]+=counts[j];a[j]+=sticky
        rows.append(log_dirichlet(a,rng))
    return np.stack(rows)

def _tables(counts,logbeta,alpha,sticky,rng,max_auxiliary):
    if int(counts.sum())>max_auxiliary:raise MemoryError("CRF auxiliary customer cap")
    K=len(counts);out=np.zeros(K,int)
    for j in range(K):
        for k in range(K):
            n=int(counts[j,k])
            if not n:continue
            logb=np.log(alpha)+logbeta[k]
            logs=np.log(sticky) if sticky>0 and j==k else -np.inf
            loga=np.logaddexp(logb,logs)
            # Antoniak draw via independent Bernoulli table-opening events.
            m=1+int(np.sum(np.log(np.maximum(rng.random(n-1),np.finfo(float).tiny))<
                              loga-np.logaddexp(loga,np.log(np.arange(1,n)))))
            out[k]+=rng.binomial(m,float(np.exp(logb-loga)))
    return out

def _slices(z,r,logbeta,rows,logdur,rng):
    n=len(z);u=np.log(np.maximum(rng.random(n),np.finfo(float).tiny))
    u[0]+=logbeta[z[0]]
    if r is None:u[1:]+=rows[z[:-1],z[1:]]
    else:
        u[0]+=logdur[z[0],r[0]]
        jump_rows=_nojump_self(rows)
        for t in range(1,n):
            if r[t-1]==0:u[t]+=jump_rows[z[t-1],z[t]]+logdur[z[t],r[t]]
    return u

def slice_temporal(x,sticky=0.,duration_max=None,duration_prior=1.,alpha=5.,gamma=1.,
                   sweeps=20,seed=42,m0=0.,kappa0=1.,a0=2.,b0=1.,
                   max_states=128,max_samples=4096,max_dimension=128,
                   max_auxiliary=1000000,max_work_bytes=268435456):
    x=np.asarray(x,float)
    vals=np.array([sticky,duration_prior,alpha,gamma,m0,kappa0,a0,b0],float)
    if (x.ndim!=2 or not 1<=len(x)<=max_samples or not 1<=x.shape[1]<=max_dimension
        or not np.isfinite(x).all() or not np.isfinite(vals).all() or min(alpha,gamma,kappa0,a0,b0,duration_prior)<=0
        or sticky<0 or sweeps<1 or max_states<1 or max_auxiliary<1 or max_work_bytes<1024):
        raise ValueError("Invalid slice temporal parameters")
    if duration_max is not None and (not isinstance(duration_max,int) or not 1<=duration_max<=128 or sticky!=0):
        raise ValueError("HSMM requires finite duration support and no sticky self transitions")
    n,d=x.shape;rng=np.random.default_rng(seed)
    if duration_max is None:z=np.zeros(n,int);r=None
    else:
        # Initialize a feasible latent path, including the full right-censored duration.
        z=(np.arange(n)//duration_max)%2;r=duration_max-1-np.arange(n)%duration_max
    K=int(z.max())+1
    if K>max_states:raise MemoryError("Initial path exceeds state cap")
    logbeta=np.log(np.full(K+1,1/(K+1)))
    rows=_transition_rows(logbeta,np.zeros((K,K),int),alpha,sticky,rng)
    trace=[];logdur=None;mu=None;var=None
    for sweep in range(sweeps):
        occupied=np.unique(z);oldK=len(logbeta)-1
        mapping={int(a):i for i,a in enumerate(occupied)}
        zz=np.array([mapping[int(j)] for j in z],int);K=len(occupied)
        counts=np.zeros((K,K),int)
        if r is None:np.add.at(counts,(zz[:-1],zz[1:]),1)
        else:
            exits=np.flatnonzero(r[:-1]==0)
            np.add.at(counts,(zz[exits],zz[exits+1]),1)
            for j,old in enumerate(occupied):
                count=int(counts[j].sum())
                if count:
                    p=float(np.exp(logsumexp(np.delete(rows[old],old))))
                    if p<1e-12:raise MemoryError("Rejected self-transition augmentation exceeds numerical range")
                    extra=int(rng.negative_binomial(count,min(p,1.)))
                    if extra>max_auxiliary:raise MemoryError("HSMM auxiliary self-transition cap")
                    counts[j,j]+=extra
        # Compress unused atoms into the uninstantiated residual before
        # drawing the global CRF posterior on occupied atoms.
        remainder=[i for i in range(oldK+1) if i not in mapping]
        compact=np.r_[logbeta[occupied],logsumexp(logbeta[remainder])]
        table=_tables(counts,compact,alpha,sticky,rng,max_auxiliary)
        table[zz[0]]+=1
        logbeta=log_dirichlet(np.r_[table.astype(float),gamma],rng)
        rows=_transition_rows(logbeta,counts,alpha,sticky,rng)
        z=zz;mus=[];vars=[]
        for j in range(K):
            a,b=_emission(x[z==j],d,rng,m0,kappa0,a0,b0);mus.append(a);vars.append(b)
        if r is not None:
            D=duration_max;dc=np.full((K,D),duration_prior)
            starts=np.r_[0,np.flatnonzero(r[:-1]==0)+1]
            np.add.at(dc,(z[starts],r[starts]),1)
            logdur=np.stack([log_dirichlet(a,rng) for a in dc])
        u=_slices(z,r,logbeta,rows,logdur,rng);minimum=float(u.min())
        def tail_bound():
            used=rows if r is None else _nojump_self(rows)
            return max(float(logbeta[-1]),float(used[:,-1].max()))
        while tail_bound()>=minimum:
            if K>=max_states:raise MemoryError("Slice expansion exceeded state cap; no silent truncation")
            if 8*((K+1)*(K+2)*4+len(x)*(K+1)*(duration_max or 1))>max_work_bytes:
                raise MemoryError("Slice expansion workspace cap")
            split=log_dirichlet(np.array([1.,gamma]),rng)+logbeta[-1]
            logbeta=np.r_[logbeta[:-1],split]
            # Each existing transition row splits its residual mass with
            # the conditional Beta distribution on the newly exposed atom.
            a=alpha*np.exp(split)
            children=np.stack([log_dirichlet(a,rng)+row[-1] for row in rows])
            rows=np.column_stack([rows[:,:-1],children])
            base=alpha*np.exp(logbeta);base[K]+=sticky
            rows=np.vstack([rows,log_dirichlet(base,rng)])
            a,b=_emission(np.empty((0,d)),d,rng,m0,kappa0,a0,b0);mus.append(a);vars.append(b)
            if r is not None:logdur=np.vstack([logdur,log_dirichlet(np.full(duration_max,duration_prior),rng)])
            K+=1
        mu=np.stack(mus);var=np.stack(vars)
        if 8*len(x)*K*d*4>max_work_bytes:raise MemoryError("Emission matrix workspace cap")
        L=-.5*(np.log(2*np.pi*var)[None,:,:]+(x[:,None,:]-mu[None,:,:])**2/var[None,:,:]).sum(2)
        T=rows if r is None else _nojump_self(rows)
        z,r=beam_ffbs(L,T[:,:-1],logbeta[:-1],u,rng,logdur,max_work_bytes)
        trace.append({"sweep":sweep,"instantiated":int(K),"occupied":int(len(np.unique(z))),
                      "minimum_log_slice":minimum,"log_residual_bound":tail_bound()})
    return {"labels":z,"remaining":None if r is None else r+1,"log_global_weights":logbeta,
            "log_transition":rows,"log_durations":logdur,"means":mu,"variances":var,"trace":trace}

def hdp_hmm(x,**params):return slice_temporal(x,sticky=0.,duration_max=None,**params)["labels"]
def sticky_hdp_hmm(x,sticky=5.,**params):return slice_temporal(x,sticky=sticky,duration_max=None,**params)["labels"]
def infinite_hsmm(x,duration_max=16,**params):return slice_temporal(x,sticky=0.,duration_max=duration_max,**params)["labels"]
