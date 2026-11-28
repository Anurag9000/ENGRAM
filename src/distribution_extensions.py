"""Additional finite distribution discrepancies and paired estimators.

Functions declare estimator conventions. Classifier-based scores, regularized
IPMs and finite nonlinear projections are not asserted to be metrics.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance
from .utils import vector
from .divergences import empirical

def alpha_beta(a,b,alpha=1.,beta=1.):
    a,b=vector(a),vector(b)
    if a.shape!=b.shape or np.any(a<=0) or np.any(b<=0) or min(alpha,beta)<=0:
        raise ValueError("Positive aligned vectors and alpha,beta>0 required")
    p=alpha+beta
    v=np.sum((alpha*a**p+beta*b**p)/p-a**alpha*b**beta)/(alpha*beta)
    return float(max(0.,v))

def anderson_darling(a,b):
    """Pooled empirical tail-weighted integrated squared CDF discrepancy."""
    a,b=np.sort(vector(a)),np.sort(vector(b))
    grid,count=np.unique(np.r_[a,b],return_counts=True)
    h=np.cumsum(count)/(len(a)+len(b))
    f=np.searchsorted(a,grid,side="right")/len(a)
    g=np.searchsorted(b,grid,side="right")/len(b)
    keep=(h>0)&(h<1)
    return float(np.sum((count[keep]/(len(a)+len(b)))*(f[keep]-g[keep])**2/(h[keep]*(1-h[keep]))))

def prokhorov(a,b,tol=1e-5,max_pairs=16384):
    """Empirical Prokhorov distance via Strassen partial-coupling feasibility."""
    a,b=empirical(a,b);n,m=len(a),len(b)
    if n*m>max_pairs or not 0<tol<1:raise ValueError("Invalid finite coupling cap/tolerance")
    d=cdist(a,b)
    def feasible(e):
        i,j=np.where(d<=e)
        if not len(i):return e>=1
        k=np.arange(len(i));A=sparse.coo_matrix((np.ones(2*len(k)),(np.r_[i,n+j],np.r_[k,k])),shape=(n+m,len(k))).tocsr()
        fit=linprog(-np.ones(len(k)),A_ub=A,b_ub=np.r_[np.full(n,1/n),np.full(m,1/m)],bounds=(0,None),method="highs")
        if not fit.success:raise RuntimeError("Partial coupling optimization failed")
        return -fit.fun>=1-e-1e-10
    if feasible(0.):return 0.
    lo,hi=0.,1.
    while hi-lo>tol:
        mid=(lo+hi)/2
        if feasible(mid):hi=mid
        else:lo=mid
    return hi

def dudley(a,b,max_points=128):
    """Finite bounded-Lipschitz dual with norm ||f||inf+Lip(f)<=1."""
    a,b=empirical(a,b);x=np.r_[a,b];n=len(x)
    if n>max_points:raise ValueError("Dudley LP cap")
    D=cdist(x,x)
    rows=[];cols=[];values=[];rhs=[]
    def constraint(terms,bound=0.):
        k=len(rhs)
        for j,v in terms:rows.append(k);cols.append(j);values.append(v)
        rhs.append(bound)
    for i in range(n):
        constraint([(i,1),(n,-1)]);constraint([(i,-1),(n,-1)])
        for j in range(i):
            constraint([(i,1),(j,-1),(n+1,-D[i,j])])
            constraint([(i,-1),(j,1),(n+1,-D[i,j])])
    constraint([(n,1),(n+1,1)],1.)
    A=sparse.coo_matrix((values,(rows,cols)),shape=(len(rhs),n+2)).tocsr()
    c=np.r_[np.full(len(a),-1/len(a)),np.full(len(b),1/len(b)),0.,0.]
    fit=linprog(c,A_ub=A,b_ub=rhs,bounds=[(None,None)]*n+[(0,1),(0,1)],method="highs")
    if not fit.success:raise RuntimeError("Dudley LP failed")
    return float(max(0.,-fit.fun))

def generalized_sliced_wasserstein(a,b,projections=64,seed=42,anchor_scale=1.):
    """Finite circular slices x -> ||x-c|| with fixed random anchors."""
    a,b=empirical(a,b)
    if projections<1 or anchor_scale<=0:raise ValueError("Invalid circular slices")
    anchors=np.random.default_rng(seed).normal(scale=anchor_scale,size=(projections,a.shape[1]))
    return float(np.mean([wasserstein_distance(np.linalg.norm(a-c,axis=1),np.linalg.norm(b-c,axis=1)) for c in anchors]))

def _rff(a,b,features,gamma,seed):
    a,b=empirical(a,b)
    if not 1<=features<=512 or gamma<=0:raise ValueError("Invalid random feature space")
    rng=np.random.default_rng(seed);w=rng.normal(scale=np.sqrt(2*gamma),size=(a.shape[1],features));phase=rng.uniform(0,2*np.pi,features)
    return a,b,w,phase,np.sqrt(2/features)

def fisher_ipm(a,b,features=32,gamma=1.,regularization=1e-5,seed=42):
    """Finite RFF Fisher IPM under pooled uncentered second-moment constraint."""
    a,b,w,p,c=_rff(a,b,features,gamma,seed)
    u=c*np.cos(a@w+p);v=c*np.cos(b@w+p);delta=u.mean(0)-v.mean(0)
    M=.5*(u.T@u/len(u)+v.T@v/len(v))+regularization*np.eye(features)
    if regularization<=0:raise ValueError("Positive ridge")
    return float(np.sqrt(max(0.,delta@np.linalg.solve(M,delta))))

def sobolev_ipm(a,b,features=32,gamma=1.,regularization=1e-5,seed=42):
    """Finite RFF Sobolev IPM with pooled gradient-energy constraint."""
    a,b,w,p,c=_rff(a,b,features,gamma,seed)
    if regularization<=0:raise ValueError("Positive ridge")
    ta=a@w+p;tb=b@w+p
    delta=c*(np.cos(ta).mean(0)-np.cos(tb).mean(0))
    u=c*np.sin(ta);v=c*np.sin(tb)
    M=.5*(u.T@u/len(u)+v.T@v/len(v))*(w.T@w)+regularization*np.eye(features)
    return float(np.sqrt(max(0.,delta@np.linalg.solve(M,delta))))

def classifier_two_sample(a,b,seed=42,test_fraction=.4,regularization=1.):
    """Held-out balanced accuracy separation from a logistic source discriminator."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    a,b=empirical(a,b)
    if min(len(a),len(b))<4 or not 0<test_fraction<1 or regularization<=0:raise ValueError("Insufficient two-sample support")
    # Independent per-source seeded splits; the labels identify sample source,
    # not semantic classes. Reversal uses the same random seed per source.
    def split(x):
        q=np.random.default_rng(seed).permutation(len(x));n=min(len(x)-1,max(1,int(len(x)*test_fraction)))
        return x[q[n:]],x[q[:n]]
    at,av=split(a);bt,bv=split(b)
    x=np.r_[at,bt];y=np.r_[np.zeros(len(at)),np.ones(len(bt))]
    fit=LogisticRegression(C=regularization,class_weight="balanced",random_state=seed,max_iter=500).fit(x,y)
    acc=balanced_accuracy_score(np.r_[np.zeros(len(av)),np.ones(len(bv))],fit.predict(np.r_[av,bv]))
    return float(abs(2*acc-1))

def density_ratio(a,b,bandwidth=1.,regularization=1e-3,max_centers=64,seed=42):
    """Nonnegative least-squares density-ratio fit p/q (uLSIF-style)."""
    from scipy.optimize import nnls
    a,b=empirical(a,b)
    if min(bandwidth,regularization)<=0 or max_centers<1:raise ValueError("Invalid density-ratio fit")
    centers=a[np.random.default_rng(seed).choice(len(a),min(max_centers,len(a)),replace=False)]
    def phi(x):return np.exp(-cdist(x,centers,"sqeuclidean")/(2*bandwidth**2))
    u,v=phi(a),phi(b);H=v.T@v/len(v)+regularization*np.eye(len(centers));h=u.mean(0)
    L=np.linalg.cholesky(H)
    weights=nnls(L.T,np.linalg.solve(L,h))[0]
    return {"centers":centers,"weights":weights,"bandwidth":bandwidth}

def density_ratio_pearson(a,b,bandwidth=1.,regularization=1e-3,max_centers=64,seed=42):
    """In-sample regularized uLSIF plug-in Pearson divergence; directional."""
    a,b=empirical(a,b)
    p=density_ratio(a,b,bandwidth,regularization,max_centers,seed)
    r=np.exp(-cdist(b,p["centers"],"sqeuclidean")/(2*bandwidth**2))@p["weights"]
    return float(.5*np.mean((r-1)**2))

def conditional_density(x,condition,query,condition_query,bandwidth=1.,condition_bandwidth=1.):
    """Gaussian product-kernel conditional density at fixed paired queries."""
    x=np.asarray(x,float);c=np.asarray(condition,float)
    if x.ndim!=2 or c.ndim!=2 or len(x)!=len(c) or not len(x) or min(bandwidth,condition_bandwidth)<=0:
        raise ValueError("Invalid paired conditional density")
    q=np.atleast_2d(query);cq=np.atleast_2d(condition_query)
    if len(q)!=len(cq) or q.shape[1]!=x.shape[1] or cq.shape[1]!=c.shape[1]:raise ValueError("Fixed query dimensions")
    lx=-cdist(q,x,"sqeuclidean")/(2*bandwidth**2)-x.shape[1]*np.log(np.sqrt(2*np.pi)*bandwidth)
    lc=-cdist(cq,c,"sqeuclidean")/(2*condition_bandwidth**2)
    return np.exp(logsumexp(lx+lc,axis=1)-logsumexp(lc,axis=1))

def rank_biased_overlap(a,b,p=.9):
    """One minus finite extrapolated RBO for unique equally long ranked IDs."""
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or len(set(a))!=len(a) or len(set(b))!=len(b) or not 0<p<1:
        raise ValueError("Unique equally long rankings and p in (0,1)")
    A=set();B=set();overlaps=[]
    for i,(x,y) in enumerate(zip(a,b),1):
        A.add(x);B.add(y);overlaps.append(len(A&B)/i)
    value=(1-p)*sum(v*p**i for i,v in enumerate(overlaps))+overlaps[-1]*p**len(a)
    return float(np.clip(1-value,0,1))

def hazard_distance(a,b,edges,smoothing=.5):
    """L2 difference of smoothed empirical discrete hazards on fixed bins."""
    a,b=vector(a),vector(b);e=vector(edges)
    if len(e)<2 or np.any(np.diff(e)<=0) or smoothing<=0:raise ValueError("Invalid hazard bins")
    def hazard(x):
        risk=np.array([(x>=t).sum() for t in e[:-1]])
        event=np.array([((x>=l)&(x<r)).sum() for l,r in zip(e[:-1],e[1:])])
        return (event+smoothing)/(risk+2*smoothing)
    return float(np.linalg.norm(hazard(a)-hazard(b)))
