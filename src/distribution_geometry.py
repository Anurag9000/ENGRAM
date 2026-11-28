"""Bounded distribution/graph geometry, with explicit estimator conventions."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from scipy.stats import rankdata
from .utils import vector
from .divergences import empirical,mmd2

def wasserstein_barycenter_1d(samples,weights=None,grid_size=128):
    """Equal-mass quantile discretization of the exact 1D W2 barycenter."""
    a=[vector(x) for x in samples]
    if not a or not 2<=grid_size<=65536:raise ValueError("Nonempty distributions and bounded quantile grid")
    w=np.ones(len(a)) if weights is None else vector(weights)
    if len(w)!=len(a) or np.any(w<0) or w.sum()<=0:raise ValueError("Invalid barycenter weights")
    q=(np.arange(grid_size)+.5)/grid_size
    z=np.stack([np.sort(x)[np.minimum(len(x)-1,(q*len(x)).astype(int))] for x in a])
    return w@z/w.sum()

def geodesic_distance(a,b,neighbors=5,max_rows=512):
    """Compare empirical all-pair geodesic-length distributions of kNN graphs.
    This is a shape discrepancy, not an intrinsic pointwise manifold metric.
    Reject disconnected or duplicate point clouds rather than silently clip.
    """
    from scipy.stats import wasserstein_distance
    a,b=empirical(a,b)
    def signature(x):
        n=len(x)
        if not 1<=neighbors<n<=max_rows:raise ValueError("Graph support/cap")
        d=cdist(x,x);np.fill_diagonal(d,np.inf)
        if np.any(d==0):raise ValueError("Duplicate points")
        j=np.argsort(d,axis=1,kind="stable")[:,:neighbors]
        g=np.full_like(d,np.inf);g[np.arange(n)[:,None],j]=d[np.arange(n)[:,None],j]
        np.fill_diagonal(g,0);g=shortest_path(np.minimum(g,g.T),directed=False)
        if not np.isfinite(g).all():raise ValueError("Disconnected graph")
        return g[np.triu_indices(n,1)]
    return float(wasserstein_distance(signature(a),signature(b)))

def diffusion_distance(a,b,gamma=1.,time=1,max_rows=512):
    """W1 between within-cloud diffusion distance distributions.
    Diffusion distances use P^t rows weighted by inverse stationary mass.
    """
    from scipy.stats import wasserstein_distance
    a,b=empirical(a,b)
    if gamma<=0 or time<1 or int(time)!=time:raise ValueError("Invalid diffusion parameters")
    def signature(x):
        n=len(x)
        if not 2<=n<=max_rows:raise ValueError("Diffusion cap")
        K=np.exp(-gamma*cdist(x,x,"sqeuclidean"));d=K.sum(1)
        P=K/d[:,None];pi=d/d.sum()
        z=np.linalg.matrix_power(P,int(time))/np.sqrt(pi)
        return cdist(z,z)[np.triu_indices(n,1)]
    return float(wasserstein_distance(signature(a),signature(b)))

def local_mmd(a,b,anchors,bandwidth=1.,gamma=1.,max_rows=1024):
    """Weighted mean embedding discrepancy localized by fixed RBF anchors.
    Sum of squared MMDs for normalized reweighted distributions. Not a
    universal metric: localization loses relative anchor mass information.
    """
    a,b=empirical(a,b);c=np.asarray(anchors,float)
    if c.ndim!=2 or not 1<=len(c)<=64 or c.shape[1]!=a.shape[1] or not np.isfinite(c).all() or min(bandwidth,gamma)<=0 or max(len(a),len(b))>max_rows:raise ValueError("Invalid local MMD")
    from scipy.special import softmax
    x=softmax(-cdist(a,c,"sqeuclidean")/(2*bandwidth**2),axis=0)
    y=softmax(-cdist(b,c,"sqeuclidean")/(2*bandwidth**2),axis=0)
    A=np.exp(-gamma*cdist(a,a,"sqeuclidean"));B=np.exp(-gamma*cdist(b,b,"sqeuclidean"));C=np.exp(-gamma*cdist(a,b,"sqeuclidean"))
    return float(max(0.,np.mean(np.sum(x*(A@x),axis=0)+np.sum(y*(B@y),axis=0)-2*np.sum(x*(C@y),axis=0))))

def conditional_independence(a,b,c,repeats=199,seed=42,max_rows=1024):
    """Exact-stratum conditional permutation test of linear cross-covariance.
    Valid under exchangeability within fixed discrete strata. Continuous
    conditioning must not be silently binned or treated as exact conditioning.
    """
    a,b,c=map(lambda x:np.asarray(x,float),(a,b,c))
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    if c.ndim!=1 or a.ndim!=2 or b.ndim!=2 or not 2<=len(c)<=max_rows or len(a)!=len(c) or len(b)!=len(c) or not all(np.isfinite(x).all() for x in (a,b,c)) or repeats<1 or repeats>10000 or np.any(c!=np.floor(c)):raise ValueError("Aligned data and integer strata required")
    groups=[np.flatnonzero(c==k) for k in np.unique(c)]
    if min(map(len,groups))<2:raise ValueError("Each stratum needs at least two rows")
    def stat(v):
        return float(sum(len(i)*np.linalg.norm((a[i]-a[i].mean(0)).T@(v[i]-v[i].mean(0))/len(i))**2 for i in groups)/len(a))
    obs=stat(b);rng=np.random.default_rng(seed);count=0
    for _ in range(repeats):
        z=b.copy()
        for i in groups:z[i]=b[rng.permutation(i)]
        count+=stat(z)>=obs-1e-12
    return {"statistic":obs,"pvalue":(count+1)/(repeats+1),"strata":len(groups),"assumption":"Within-stratum exchangeability under conditional independence"}

def gaussian_copula_correlation(x,regularization=.01):
    """Normal-score rank correlation with diagonal shrinkage."""
    from scipy.special import ndtri
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<3 or not np.isfinite(x).all() or not 0<regularization<=1:raise ValueError("Finite rows and positive ridge")
    z=ndtri((rankdata(x,axis=0)-.5)/len(x))
    if np.any(z.std(0)==0):raise ValueError("Constant copula margin")
    c=np.atleast_2d(np.corrcoef(z,rowvar=False))
    return (1-regularization)*c+regularization*np.eye(x.shape[1])

def copula_fusion(p,correlation):
    """Gaussian copula density correction for supplied calibrated marginal CDFs.
    This is log copula density, not a probability or standalone novelty score.
    """
    from scipy.special import ndtri
    p=vector(p);C=np.asarray(correlation,float)
    if np.any((p<=0)|(p>=1)) or C.shape!=(len(p),len(p)) or not np.isfinite(C).all() or not np.allclose(C,C.T) or not np.allclose(np.diag(C),1):raise ValueError("Interior marginal probabilities and correlation matrix")
    L=np.linalg.cholesky(C);z=ndtri(p);u=np.linalg.solve(L,z)
    return float(-np.log(np.diag(L)).sum()-.5*(u@u-z@z))

def bayesian_averaging(log_likelihoods,log_weights):
    """Log predictive density of an explicit finite probabilistic model mixture."""
    from scipy.special import logsumexp
    p=vector(log_likelihoods);w=vector(log_weights)
    if p.shape!=w.shape:raise ValueError("One log weight per model")
    return float(logsumexp(p+w)-logsumexp(w))
