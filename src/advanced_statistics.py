"""Finite-sample estimators; explicit sampling axes and estimator conventions."""
import numpy as np
from scipy import stats, special, spatial, linalg
from .utils import vector

def hodges_lehmann(x):
    x=vector(x);i,j=np.triu_indices(len(x))
    return float(np.median((x[i]+x[j])/2))

def huber(x,c=1.345,iterations=100,tol=1e-9):
    x=vector(x)
    if c<=0:raise ValueError("Positive tuning constant required")
    m=np.median(x);s=stats.median_abs_deviation(x,scale="normal")
    if s==0:return float(m)
    for _ in range(iterations):
        r=(x-m)/s;w=np.minimum(1,c/np.maximum(abs(r),1e-300))
        v=np.dot(w,x)/w.sum()
        if abs(v-m)<tol:return float(v)
        m=v
    return float(m)

def qn(x):
    """Asymptotically normalized Qn; no finite-sample correction."""
    x=vector(x);n=len(x)
    if n<2:raise ValueError("n >= 2")
    d=np.abs(x[:,None]-x)[np.triu_indices(n,1)]
    h=n//2+1;k=h*(h-1)//2
    return float(2.219144465985076*np.partition(d,k-1)[k-1])

def sn(x):
    """Asymptotic Sn using low outer median and high inner median."""
    x=vector(x);n=len(x)
    if n<2:raise ValueError("n >= 2")
    d=np.abs(x[:,None]-x)
    inner=np.partition(d,n//2,axis=1)[:,n//2]
    return float(1.1926*np.partition(inner,(n-1)//2)[(n-1)//2])

def standardized_moment(x,order=3):
    x=vector(x);s=x.std()
    if s==0 or order<1:raise ValueError("Nonconstant sample and positive order")
    return float(np.mean(((x-x.mean())/s)**order))

def bowley_skew(x):
    q=np.quantile(vector(x),[.25,.5,.75])
    if q[2]==q[0]:raise ValueError("Zero IQR")
    return float((q[2]+q[0]-2*q[1])/(q[2]-q[0]))

def moors_kurtosis(x):
    q=np.quantile(vector(x),np.arange(1,8)/8)
    if q[5]==q[1]:raise ValueError("Zero IQR")
    return float((q[6]-q[4]+q[2]-q[0])/(q[5]-q[1]))

def quartile_dispersion(x):
    x=vector(x)
    if np.any(x<0):raise ValueError("Nonnegative scale required")
    a,b=np.quantile(x,[.25,.75])
    if a+b==0:raise ValueError("Zero denominator")
    return float((b-a)/(b+a))

def l_moments(x,order=4):
    """Unbiased sample L-moments via probability-weighted moments."""
    import math
    x=np.sort(vector(x));n=len(x)
    if not 1<=order<=n:raise ValueError("Insufficient observations")
    b=[]
    for r in range(order):
        w=np.array([math.comb(k,r)/math.comb(n-1,r) for k in range(n)])
        b.append(np.dot(w,x)/n)
    return np.array([sum((-1)**(r-k)*math.comb(r,k)*math.comb(r+k,k)*b[k] for k in range(r+1)) for r in range(order)])

def cumulants(x,order=4):
    """Plug-in cumulants of the empirical distribution."""
    import math
    x=vector(x)
    if not 1<=order<=8:raise ValueError("Supported orders 1–8")
    mu=x.mean();z=x-mu
    moments=[1.]+[float(np.mean(z**k)) for k in range(1,order+1)]
    c=[0.]
    for n in range(1,order+1):
        c.append(moments[n]-sum(math.comb(n-1,k-1)*c[k]*moments[n-k] for k in range(1,n)))
    c[1]=mu
    return np.array(c[1:])

def hhi(x):
    x=vector(x)
    if np.any(x<0) or x.sum()<=0:raise ValueError("Nonnegative mass required")
    p=x/x.sum();return float(p@p)

def theil(x):
    x=vector(x)
    if np.any(x<0) or x.mean()<=0:raise ValueError("Nonnegative positive mean required")
    r=x/x.mean();return float(np.mean(special.xlogy(r,r)))

def atkinson(x,epsilon=.5):
    x=vector(x)
    if np.any(x<0) or x.mean()<=0 or epsilon<0:raise ValueError("Invalid inequality inputs")
    if epsilon==1 or epsilon>1 and np.any(x==0):
        eq=0. if np.any(x==0) else np.exp(np.mean(np.log(x)))
    else:
        eq=np.mean(x**(1-epsilon))**(1/(1-epsilon))
    return float(1-eq/x.mean())

def hill_tail(x,k=5):
    x=np.sort(vector(x))
    if np.any(x<=0) or not 1<=k<len(x):raise ValueError("Positive samples and 1<=k<n")
    return float(np.mean(np.log(x[-k:]/x[-k-1])))

def pickands_tail(x,k=2):
    x=np.sort(vector(x))[::-1]
    if k<1 or 4*k>len(x):raise ValueError("Insufficient tail support")
    a=x[k-1]-x[2*k-1];b=x[2*k-1]-x[4*k-1]
    if min(a,b)<=0:raise ValueError("Degenerate tail spacings")
    return float(np.log(a/b)/np.log(2))

def differential_entropy(x,k=3):
    """Kozachenko–Leonenko entropy, Euclidean norm; ties invalid."""
    x=np.asarray(x,float)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or not 1<=k<len(x) or not np.isfinite(x).all():raise ValueError("Invalid sample")
    d=x.shape[1];r=spatial.cKDTree(x).query(x,k=k+1)[0][:,-1]
    if np.any(r<=0):raise ValueError("Tied neighborhoods")
    logvol=d/2*np.log(np.pi)-special.gammaln(d/2+1)
    return float(special.digamma(len(x))-special.digamma(k)+logvol+d*np.log(r).mean())

def continuous_mi(a,b,k=3):
    """KSG estimator 1 with max norm; continuous paired samples, no ties."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or not 1<=k<len(a):raise ValueError("Paired samples required")
    z=np.c_[a,b];r=spatial.cKDTree(z).query(z,k=k+1,p=np.inf)[0][:,-1]
    if np.any(r<=0):raise ValueError("Tied neighborhoods")
    r=np.nextafter(r,0)
    na=spatial.cKDTree(a).query_ball_point(a,r,p=np.inf,return_length=True)-1
    nb=spatial.cKDTree(b).query_ball_point(b,r,p=np.inf,return_length=True)-1
    return float(special.digamma(k)+special.digamma(len(a))-np.mean(special.digamma(na+1)+special.digamma(nb+1)))

def distance_correlation(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2:raise ValueError("Paired samples required")
    def center(x):
        d=spatial.distance.cdist(x,x)
        return d-d.mean(0)-d.mean(1)[:,None]+d.mean()
    A,B=center(a),center(b);den=np.sqrt(np.mean(A*A)*np.mean(B*B))
    if den==0:raise ValueError("Constant sample")
    return float(np.sqrt(max(0,np.mean(A*B)/den)))

def partial_correlation(a,b,controls):
    a,b=vector(a),vector(b);z=np.asarray(controls,float)
    if z.ndim==1:z=z[:,None]
    if len(a)!=len(b) or len(a)!=len(z) or len(a)<=z.shape[1]+2:raise ValueError("Insufficient paired observations")
    z=np.c_[np.ones(len(z)),z]
    u=a-z@np.linalg.lstsq(z,a,rcond=None)[0]
    v=b-z@np.linalg.lstsq(z,b,rcond=None)[0]
    if min(np.linalg.norm(u),np.linalg.norm(v))<1e-12:raise ValueError("Degenerate residuals")
    return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)))

def cca(a,b,regularization=1e-6):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2 or regularization<=0:raise ValueError("Paired samples and positive regularizer")
    a=a-a.mean(0);b=b-b.mean(0);n=len(a)-1
    la=linalg.cholesky(a.T@a/n+regularization*np.eye(a.shape[1]),lower=True)
    lb=linalg.cholesky(b.T@b/n+regularization*np.eye(b.shape[1]),lower=True)
    c=linalg.solve_triangular(la,a.T@b/n,lower=True)
    c=linalg.solve_triangular(lb,c.T,lower=True).T
    return np.linalg.svd(c,compute_uv=False)

def dhsic(*samples,gamma=1.):
    """Biased dHSIC V-statistic with equal RBF bandwidth parameter."""
    if len(samples)<2 or gamma<=0:raise ValueError("At least two views")
    kernels=[]
    for x in samples:
        x=np.asarray(x,float)
        if x.ndim==1:x=x[:,None]
        if x.ndim!=2 or len(x)<2:raise ValueError("Sample matrix required")
        kernels.append(np.exp(-gamma*spatial.distance.cdist(x,x,"sqeuclidean")))
    if any(k.shape!=kernels[0].shape for k in kernels):raise ValueError("Aligned samples required")
    return float(max(0,np.prod(kernels,axis=0).mean()+np.prod([k.mean() for k in kernels])-2*np.prod([k.mean(1) for k in kernels],axis=0).mean()))

def sample_entropy(x,m=2,r=.2):
    """Chebyshev matches, excludes self matches; r is absolute tolerance."""
    x=vector(x)
    if m<1 or r<=0 or len(x)<m+3:raise ValueError("Insufficient series")
    a=np.lib.stride_tricks.sliding_window_view(x,m+1)
    b=a[:,:m]
    B=np.sum(spatial.distance.pdist(b,metric="chebyshev")<=r)
    A=np.sum(spatial.distance.pdist(a,metric="chebyshev")<=r)
    if min(A,B)==0:raise ValueError("Insufficient template matches")
    return float(-np.log(A/B))

def approximate_entropy(x,m=2,r=.2):
    x=vector(x)
    if m<1 or r<=0 or len(x)<m+2:raise ValueError("Insufficient series")
    def phi(k):
        a=np.lib.stride_tricks.sliding_window_view(x,k)
        return np.log((spatial.distance.cdist(a,a,"chebyshev")<=r).mean(1)).mean()
    return float(phi(m)-phi(m+1))

def allan_variance(x,scale=1):
    x=vector(x)
    if scale<1 or len(x)//scale<2:raise ValueError("Insufficient blocks")
    a=x[:len(x)//scale*scale].reshape(-1,scale).mean(1)
    return float(np.mean(np.diff(a)**2)/2)

def intrinsic_dimension(x,k=10):
    """Levina–Bickel pooled inverse log-spacing estimate."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 3<=k<len(x):raise ValueError("Insufficient neighbors")
    d=spatial.cKDTree(x).query(x,k=k+1)[0][:,1:]
    if np.any(d<=0):raise ValueError("Ties")
    denom=np.log(d[:,-1,None]/d[:,:-1]).sum()
    if denom<=0:raise ValueError("Degenerate distances")
    return float(len(x)*(k-1)/denom)

def precision_matrix(x,regularization=1e-5):
    from .statistics import covariance
    c=covariance(x)
    if regularization<=0:raise ValueError("Positive regularization")
    return linalg.solve(c+regularization*np.eye(len(c)),np.eye(len(c)),assume_a="pos")

def ledoit_wolf(x):
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(x).covariance_

def signed_curvature_mass(x):
    x=vector(x);s=np.abs(x).sum()
    if s==0:raise ValueError("Zero spectrum")
    return np.array([x[x>0].sum()/s,-x[x<0].sum()/s,np.mean(x==0)])

def spectral_gap(x):
    x=np.sort(vector(x))[::-1]
    if len(x)<2:raise ValueError("Need two eigenvalues")
    return float(x[0]-x[1])

def spectral_moments(x,order=4):
    x=vector(x)
    if order<1:raise ValueError("Positive order")
    return np.array([np.mean(x**i) for i in range(1,order+1)])

def eigenvector_ipr(x):
    x=vector(x);n=x@x
    if n==0:raise ValueError("Zero vector")
    return float(np.sum(x**4)/n**2)
