"""Finite-sample statistical signatures. No fitting to future stream samples."""
import numpy as np
from scipy import stats, special, spatial, signal
from .utils import vector
from .advanced_statistics import continuous_mi

def matrix(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all():raise ValueError("Finite sample matrix required")
    return a

def paired(*xs):
    a=[np.asarray(x,float).reshape(len(x),-1) for x in xs]
    if len({len(x) for x in a})!=1 or len(a[0])<2 or any(not np.isfinite(x).all() for x in a):
        raise ValueError("Aligned finite rows required")
    return a

def biweight_midvariance(x,c=9.):
    x=vector(x);m=np.median(x);mad=np.median(abs(x-m))
    if c<=0:raise ValueError("Positive tuning constant")
    if mad==0:return 0.
    u=(x-m)/(c*mad);keep=abs(u)<1;u=u[keep];z=x[keep]-m
    denom=np.sum((1-u*u)*(1-5*u*u))**2
    if denom<=0:raise ValueError("Degenerate biweight denominator")
    return float(len(x)*np.sum(z*z*(1-u*u)**4)/denom)

def factorial_moment(x,order=2):
    x=vector(x)
    if order<0 or int(order)!=order or np.any(x<0) or np.any(x!=np.floor(x)):raise ValueError("Nonnegative integer observations and order")
    v=np.ones_like(x)
    for j in range(order):v*=x-j
    return float(v.mean())

def gev(x):
    x=vector(x)
    if len(x)<10 or x.std()==0:raise ValueError("Insufficient nonconstant block maxima")
    return np.array(stats.genextreme.fit(x))

def gpd(x,threshold):
    x=vector(x);ex=x[x>threshold]-threshold
    if len(ex)<10 or ex.std()==0:raise ValueError("Insufficient exceedances")
    shape,_,scale=stats.genpareto.fit(ex,floc=0)
    return np.array([shape,scale])

def extremal_index(x,threshold,run=1):
    """Runs estimator: clusters of exceedances / number of exceedances."""
    idx=np.flatnonzero(vector(x)>threshold)
    if run<1 or not len(idx):raise ValueError("No exceedances or invalid run")
    return float((1+np.sum(np.diff(idx)>run))/len(idx))

def tail_dependence(a,b,q=.95):
    a,b=paired(a,b)
    if a.shape[1]!=1 or b.shape[1]!=1 or not .5<q<1:raise ValueError("Paired scalar observations")
    a,b=a[:,0],b[:,0];u=a>np.quantile(a,q);v=b>np.quantile(b,q)
    if not u.any():raise ValueError("No upper-tail observations")
    return float((u&v).sum()/u.sum())

def conditional_entropy(a,b):
    from .extended_statistics import discrete_entropy
    a,b=paired(a,b)
    return float(discrete_entropy(np.c_[a,b])-discrete_entropy(b))

def continuous_cmi(a,b,c,k=3):
    """Frenzel-Pompe kNN CMI, max norm, continuous paired samples."""
    a,b,c=paired(a,b,c);n=len(a)
    if not 1<=k<n:raise ValueError("Invalid k")
    z=np.c_[a,b,c];r=spatial.cKDTree(z).query(z,k=k+1,p=np.inf)[0][:,-1]
    if np.any(r<=0):raise ValueError("Tied joint neighborhoods")
    r=np.nextafter(r,0)
    def count(x):return spatial.cKDTree(x).query_ball_point(x,r,p=np.inf,return_length=True)
    return float(special.digamma(k)+np.mean(special.digamma(count(c))-special.digamma(count(np.c_[a,c]))-special.digamma(count(np.c_[b,c]))))

def transfer_entropy(a,b,lag=1):
    """Discrete transfer entropy from a past to b present, one lag each."""
    from .extended_statistics import conditional_mi_discrete
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or not 1<=lag<len(a)-1:raise ValueError("Invalid aligned series")
    return conditional_mi_discrete(a[:-lag],b[lag:],b[:-lag])

def lagged_mi(a,b,lag=1,k=3):
    a,b=paired(a,b)
    if not 0<=lag<len(a)-k:raise ValueError("Invalid lag")
    return continuous_mi(a[:len(a)-lag],b[lag:],k)

def conditional_covariance(x,condition,level):
    x,condition=paired(x,condition)
    if condition.shape[1]!=1:raise ValueError("Discrete scalar condition")
    y=x[condition[:,0]==level]
    return np.atleast_2d(np.cov(matrix(y),rowvar=False))

def conditional_quantile(x,condition,level,q=.5):
    x,c=paired(x,condition)
    if c.shape[1]!=1 or not np.any(c[:,0]==level):raise ValueError("Absent condition")
    return np.quantile(x[c[:,0]==level],q,axis=0)

def co_skewness(a,b):
    a,b=paired(a,b)
    a=a[:,0];b=b[:,0]
    if min(a.std(),b.std())==0:raise ValueError("Constant input")
    return float(np.mean(((a-a.mean())/a.std())**2*((b-b.mean())/b.std())))

def co_kurtosis(a,b):
    a,b=paired(a,b);a=a[:,0];b=b[:,0]
    if min(a.std(),b.std())==0:raise ValueError("Constant input")
    return float(np.mean(((a-a.mean())/a.std())**2*((b-b.mean())/b.std())**2))

def cross_cumulant(a,b,c,d):
    z=[x[:,0]-x[:,0].mean() for x in paired(a,b,c,d)]
    a,b,c,d=z
    return float(np.mean(a*b*c*d)-np.mean(a*b)*np.mean(c*d)-np.mean(a*c)*np.mean(b*d)-np.mean(a*d)*np.mean(b*c))

def cofiring(a,b,threshold=0.):
    a,b=paired(a,b)
    if a.shape!=b.shape:raise ValueError("Aligned units")
    return float(np.mean((a>threshold)&(b>threshold)))

def odds_ratio(a,b,smoothing=.5):
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all() or smoothing<=0:raise ValueError("Binary pairs and positive smoothing")
    n=np.array([np.sum((a==i)&(b==j)) for i in (0,1) for j in (0,1)])+smoothing
    return float(n[0]*n[3]/(n[1]*n[2]))

def svcca(a,b,variance=.99,regularization=1e-6):
    from .advanced_statistics import cca
    a,b=paired(a,b)
    if not 0<variance<=1:raise ValueError("Variance fraction")
    def project(x):
        x=x-x.mean(0);u,s,_=np.linalg.svd(x,full_matrices=False)
        if s@s==0:raise ValueError("Zero variance")
        k=min(len(s),np.searchsorted(np.cumsum(s*s)/(s@s),variance)+1)
        return u[:,:k]*s[:k]
    return cca(project(a),project(b),regularization)

def robust_covariance(x,seed=42):
    from sklearn.covariance import MinCovDet
    return MinCovDet(random_state=seed).fit(matrix(x)).covariance_

def sparse_precision(x,alpha=.1):
    from sklearn.covariance import GraphicalLasso
    if alpha<=0:raise ValueError("Positive penalty")
    return GraphicalLasso(alpha=alpha).fit(matrix(x)).precision_

def local_reachability_density(x,k=5):
    x=matrix(x)
    if not 1<=k<len(x):raise ValueError("Invalid neighbors")
    d=spatial.distance.cdist(x,x);np.fill_diagonal(d,np.inf)
    i=np.argsort(d,axis=1)[:,:k];kd=d[np.arange(len(x)),i[:,-1]]
    r=np.maximum(np.take_along_axis(d,i,1),kd[i]).mean(1)
    if np.any(r<=0):raise ValueError("Zero reachability distance")
    return 1/r

def lofs(x,k=5):
    x=matrix(x);l=local_reachability_density(x,k)
    d=spatial.distance.cdist(x,x);np.fill_diagonal(d,np.inf)
    return l[np.argsort(d,axis=1)[:,:k]].mean(1)/l

def hubness(x,k=5):
    x=matrix(x)
    if not 1<=k<len(x):raise ValueError("Invalid neighbors")
    d=spatial.distance.cdist(x,x);np.fill_diagonal(d,np.inf)
    return np.bincount(np.argsort(d,axis=1)[:,:k].ravel(),minlength=len(x))

def coherence(x):
    a=matrix(x);norm=np.linalg.norm(a,axis=0)
    if len(norm)<2 or np.any(norm==0):raise ValueError("Nonzero columns required")
    g=(a/norm).T@(a/norm);np.fill_diagonal(g,0)
    return float(np.max(abs(g)))

def commutator(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[0]!=a.shape[1]:raise ValueError("Equal square matrices")
    return a@b-b@a

def resolvent(x,shift=1.):
    x=matrix(x)
    if x.shape[0]!=x.shape[1]:raise ValueError("Square matrix")
    return np.linalg.solve(shift*np.eye(len(x))-x,np.eye(len(x)))

def pacf(x,lag=5):
    """OLS partial autocorrelation, intercept included, lag-specific samples."""
    x=vector(x)
    if lag<1 or len(x)<=2*lag+1:raise ValueError("Insufficient observations")
    out=[1.]
    for k in range(1,lag+1):
        z=np.lib.stride_tricks.sliding_window_view(x,k+1)
        a=np.c_[np.ones(len(z)),z[:,:k][:,::-1]]
        out.append(np.linalg.lstsq(a,z[:,-1],rcond=None)[0][-1])
    return np.array(out)

def dfa(x,scales=(4,8,16,32)):
    x=vector(x);y=np.cumsum(x-x.mean());ss=[];f=[]
    for n in scales:
        if n<3 or len(y)//n<2:continue
        z=y[:len(y)//n*n].reshape(-1,n);t=np.arange(n);A=np.c_[np.ones(n),t]
        residual=z-(A@np.linalg.lstsq(A,z.T,rcond=None)[0]).T
        value=np.sqrt(np.mean(residual**2))
        if value>0:ss.append(n);f.append(value)
    if len(ss)<2:raise ValueError("Insufficient scales")
    return float(np.polyfit(np.log(ss),np.log(f),1)[0])

def cross_spectrum(a,b,nperseg=32):
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or not 2<=nperseg<=len(a):raise ValueError("Invalid series/window")
    _,p=signal.csd(a,b,nperseg=nperseg)
    return np.r_[p.real,p.imag]

def phase_locking(a,b):
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or min(a.std(),b.std())==0:raise ValueError("Nonconstant paired series")
    return float(abs(np.exp(1j*(np.angle(signal.hilbert(a))-np.angle(signal.hilbert(b)))).mean()))

def multiscale_entropy(x,scales=(1,2,4),m=2,r=.2):
    from .advanced_statistics import sample_entropy
    x=vector(x);out=[]
    for n in scales:
        if n<1:raise ValueError("Positive scale")
        out.append(sample_entropy(x[:len(x)//n*n].reshape(-1,n).mean(1),m,r))
    return np.array(out)

def lempel_ziv(x):
    """LZ76 exhaustive-history phrase count, finite categorical sequence."""
    x=tuple(vector(x));i=0;c=0
    while i<len(x):
        k=1
        while i+k<=len(x) and any(x[j:j+k]==x[i:i+k] for j in range(i)):
            k+=1
        c+=1;i+=min(k,len(x)-i)
    return float(c)

def weighted_welford(x,weights):
    """Weighted mean and population M2 / mass, batch reference recurrence."""
    x=matrix(x);w=vector(weights)
    if len(w)!=len(x) or np.any(w<0) or w.sum()==0:raise ValueError("Invalid weights")
    m=np.zeros(x.shape[1]);m2=np.zeros_like(m);n=0.
    for a,b in zip(x,w):
        if b==0:continue
        n+=b;d=a-m;m+=b*d/n;m2+=b*d*(a-m)
    return np.r_[m,m2/n]
