"""Explicit finite estimators for conditional information and distribution geometry."""
import numpy as np
from scipy import special,spatial,signal
from .utils import vector
from .divergences import empirical,mmd2
from .dependence import paired

def pid_imin(a,b,target):
    """Williams-Beer I_min PID for two discrete sources, natural-log units.

    Returns [redundancy, unique A, unique B, synergy]. Plug-in empirical
    estimator; I_min is a particular redundancy convention, not universal PID.
    All three variables must be observed discrete categories, never truth labels.
    """
    arrays=paired(a,b,target)
    def codes(z):return np.unique(z,axis=0,return_inverse=True)[1]
    x,y,t=map(codes,arrays);n=len(t);nt=np.bincount(t)
    def specific(s):
        tab=np.zeros((len(nt),int(s.max())+1))
        np.add.at(tab,(t,s),1)
        cond=tab/nt[:,None];marg=tab.sum(0)/n
        return special.rel_entr(cond,marg[None,:]).sum(1)
    ia,ib=specific(x),specific(y)
    joint=specific(codes(np.c_[x,y]));w=nt/n
    r=w@np.minimum(ia,ib);u=w@ia-r;v=w@ib-r
    return np.array([r,u,v,w@joint-r-u-v])

def lancaster(a,b,c,gamma=1.):
    """Biased squared RKHS norm of three-variable Lancaster interaction."""
    if gamma<=0:raise ValueError("Positive kernel gamma")
    a,b,c=paired(a,b,c)
    def centered(z):
        k=np.exp(-gamma*spatial.distance.cdist(z,z,"sqeuclidean"))
        return k-k.mean(0)-k.mean(1)[:,None]+k.mean()
    val=float(np.mean(centered(a)*centered(b)*centered(c)))
    if val < -1e-10:raise FloatingPointError("Negative Lancaster norm")
    return max(0.,val)

def conditional_mmd(a,b,condition_column=-1,gamma=1.,min_support=2):
    """Mean of matched categorical-stratum MMD² with pooled support weights.

    A designated observed column contains the discrete condition. Both
    distributions must contain each stratum with sufficient support.
    Does not compare condition marginals or estimate continuous conditional laws.
    """
    a,b=empirical(a,b)
    if a.shape[1]<2 or min_support<1 or gamma<=0:raise ValueError("Need features and discrete condition")
    col=condition_column%a.shape[1]
    x,y=a[:,col],b[:,col]
    if not np.equal(x,np.floor(x)).all() or not np.equal(y,np.floor(y)).all():raise ValueError("Integer-coded conditions required")
    if set(x)!=set(y):raise ValueError("Conditional support mismatch")
    p=np.delete(a,col,axis=1);q=np.delete(b,col,axis=1);value=0.
    for k in np.unique(x):
        u,v=p[x==k],q[y==k]
        if min(len(u),len(v))<min_support:raise ValueError("Insufficient stratum support")
        value+=(len(u)+len(v))/(len(a)+len(b))*mmd2(u,v,gamma=gamma)
    return float(value)

def gaussian_fisher(a,b,regularization=1e-4):
    """Directed Fisher divergence E_P ||score_P-score_Q||² for fitted Gaussians."""
    a,b=empirical(a,b)
    if min(len(a),len(b))<2 or regularization<=0:raise ValueError("Need covariance support")
    d=a.shape[1];ma=a.mean(0);mb=b.mean(0)
    A=np.atleast_2d(np.cov(a,rowvar=False))+regularization*np.eye(d)
    B=np.atleast_2d(np.cov(b,rowvar=False))+regularization*np.eye(d)
    PA=np.linalg.solve(A,np.eye(d));PB=np.linalg.solve(B,np.eye(d))
    diff=PB-PA;bias=PB@(ma-mb)
    return float(max(0.,np.trace(diff@A@diff.T)+bias@bias))

def gaussian_ksd(samples,mean=0.,variance=1.,gamma=1.):
    """Biased RBF KSD² for a specified diagonal Gaussian target."""
    x=np.asarray(samples,float)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all() or gamma<=0:raise ValueError("Invalid samples/kernel")
    var=np.broadcast_to(np.asarray(variance,float),(x.shape[1],))
    mu=np.broadcast_to(np.asarray(mean,float),(x.shape[1],))
    if not np.isfinite(var).all() or np.any(var<=0):raise ValueError("Positive variances")
    s=-(x-mu)/var;delta=x[:,None,:]-x[None,:,:];r=(delta**2).sum(2)
    k=np.exp(-gamma*r)
    cross=2*gamma*np.einsum("ijd,ijd->ij",s[:,None,:]-s[None,:,:],delta)
    value=float(np.mean(k*(s@s.T+cross+2*gamma*x.shape[1]-4*gamma**2*r)))
    if value<-1e-9:raise FloatingPointError("Negative biased KSD")
    return max(0.,value)

def soft_dtw_cost(a,b,gamma=.1,max_cells=1000000):
    """Soft-DTW objective, not necessarily nonnegative."""
    a,b=vector(a),vector(b)
    if gamma<=0 or len(a)*len(b)>max_cells:raise ValueError("Invalid smoothing or alignment budget")
    prev=np.full(len(b)+1,np.inf);prev[0]=0.
    for x in a:
        cur=np.full(len(b)+1,np.inf)
        for j,y in enumerate(b,1):
            cur[j]=(x-y)**2-gamma*special.logsumexp(-np.array([prev[j],cur[j-1],prev[j-1]])/gamma)
        prev=cur
    return float(prev[-1])

def soft_dtw(a,b,gamma=.1,max_cells=1000000):
    """Debiased soft-DTW divergence with squared scalar ground cost."""
    def cost(x,y):return soft_dtw_cost(x,y,gamma,max_cells)
    v=cost(a,b)-.5*(cost(a,a)+cost(b,b))
    if v<-1e-8:raise FloatingPointError("Negative debiased soft-DTW")
    return float(max(0.,v))

def derivative_dtw(a,b):
    """DTW of the standard three-point derivative estimate."""
    from .divergences import dtw
    def derivative(x):
        x=vector(x)
        if len(x)<3:raise ValueError("Need at least three samples")
        return .5*((x[1:-1]-x[:-2])+(x[2:]-x[:-2])/2)
    return dtw(derivative(a),derivative(b))

def cross_spectral_distance(a,b,nperseg=16):
    """L2 distance between PSD signatures (unpaired univariate series)."""
    a,b=vector(a),vector(b)
    if not 2<=nperseg<=min(len(a),len(b)):raise ValueError("Invalid PSD window")
    return float(np.linalg.norm(signal.welch(a,nperseg=nperseg)[1]-signal.welch(b,nperseg=nperseg)[1]))

def euler_curve(diagrams,grid):
    """Alternating Betti counts for a sequence of homology dimensions."""
    from .graph_transport import betti
    if not diagrams:raise ValueError("Need diagrams")
    return sum(((-1)**i)*betti(d,grid) for i,d in enumerate(diagrams))

def recurrence_quantification(x,epsilon=.2,min_line=2,max_rows=2048):
    """Recurrence rate, determinism, laminarity, mean diagonal length.

    Excludes the line of identity. Distances are Euclidean; no embedding fit.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or not 2<=len(x)<=max_rows or min_line<2 or epsilon<=0:raise ValueError("Invalid recurrence parameters")
    r=spatial.distance.cdist(x,x)<=epsilon;np.fill_diagonal(r,False);n=len(r)
    def lengths(z):
        edges=np.diff(np.r_[False,z,False].astype(int))
        return np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    diag=np.concatenate([lengths(r.diagonal(i)) for i in range(-n+1,n) if i])
    vert=np.concatenate([lengths(r[:,i]) for i in range(n)])
    d=diag[diag>=min_line];v=vert[vert>=min_line];mass=r.sum()
    return np.array([mass/(n*(n-1)),d.sum()/mass if mass else 0.,v.sum()/mass if mass else 0.,d.mean() if len(d) else 0.])

def wavelet_energy(x,wavelet="haar",level=2):
    import pywt
    x=vector(x);w=pywt.Wavelet(wavelet)
    if not 1<=level<=pywt.dwt_max_level(len(x),w.dec_len):raise ValueError("Invalid wavelet level")
    return np.array([np.mean(c*c) for c in pywt.wavedec(x,w,level=level)])

def granger_predictability(a,b,lag=2,ridge=1e-6):
    """Log restricted/full residual MSE ratio, a predicts b, descriptive."""
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or lag<1 or len(a)<=3*lag+1 or ridge<=0:raise ValueError("Insufficient aligned history")
    aw=np.lib.stride_tricks.sliding_window_view(a,lag+1)[:,:-1]
    bw=np.lib.stride_tricks.sliding_window_view(b,lag+1)
    y=bw[:,-1];X=bw[:,:-1]
    def mse(z):
        z=np.c_[np.ones(len(z)),z];w=np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]),z.T@y)
        return np.mean((y-z@w)**2)
    return float(np.log((mse(X)+1e-15)/(mse(np.c_[X,aw])+1e-15)))
