"""Additional numerical operators. Axes are explicit; invalid estimates raise."""
import numpy as np
from scipy import stats, special, signal, linalg
from .utils import vector
from .statistics import entropy

def describe(x,stat,axis=None,**p):
    x=np.asarray(x,dtype=float)
    if not x.size or not np.isfinite(x).all(): raise ValueError("Invalid sample")
    if stat=="mean": return np.mean(x,axis=axis)
    if stat=="median": return np.median(x,axis=axis)
    if stat=="std": return np.std(x,axis=axis,ddof=p.get("ddof",0))
    if stat=="variance": return np.var(x,axis=axis,ddof=p.get("ddof",0))
    if stat=="range": return np.ptp(x,axis=axis)
    if stat=="iqr": return stats.iqr(x,axis=axis)
    if stat=="mad": return stats.median_abs_deviation(x,axis=axis)
    if stat=="rms": return np.sqrt(np.mean(x*x,axis=axis))
    if stat=="minimum": return np.min(x,axis=axis)
    if stat=="maximum": return np.max(x,axis=axis)
    if stat=="quantile": return np.quantile(x,p.get("q",.5),axis=axis)
    if stat=="skewness": return stats.skew(x,axis=axis,bias=False)
    if stat=="kurtosis": return stats.kurtosis(x,axis=axis,bias=False,fisher=True)
    if stat=="central_moment": return stats.moment(x,moment=p.get("order",2),axis=axis)
    if stat=="raw_moment": return np.mean(x**p.get("order",2),axis=axis)
    if stat=="absolute_moment": return np.mean(np.abs(x)**p.get("order",2),axis=axis)
    if stat=="trimmed_mean": return stats.trim_mean(x,p.get("proportion",.1),axis=axis)
    if stat=="winsorized_mean":
        q=p.get("proportion",.1)
        lo=np.quantile(x,q,axis=axis,keepdims=True); hi=np.quantile(x,1-q,axis=axis,keepdims=True)
        return np.mean(np.clip(x,lo,hi),axis=axis)
    if stat in ("geometric_mean","harmonic_mean"):
        if np.any(x<=0): raise ValueError("Positive domain")
        return (stats.gmean if stat=="geometric_mean" else stats.hmean)(x,axis=axis)
    if stat=="zero_fraction": return np.mean(np.abs(x)<=p.get("tolerance",0),axis=axis)
    if stat=="positive_fraction": return np.mean(x>0,axis=axis)
    if stat=="exceedance": return np.mean(x>p["threshold"],axis=axis)
    if stat=="mean_abs_deviation":
        return np.mean(np.abs(x-x.mean(axis=axis,keepdims=True)),axis=axis)
    if stat=="coefficient_of_variation":
        mean=np.mean(x,axis=axis)
        if np.any(mean<=0) or np.any(x<0): raise ValueError("Positive scale required")
        return np.std(x,axis=axis)/mean
    raise ValueError("Unknown descriptive statistic "+stat)

DESCRIPTIVE=("mean","median","std","variance","range","iqr","mad","rms","minimum","maximum",
 "quantile","skewness","kurtosis","central_moment","raw_moment","absolute_moment","trimmed_mean",
 "winsorized_mean","geometric_mean","harmonic_mean","zero_fraction","positive_fraction","exceedance",
 "mean_abs_deviation","coefficient_of_variation")

def gini(x):
    x=np.sort(vector(x))
    if np.any(x<0) or x.sum()<=0: raise ValueError("Gini requires nonnegative positive mass")
    n=len(x)
    return float(2*np.dot(np.arange(1,n+1),x)/(n*x.sum())-(n+1)/n)

def hoyer(x):
    x=vector(x)
    if len(x)<2 or not np.linalg.norm(x)>0: raise ValueError("Nonzero d>1 required")
    return float((np.sqrt(len(x))-np.linalg.norm(x,1)/np.linalg.norm(x))/(np.sqrt(len(x))-1))

def topk_energy(x,k=5):
    x=vector(x)**2
    if not x.sum()>0 or k<1: raise ValueError("Nonzero energy and k>=1 required")
    return float(np.sort(x)[-k:].sum()/x.sum())

def expected_shortfall(x,alpha=.05):
    """Empirical upper expected shortfall; fractional final order statistic."""
    x=np.sort(vector(x))[::-1]
    if not 0<alpha<=1: raise ValueError("alpha must be in (0,1]")
    mass=alpha*len(x); n=int(np.floor(mass))
    return float((x[:n].sum()+((mass-n)*x[n] if n<len(x) else 0))/mass)

def renyi_entropy(p,alpha=2.):
    p=vector(p)
    if np.any(p<0) or not np.isclose(p.sum(),1) or alpha<=0: raise ValueError("Invalid probability/order")
    if alpha==1: return entropy(p)
    return float(np.log(np.sum(p**alpha))/(1-alpha))

def tsallis_entropy(p,q=2.):
    p=vector(p)
    if np.any(p<0) or not np.isclose(p.sum(),1) or q<=0: raise ValueError("Invalid probability/order")
    if q==1: return entropy(p)
    return float((1-np.sum(p**q))/(q-1))

def discrete_entropy(x):
    x=np.asarray(x)
    if x.ndim not in (1,2) or not len(x): raise ValueError("Nonempty discrete observations")
    _,counts=np.unique(x,axis=0,return_counts=True)
    return entropy(counts/counts.sum())

def total_correlation(x):
    x=np.asarray(x)
    if x.ndim!=2 or not len(x): raise ValueError("Rows of discrete variables required")
    return float(sum(discrete_entropy(x[:,i]) for i in range(x.shape[1]))-discrete_entropy(x))

def dual_total_correlation(x):
    x=np.asarray(x)
    if x.ndim!=2 or not len(x) or x.shape[1]<2: raise ValueError("At least two variables required")
    h=discrete_entropy(x)
    return float(sum(discrete_entropy(np.delete(x,i,axis=1)) for i in range(x.shape[1]))-(x.shape[1]-1)*h)

def o_information(x):
    return total_correlation(x)-dual_total_correlation(x)

def s_information(x):
    return total_correlation(x)+dual_total_correlation(x)

def mutual_information_discrete(x,y):
    x,y=vector(x),vector(y)
    if len(x)!=len(y): raise ValueError("Paired rows required")
    return float(discrete_entropy(x)+discrete_entropy(y)-discrete_entropy(np.column_stack((x,y))))

def conditional_mi_discrete(x,y,z):
    x,y,z=vector(x),vector(y),vector(z)
    if not len(x)==len(y)==len(z): raise ValueError("Paired rows required")
    return float(discrete_entropy(np.c_[x,z])+discrete_entropy(np.c_[y,z])-
                 discrete_entropy(z)-discrete_entropy(np.c_[x,y,z]))

def matrix_summary(x,stat):
    x=np.asarray(x,float)
    if x.ndim!=2 or not x.size or not np.isfinite(x).all(): raise ValueError("Matrix required")
    if stat=="frobenius": return float(np.linalg.norm(x))
    if stat=="spectral": return float(np.linalg.norm(x,2))
    if stat=="nuclear": return float(np.linalg.norm(x,"nuc"))
    if stat=="rank": return int(np.linalg.matrix_rank(x))
    if stat=="singular_values": return np.linalg.svd(x,compute_uv=False)
    if stat in ("stable_rank","participation_ratio"):
        s=np.linalg.svd(x,compute_uv=False)
        if s.max()==0: raise ValueError("Zero matrix")
        if stat=="stable_rank": return float((s@s)/s.max()**2)
        return float((s@s)**2/np.sum(s**4))
    if stat=="condition":
        c=np.linalg.cond(x)
        if not np.isfinite(c): raise ValueError("Singular matrix")
        return float(c)
    if stat in ("trace","logdet","eigenvalues","offdiag_energy"):
        if x.shape[0]!=x.shape[1]: raise ValueError("Square matrix required")
        if stat=="trace": return float(np.trace(x))
        if stat=="offdiag_energy": return float(np.linalg.norm(x-np.diag(np.diag(x)))**2)
        if stat=="logdet":
            sign,val=np.linalg.slogdet(x)
            if sign<=0: raise ValueError("Positive determinant required")
            return float(val)
        if not np.allclose(x,x.T): raise ValueError("Symmetric matrix required")
        return np.linalg.eigvalsh(x)
    raise ValueError("Unknown matrix summary")

MATRIX_STATS=("frobenius","spectral","nuclear","rank","singular_values","stable_rank",
 "participation_ratio","condition","trace","logdet","eigenvalues","offdiag_energy")

def autocorrelation(x,lag=1):
    x=vector(x)
    if not 0<lag<len(x): raise ValueError("Invalid lag")
    x=x-x.mean()
    if x@x<=0: raise ValueError("Constant series")
    return float(x[:-lag]@x[lag:]/(x@x))

def periodogram(x,fs=1.):
    x=vector(x)
    if len(x)<2 or fs<=0: raise ValueError("Invalid time series")
    return signal.periodogram(x,fs=fs)

def permutation_entropy(x,order=3,delay=1):
    x=vector(x)
    if order<2 or delay<1 or len(x)<1+(order-1)*delay: raise ValueError("Insufficient support")
    patterns=np.array([np.argsort(x[i:i+order*delay:delay],kind="stable")
                       for i in range(len(x)-(order-1)*delay)])
    return discrete_entropy(patterns)

def gradient_cancellation(x):
    x=np.asarray(x,float)
    if x.ndim!=2: raise ValueError("Rows are gradients")
    denom=np.linalg.norm(x,axis=1).sum()
    if denom==0: raise ValueError("All gradients zero")
    return float(1-np.linalg.norm(x.sum(0))/denom)

def gradient_conflict(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<2: raise ValueError("At least two gradients")
    g=x@x.T
    return float(np.mean(g[np.triu_indices(len(x),1)]<0))

def empirical_copula(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<2: raise ValueError("Sample matrix required")
    return stats.rankdata(x,axis=0)/(len(x)+1)

def characteristic(x,frequencies):
    x=vector(x); f=vector(frequencies)
    return np.exp(1j*np.outer(f,x)).mean(axis=1)

def cross_moment(a,b,order_a=1,order_b=1):
    a,b=vector(a),vector(b)
    if len(a)!=len(b): raise ValueError("Paired samples required")
    return float(np.mean((a-a.mean())**order_a*(b-b.mean())**order_b))

def hsic(a,b,gamma_a=1.,gamma_b=1.):
    from scipy.spatial.distance import cdist
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2 or min(gamma_a,gamma_b)<=0:
        raise ValueError("Aligned matrices required")
    k=np.exp(-gamma_a*cdist(a,a,"sqeuclidean"))
    l=np.exp(-gamma_b*cdist(b,b,"sqeuclidean"))
    k=k-k.mean(0)-k.mean(1)[:,None]+k.mean()
    l=l-l.mean(0)-l.mean(1)[:,None]+l.mean()
    return float(np.sum(k*l)/(len(a)-1)**2)

def correlation(a,b,method="pearson"):
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or len(a)<2 or np.std(a)==0 or np.std(b)==0:
        raise ValueError("Nonconstant paired samples required")
    return float({"pearson":stats.pearsonr,"spearman":stats.spearmanr,"kendall":stats.kendalltau}[method](a,b).statistic)
