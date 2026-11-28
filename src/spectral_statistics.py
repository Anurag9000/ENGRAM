"""Bounded nonlinear and higher-order spectral statistics.

Spectral operators use complete, nonoverlapping, demeaned segments, with
explicit FFT bin tuples. These are finite descriptive estimates, not
hypothesis-test p-values or population polyspectra.
"""
import numpy as np
from scipy.spatial.distance import cdist
from .utils import vector

def fuzzy_entropy(x,embedding=2,r=.2,power=2.,max_rows=2048):
    x=vector(x)
    if embedding<1 or r<=0 or power<=0 or len(x)>max_rows or len(x)<embedding+3:
        raise ValueError("Invalid fuzzy entropy support")
    scale=x.std()
    if scale==0:return 0.
    def log_similarity(m):
        from scipy.special import logsumexp
        a=np.lib.stride_tricks.sliding_window_view(x,m)
        a=a-a.mean(1,keepdims=True)
        d=cdist(a,a,"chebyshev")/scale
        z=-(d/r)**power
        np.fill_diagonal(z,-np.inf)
        return logsumexp(z)-np.log(len(a)*(len(a)-1))
    return float(log_similarity(embedding)-log_similarity(embedding+1))

def _fft(x,segment):
    x=vector(x)
    if segment<4 or len(x)//segment<2 or segment>4096:raise ValueError("Need two complete bounded segments")
    a=x[:len(x)//segment*segment].reshape(-1,segment)
    a=a-a.mean(1,keepdims=True)
    return np.fft.fft(a,axis=1)/np.sqrt(segment)

def _bins(bins,arity,n):
    a=np.asarray(bins)
    if a.ndim!=2 or a.shape[1]!=arity or not len(a) or len(a)>4096 or not np.isfinite(a).all() or np.any(a!=np.floor(a)) or np.any((a<0)|(a>=n)):
        raise ValueError("Specify bounded integer FFT bin tuples")
    return a.astype(int)

def bispectrum(x,bins=((1,1),(1,2),(2,2)),segment=16):
    z=_fft(x,segment);b=_bins(bins,2,segment)
    a=z[:,b[:,0]]*z[:,b[:,1]]*z[:,b.sum(1)%segment].conj()
    v=a.mean(0)
    return np.r_[v.real,v.imag]

def bicoherence(x,bins=((1,1),(1,2),(2,2)),segment=16):
    z=_fft(x,segment);b=_bins(bins,2,segment)
    a=z[:,b[:,0]]*z[:,b[:,1]];c=z[:,b.sum(1)%segment]
    den=(abs(a)**2).mean(0)*(abs(c)**2).mean(0)
    if np.any(den<=0):raise ValueError("Undefined bicoherence at zero-energy bin")
    return np.clip(abs((a*c.conj()).mean(0))**2/den,0,1)

def trispectrum(x,bins=((1,1,1),(1,1,2)),segment=16):
    """Fourth cumulant of Fourier coefficients, real/imaginary signature."""
    z=_fft(x,segment);b=_bins(bins,3,segment)
    a,c,d=(z[:,b[:,j]] for j in range(3));e=z[:,b.sum(1)%segment].conj()
    a,c,d,e=(v-v.mean(0) for v in (a,c,d,e))
    avg=lambda q:q.mean(0)
    v=avg(a*c*d*e)-avg(a*c)*avg(d*e)-avg(a*d)*avg(c*e)-avg(a*e)*avg(c*d)
    return np.r_[v.real,v.imag]

def hurst(x,scales=(8,16,32,64)):
    """Rescaled-range slope over complete nonoverlapping blocks."""
    x=vector(x);lengths=[];ratios=[]
    for k in sorted(set(scales)):
        if k<4 or len(x)//k<2:continue
        a=x[:len(x)//k*k].reshape(-1,k)
        s=a.std(1,ddof=1);z=np.cumsum(a-a.mean(1,keepdims=True),axis=1)
        r=np.ptp(np.c_[np.zeros(len(a)),z],axis=1)
        v=r[s>0]/s[s>0]
        if len(v) and v.mean()>0:lengths.append(k);ratios.append(v.mean())
    if len(lengths)<2:raise ValueError("Insufficient nonconstant scales")
    return float(np.polyfit(np.log(lengths),np.log(ratios),1)[0])

def adf(x,maxlag=1,regression="c"):
    from statsmodels.tsa.stattools import adfuller
    return float(adfuller(vector(x),maxlag=maxlag,regression=regression,autolag=None)[0])

def kpss(x,nlags=3,regression="c"):
    from statsmodels.tsa.stattools import kpss as fit
    return float(fit(vector(x),regression=regression,nlags=nlags)[0])

def phillips_perron(x,lags=3,trend="c"):
    from arch.unitroot import PhillipsPerron
    return float(PhillipsPerron(vector(x),lags=lags,trend=trend).stat)

def local_tangent(x,neighbors=8,rank=2,max_rows=1024):
    """Mean local explained-variance fractions from kNN-centered SVDs."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 2<=neighbors<len(x)<=max_rows or not 1<=rank<=min(neighbors-1,x.shape[1]) or not np.isfinite(x).all():
        raise ValueError("Invalid local PCA support")
    d=cdist(x,x);np.fill_diagonal(d,np.inf)
    idx=np.argsort(d,axis=1,kind="stable")[:,:neighbors]
    out=[]
    for row in idx:
        a=x[row];s=np.linalg.svd(a-a.mean(0),compute_uv=False)**2
        if s.sum()>0:out.append(s[:rank]/s.sum())
    if not out:raise ValueError("No nondegenerate neighborhoods")
    return np.mean(out,axis=0)

def wavelet_coherence(a,b,scales=(2,4,8,16),wavelet="cmor1.5-1.0"):
    """Scale-wise squared coherence averaged across time; not local CWT coherence."""
    import pywt
    a,b=vector(a),vector(b)
    if len(a)!=len(b) or len(a)<8 or not scales or min(scales)<=0:raise ValueError("Aligned series/scales")
    x=pywt.cwt(a,scales,wavelet)[0];y=pywt.cwt(b,scales,wavelet)[0]
    den=(abs(x)**2).sum(1)*(abs(y)**2).sum(1)
    if np.any(den<=0):raise ValueError("Undefined zero-energy coherence")
    return np.clip(abs((x*y.conj()).sum(1))**2/den,0,1)
