"""Fixed-grid distribution representations fitted only within one observation."""
import numpy as np
from scipy import stats, special
from .utils import vector

def ecdf(x,grid):
    x=np.sort(vector(x));g=vector(grid)
    return np.searchsorted(x,g,side="right")/len(x)

def survival_function(x,grid):return 1-ecdf(x,grid)
def quantile_function(x,q=(.05,.25,.5,.75,.95)):return np.quantile(vector(x),q)

def kde(x,grid,bw_method=None):
    x=vector(x);g=vector(grid)
    if len(x)<2 or x.std()==0:raise ValueError("Nonconstant sample required")
    return stats.gaussian_kde(x,bw_method=bw_method)(g)

def gaussian_density(x,grid,eps=1e-6):
    x=vector(x);g=vector(grid)
    if eps<=0:raise ValueError("Positive floor")
    return stats.norm.pdf(g,x.mean(),max(x.std(),eps))

def student_density(x,grid,df=5.,eps=1e-6):
    x=vector(x);g=vector(grid)
    if min(df,eps)<=0:raise ValueError("Positive df and scale floor")
    return stats.t.pdf(g,df,loc=x.mean(),scale=max(x.std(),eps))

def characteristic_function(x,frequencies):
    from .extended_statistics import characteristic
    z=characteristic(x,frequencies)
    return np.r_[z.real,z.imag]

def laplace_transform(x,frequencies):
    return np.exp(-np.outer(vector(frequencies),vector(x))).mean(1)

def mgf(x,frequencies):return laplace_transform(x,-vector(frequencies))

def kernel_mean_embedding(x,dimension=64,gamma=1.,seed=42):
    """Fixed RFF map for Gaussian kernel, mean across observation rows."""
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<1 or dimension<1 or gamma<=0:raise ValueError("Invalid sample or map")
    rng=np.random.default_rng(seed);w=rng.normal(scale=np.sqrt(2*gamma),size=(x.shape[1],dimension));b=rng.uniform(0,2*np.pi,dimension)
    return np.sqrt(2/dimension)*np.cos(x@w+b).mean(0)
