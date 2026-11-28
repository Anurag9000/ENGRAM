"""Finite distribution, graph and temporal comparisons with explicit domains."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from scipy.linalg import expm
from .utils import vector
from .divergences import empirical,symmetric

def bounded_lipschitz(a,b,max_pairs=65536):
    """Empirical BL dual with ||f||inf<=1 and Lip(f)<=1.
    Equivalent transport with truncated metric min(||x-y||,2).
    """
    a,b=empirical(a,b);n,m=len(a),len(b)
    if n*m>max_pairs:raise ValueError("Transport pair cap")
    cost=np.minimum(cdist(a,b),2.)
    A=sparse.vstack([sparse.kron(sparse.eye(n),np.ones((1,m))),
                     sparse.kron(np.ones((1,n)),sparse.eye(m))],format="csr")
    result=linprog(cost.ravel(),A_eq=A,b_eq=np.r_[np.full(n,1/n),np.full(m,1/m)],
                   bounds=(0,None),method="highs")
    if not result.success:raise RuntimeError("Transport LP failed: "+result.message)
    return float(max(0,result.fun))

def max_sliced_wasserstein(a,b,projections=64,seed=42):
    """Maximum over a fixed finite set of random unit directions (lower bound)."""
    a,b=empirical(a,b)
    if projections<1:raise ValueError("Positive projection count")
    u=np.random.default_rng(seed).normal(size=(projections,a.shape[1]))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    return float(max(wasserstein_distance(a@v,b@v) for v in u))

def levy(a,b,tol=1e-7):
    """Approximate Levy distance of univariate empirical CDFs via bisection."""
    a,b=np.sort(vector(a)),np.sort(vector(b))
    if tol<=0 or tol>=1:raise ValueError("Tolerance in (0,1)")
    def cdf(s,z):return np.searchsorted(s,z,side="right")/len(s)
    def ok(e):
        # Evaluate each right-continuous step interval at its left endpoint.
        # Direct inequalities in coordinates avoid cancellation at shifted jumps.
        # The lower inequality fails maximally at a shifted A jump, the upper
        # inequality at a B jump.
        lower=np.arange(1,len(a)+1)/len(a)-cdf(b,a+e)
        upper=np.arange(1,len(b)+1)/len(b)-cdf(a,b+e)
        return max(lower.max(),upper.max())<=e+1e-15
    lo,hi=0.,1.
    while hi-lo>tol:
        mid=(lo+hi)/2
        if ok(mid):hi=mid
        else:lo=mid
    return hi if not ok(0.) else 0.

def graph_heat(a,b,time=1.,normalized=True,max_nodes=256):
    """Frobenius distance of heat kernels on aligned graph vertices."""
    from .graph_transport import _laplacian
    a,b=symmetric(a),symmetric(b)
    if a.shape!=b.shape or len(a)>max_nodes or time<=0:raise ValueError("Aligned bounded graphs and positive time required")
    return float(np.linalg.norm(expm(-time*_laplacian(a,normalized))-expm(-time*_laplacian(b,normalized))))

def graphlet_signature(a,normalize=True,max_nodes=512):
    """Counts of induced undirected three-node graphlets (0,1,2,3 edges)."""
    a=symmetric(a);n=len(a)
    if n<3 or n>max_nodes or np.any(a<0):raise ValueError("Nonnegative bounded graph, at least three vertices")
    B=(a>0).astype(np.int64);np.fill_diagonal(B,0)
    d=B.sum(1);edges=int(d.sum()//2)
    triangles=int(np.trace(B@B@B)//6)
    wedges=int(np.sum(d*(d-1)//2))-3*triangles
    single=edges*(n-2)-2*wedges-3*triangles
    total=n*(n-1)*(n-2)//6
    counts=np.array([total-single-wedges-triangles,single,wedges,triangles],float)
    return counts/total if normalize else counts

def graphlet_distance(a,b,normalize=True,max_nodes=512):
    return float(np.linalg.norm(graphlet_signature(a,normalize,max_nodes)-graphlet_signature(b,normalize,max_nodes)))

def graphlet_kernel(a,b,normalize=True,max_nodes=512):
    return float(graphlet_signature(a,normalize,max_nodes)@graphlet_signature(b,normalize,max_nodes))

def acf_signature(x,lags=8):
    x=vector(x)
    if not 1<=lags<len(x):raise ValueError("Insufficient series")
    z=x-x.mean();den=z@z
    if den<=0:raise ValueError("ACF undefined for constant series")
    return np.array([z[:-i]@z[i:]/den for i in range(1,lags+1)])

def acf_distance(a,b,lags=8):
    return float(np.linalg.norm(acf_signature(a,lags)-acf_signature(b,lags)))

def transition_signature(x,states,smoothing=.5):
    """Row-normalized transitions over a fixed integer-coded alphabet."""
    x=vector(x)
    if states<1 or len(x)<2 or smoothing<=0 or np.any(x!=np.floor(x)) or np.any((x<0)|(x>=states)):
        raise ValueError("Invalid categorical series/alphabet")
    tab=np.full((states,states),float(smoothing))
    a=x.astype(int);np.add.at(tab,(a[:-1],a[1:]),1)
    return tab/tab.sum(1,keepdims=True)

def transition_distance(a,b,states,smoothing=.5):
    return float(np.linalg.norm(transition_signature(a,states,smoothing)-transition_signature(b,states,smoothing)))

def functional_lp(a,b,p=2.,grid_size=128):
    """Lp distance of piecewise-linear curves on a shared normalized time grid."""
    a,b=vector(a),vector(b)
    if min(len(a),len(b),grid_size)<2 or p<1:raise ValueError("Invalid curves or Lp order")
    t=np.linspace(0,1,grid_size)
    d=np.abs(np.interp(t,np.linspace(0,1,len(a)),a)-np.interp(t,np.linspace(0,1,len(b)),b))
    return float(np.max(d) if np.isinf(p) else np.mean(d**p)**(1/p))
