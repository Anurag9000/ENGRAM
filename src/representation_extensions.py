"""Finite representations, with explicit coordinate and fitting scopes."""
import numpy as np
from .utils import vector
from .dependence import matrix
from .tensor_geometry import tensor,hosvd,tt_svd,tucker_reconstruct,tt_reconstruct

def local_ica(x,rank=2,seed=42,max_rows=4096,max_features=512):
    """Local FastICA independent coordinates, not globally aligned between fits."""
    from sklearn.decomposition import FastICA
    x=matrix(x)
    if not 1<=rank<=min(x.shape) or len(x)>max_rows or x.shape[1]>max_features:raise ValueError("ICA cap/rank")
    return FastICA(n_components=rank,random_state=seed,whiten="unit-variance",max_iter=1000).fit_transform(x)

def factor_covariance(x,rank=2,seed=42,max_features=512):
    """Covariance reconstructed by maximum-likelihood factor analysis."""
    from sklearn.decomposition import FactorAnalysis
    x=matrix(x)
    if not 1<=rank<min(x.shape) or x.shape[1]>max_features:raise ValueError("Factor-model rank/cap")
    fit=FactorAnalysis(n_components=rank,random_state=seed,max_iter=1000).fit(x)
    return fit.get_covariance()

def dictionary_model(x,rank=8,alpha=1.,seed=42,max_rows=4096,max_features=512):
    from sklearn.decomposition import DictionaryLearning
    x=matrix(x)
    if rank<1 or alpha<=0 or len(x)>max_rows or x.shape[1]>max_features:raise ValueError("Dictionary cap")
    fit=DictionaryLearning(n_components=rank,alpha=alpha,random_state=seed,max_iter=100,transform_algorithm="lasso_lars").fit(x)
    return {"atoms":fit.components_,"codes":fit.transform(x)}

def sparse_code(x,dictionary,alpha=.1):
    """Sparse encoding against externally fixed dictionary atoms."""
    from sklearn.decomposition import sparse_encode
    x=matrix(x);D=np.asarray(dictionary,float)
    if D.ndim!=2 or D.shape[1]!=x.shape[1] or not len(D) or alpha<=0 or not np.isfinite(D).all():raise ValueError("Fixed dictionary dimensions")
    return sparse_encode(x,D,algorithm="lasso_lars",alpha=alpha)

def tucker_tensor(x,ranks,max_elements=262144):
    """Reconstruct a tensor in original coordinates via HOSVD compression."""
    core,factors=hosvd(x,ranks,max_elements)
    return tucker_reconstruct(core,factors)

def tensor_train(x,ranks,max_elements=262144):
    return tt_reconstruct(tt_svd(x,ranks,max_elements))

def cp_tensor(x,rank,iterations=100,seed=42,max_elements=262144):
    import tensorly as tl
    from tensorly.decomposition import parafac
    x=tensor(x,max_elements)
    if rank<1 or iterations<1:raise ValueError("Positive rank and iterations")
    return np.asarray(tl.cp_to_tensor(parafac(x,rank=rank,n_iter_max=iterations,random_state=seed,init="random")),float)

def trajectory(x,lag=1,embedding=3):
    """Ordered delay vectors, explicitly univariate."""
    x=vector(x)
    if lag<1 or embedding<1 or len(x)<1+(embedding-1)*lag:raise ValueError("Invalid delay support")
    return np.lib.stride_tricks.sliding_window_view(x,1+(embedding-1)*lag)[:,::lag].copy()

def functional_curve(x,grid_size=128):
    x=vector(x)
    if len(x)<2 or not 2<=grid_size<=65536:raise ValueError("Invalid interpolation grid")
    return np.interp(np.linspace(0,1,grid_size),np.linspace(0,1,len(x)),x)

def spectral_measure(x,normalize=True,window="boxcar",grid_size=None):
    """One-sided periodogram masses on native bins or fixed normalized frequencies."""
    from scipy.signal import periodogram
    x=vector(x)
    if len(x)<2:raise ValueError("Insufficient ordered observations")
    f,p=periodogram(x,window=window,detrend="constant",scaling="spectrum")
    if grid_size is not None:
        if not 2<=grid_size<=65536:raise ValueError("Invalid spectral grid")
        p=np.interp(np.linspace(0,.5,grid_size),f,p)
    if normalize:
        if p.sum()<=0:raise ValueError("Zero spectral mass")
        p=p/p.sum()
    return p

def euler_characteristic(diagram,grid,dimension=0):
    from .graph_transport import betti
    if dimension<0:raise ValueError("Nonnegative homology degree")
    return (-1)**dimension*betti(diagram,grid)

def multiplex_graph(*layers):
    """Block-diagonal layers coupled by unit links between identical vertices."""
    from .remaining_statistics import _graph
    if len(layers)<2:raise ValueError("At least two aligned layers")
    a=[_graph(x) for x in layers];n=len(a[0])
    if any(x.shape!=(n,n) for x in a) or n*len(a)>2048:raise ValueError("Aligned bounded layers")
    out=np.zeros((n*len(a),n*len(a)))
    for i,x in enumerate(a):
        for j in range(len(a)):
            out[i*n:(i+1)*n,j*n:(j+1)*n]=x if i==j else np.eye(n)
    return out

def hypergraph(x,threshold=0.,max_nodes=2048,max_edges=2048):
    """Incidence from thresholded observed feature coactivity across rows."""
    x=matrix(x)
    if x.shape[0]>max_nodes or x.shape[1]>max_edges:raise ValueError("Hypergraph cap")
    H=(x>threshold).astype(float)
    return H[:,H.sum(0)>0]

def hypergraph_affinity(H):
    H=np.asarray(H,float)
    if H.ndim!=2 or not len(H) or np.any(H<0) or not np.isfinite(H).all() or not H.shape[1] or np.any(H.sum(0)<=0):raise ValueError("Valid incidence")
    return (H/H.sum(0))@H.T
