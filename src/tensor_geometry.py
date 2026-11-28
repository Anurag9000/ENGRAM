"""Small explicit tensor decompositions; all axes/ranks are declared.

HOSVD and TT-SVD use deterministic dense SVD of finite input tensors.
Signs of singular vectors are canonicalized, but degenerate subspaces can
still rotate. Use invariant spectral profiles for comparisons when appropriate.
"""
import numpy as np

def tensor(x,max_elements=262144):
    x=np.asarray(x,float)
    if x.ndim<2 or not x.size or x.size>max_elements or not np.isfinite(x).all():raise ValueError("Finite tensor within element cap")
    return x

def unfold(x,axis):
    return np.moveaxis(x,axis,0).reshape(x.shape[axis],-1)

def _svd(x):
    u,s,v=np.linalg.svd(x,full_matrices=False)
    i=np.argmax(abs(u),axis=0);sign=np.where(u[i,np.arange(u.shape[1])]<0,-1.,1.)
    return u*sign,s,v*sign[:,None]

def _mode_product(x,m,axis):
    return np.moveaxis(np.tensordot(m,x,axes=(1,axis)),0,axis)

def hosvd(x,ranks,max_elements=262144):
    x=tensor(x,max_elements)
    if len(ranks)!=x.ndim or any(r<1 or r>min(x.shape[i],x.size//x.shape[i]) for i,r in enumerate(ranks)):
        raise ValueError("Invalid Tucker ranks")
    factors=[_svd(unfold(x,i))[0][:,:r] for i,r in enumerate(ranks)]
    core=x
    for i,u in enumerate(factors):core=_mode_product(core,u.T,i)
    return core,factors

def tucker_reconstruct(core,factors):
    x=np.asarray(core,float)
    for i,u in enumerate(factors):x=_mode_product(x,u,i)
    return x

def tucker_core(x,ranks,max_elements=262144):
    return hosvd(x,ranks,max_elements)[0]

def tucker_signature(x,ranks,max_elements=262144):
    x=tensor(x,max_elements);core,factors=hosvd(x,ranks,max_elements)
    s=[np.linalg.svd(unfold(x,i),compute_uv=False)[:r] for i,r in enumerate(ranks)]
    total=np.linalg.norm(x.ravel());residual=np.linalg.norm((x-tucker_reconstruct(core,factors)).ravel())
    return np.r_[np.concatenate(s),residual/max(total,1e-15)]

def tt_svd(x,ranks,max_elements=262144):
    x=tensor(x,max_elements)
    if len(ranks)!=x.ndim-1 or any(r<1 for r in ranks):raise ValueError("One positive rank per internal TT bond")
    shape=x.shape;z=x;prev=1;cores=[]
    for n,r in zip(shape[:-1],ranks):
        a=z.reshape(prev*n,-1);u,s,v=_svd(a)
        if r>len(s):raise ValueError("TT rank exceeds unfolding")
        cores.append(u[:,:r].reshape(prev,n,r));z=s[:r,None]*v[:r];prev=r
    cores.append(z.reshape(prev,shape[-1],1))
    return cores

def tt_reconstruct(cores):
    x=cores[0]
    for c in cores[1:]:x=np.tensordot(x,c,axes=(-1,0))
    return x.squeeze((0,-1))

def tt_signature(x,ranks,max_elements=262144):
    x=tensor(x,max_elements);cores=tt_svd(x,ranks,max_elements)
    # Invariant residual plus per-bond singular spectra of original unfolding.
    s=[]
    for i,r in enumerate(ranks,1):s.extend(np.linalg.svd(x.reshape(int(np.prod(x.shape[:i])),-1),compute_uv=False)[:r])
    residual=np.linalg.norm((x-tt_reconstruct(cores)).ravel())
    return np.r_[s,residual/max(np.linalg.norm(x.ravel()),1e-15)]

def cp_signature(x,rank,seed=42,iterations=100,max_elements=262144):
    """Optional TensorLy CP-ALS; sorted absolute normalized weights and residual."""
    import tensorly as tl
    from tensorly.decomposition import parafac
    x=tensor(x,max_elements)
    if rank<1 or iterations<1:raise ValueError("Positive CP rank/iterations")
    fit=parafac(x,rank=rank,init="random",random_state=seed,n_iter_max=iterations,normalize_factors=True)
    w=np.asarray(fit.weights,float);approx=np.asarray(tl.cp_to_tensor(fit),float)
    return np.r_[np.sort(abs(w))[::-1],np.linalg.norm((x-approx).ravel())/max(np.linalg.norm(x.ravel()),1e-15)]
