"""Finite CLIQUE-style dense grid units and robust low-rank subspace controls."""
import itertools
import numpy as np
from sklearn.cluster import KMeans,SpectralClustering
from .manifold_controls import rows
from .representation_extensions import hypergraph,hypergraph_affinity

def clique(x,bins=8,density=.05,max_order=3,max_features=12,max_rows=2000,max_cells=50000):
    """Equal-width per-axis grid, relative density, Apriori dense-unit search.
    Return connected face-adjacent dense units as overlapping subspace clusters.
    No MDL-based pruning, and no forced partition across different subspaces.
    """
    x=rows(x,max_rows);n,d=x.shape
    if d>max_features or not 2<=bins<=100 or not 0<density<=1 or not 1<=max_order<=d or max_cells<1:raise ValueError("Invalid CLIQUE grid")
    lo=x.min(0);span=x.max(0)-lo
    z=np.minimum(bins-1,np.floor(np.divide(x-lo,span,out=np.zeros_like(x),where=span>0)*bins).astype(int))
    minimum=max(1,int(np.ceil(density*n)));dense={};out=[];tested=0
    for order in range(1,max_order+1):
        for cols in itertools.combinations(range(d),order):
            subsets=list(itertools.combinations(range(order),order-1)) if order>1 else []
            if order>1 and any(tuple(cols[i] for i in s) not in dense for s in subsets):continue
            vals,inv,c=np.unique(z[:,cols],axis=0,return_inverse=True,return_counts=True)
            tested+=len(vals)
            if tested>max_cells:raise MemoryError("Grid cell budget exhausted")
            cells={}
            for j,v in enumerate(vals):
                if c[j]<minimum:continue
                key=tuple(map(int,v))
                if order>1 and any(tuple(key[i] for i in s) not in dense[tuple(cols[i] for i in s)] for s in subsets):continue
                cells[key]=np.flatnonzero(inv==j)
            if not cells:continue
            dense[cols]=set(cells);unseen=set(cells);clusters=[]
            while unseen:
                seed=min(unseen);unseen.remove(seed);stack=[seed];members=[]
                while stack:
                    u=stack.pop();members.extend(cells[u])
                    for i in range(order):
                        for delta in (-1,1):
                            v=list(u);v[i]+=delta;v=tuple(v)
                            if v in unseen:unseen.remove(v);stack.append(v)
                clusters.append(sorted(map(int,members)))
            out.append({"features":list(cols),"clusters":clusters,"dense_units":len(cells)})
    return out

def robust_lrr(x,k,regularization=.1,iterations=100,tolerance=1e-5,seed=42,max_rows=512,
               max_dimension=512,require_convergence=True,return_diagnostics=False):
    """Inexact augmented-Lagrangian solver for min ||Z||_* + lambda ||E||_2,1
    subject to X = X Z + E. Rows of input are observations. Z=J splitting.
    """
    from scipy.linalg import cho_factor,cho_solve
    x=rows(x,max_rows);n,d=x.shape
    if not 1<=k<n or d>max_dimension or regularization<=0 or iterations<1 or tolerance<=0:raise ValueError("Invalid LRR parameters")
    X=x.T;norm=np.linalg.norm(X)
    if norm==0:raise ValueError("Zero data matrix")
    Z=np.zeros((n,n));J=Z.copy();E=np.zeros_like(X);Y1=E.copy();Y2=Z.copy()
    gram=X.T@X;factor=cho_factor(gram+np.eye(n));mu=1/max(1.,np.linalg.norm(X,2));trace=[]
    converged=False
    for _ in range(iterations):
        u,s,v=np.linalg.svd(Z+Y2/mu,full_matrices=False)
        J=(u*np.maximum(s-1/mu,0))@v
        Z=cho_solve(factor,X.T@(X-E+Y1/mu)+J-Y2/mu)
        q=X-X@Z+Y1/mu;r=np.linalg.norm(q,axis=0)
        E=q*np.maximum(0,1-regularization/(mu*np.maximum(r,1e-300)))
        a=X-X@Z-E;b=Z-J
        err=max(np.linalg.norm(a)/norm,np.linalg.norm(b)/max(1.,np.linalg.norm(Z)))
        trace.append(float(err))
        if err<=tolerance:converged=True;break
        Y1+=mu*a;Y2+=mu*b;mu=min(mu*1.5,1e8)
    if require_convergence and not converged:raise RuntimeError("LRR primal feasibility tolerance not reached")
    A=abs(J)+abs(J.T);np.fill_diagonal(A,0)
    if not np.any(A>1e-12):raise ValueError("Zero low-rank affinity")
    labels=SpectralClustering(k,affinity="precomputed",random_state=seed).fit_predict(A)
    if return_diagnostics:return {"labels":labels,"primal_residual":trace,"feasible":converged,"rank":int(np.linalg.matrix_rank(J))}
    return labels

def hypergraph_clustering(x,k,threshold=0.,seed=42,max_rows=2048):
    """Normalized hypergraph Laplacian spectral clustering of feature incidence."""
    x=rows(x,max_rows);n=len(x)
    if not 1<=k<n:raise ValueError("Invalid cluster count")
    H=hypergraph(x,threshold,max_nodes=max_rows)
    if not H.shape[1] or np.any(H.sum(1)==0):raise ValueError("All vertices need incident hyperedges")
    A=hypergraph_affinity(H);d=A.sum(1);S=A/np.sqrt(d[:,None]*d[None,:])
    from scipy.linalg import eigh
    U=eigh(S,subset_by_index=(n-k,n-1))[1];U/=np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-15)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(U)
