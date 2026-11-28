"""Finite measure and spectral geometry with explicit domain conventions."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from scipy.special import xlogy
from .utils import vector
from .divergences import empirical,probs

def csi(a,b,edges=None,smoothing=.5):
    """Characteristic stability index on fixed bins (Jeffreys/PSI convention)."""
    if edges is not None:
        edges=vector(edges)
        if len(edges)<2 or np.any(np.diff(edges)<=0) or smoothing<=0:raise ValueError("Invalid fixed bins")
        a,b=vector(a),vector(b)
        if min(a.min(),b.min())<edges[0] or max(a.max(),b.max())>edges[-1]:raise ValueError("Samples outside fixed support")
        a=np.histogram(a,edges)[0]+smoothing;b=np.histogram(b,edges)[0]+smoothing
    a,b=vector(a),vector(b)
    if edges is not None:a,b=a/a.sum(),b/b.sum()
    a,b=probs(a,b)
    if a.shape!=b.shape:raise ValueError("Aligned bins required")
    if np.any(a<=0) or np.any(b<=0):raise ValueError("Positive smoothed mass required")
    return float(np.sum((a-b)*np.log(a/b)))

def geodesic_matrix(x,neighbors=5,max_rows=1024):
    """Intrinsic graph approximation on one common point cloud."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 1<=neighbors<len(x)<=max_rows or not np.isfinite(x).all():raise ValueError("Invalid cloud")
    D=cdist(x,x);np.fill_diagonal(D,np.inf)
    if np.any(D==0):raise ValueError("Duplicate points need explicit handling")
    idx=np.argsort(D,axis=1,kind="stable")[:,:neighbors]
    G=np.full_like(D,np.inf);G[np.arange(len(x))[:,None],idx]=D[np.arange(len(x))[:,None],idx]
    G=np.minimum(G,G.T);np.fill_diagonal(G,0)
    return shortest_path(G,directed=False)

def geodesic(x,i,j,neighbors=5,max_rows=1024):
    D=geodesic_matrix(x,neighbors,max_rows)
    if not 0<=i<len(D) or not 0<=j<len(D):raise ValueError("Point indices")
    return float(D[i,j])

def diffusion_distance(x,i,j,gamma=1.,time=1,max_rows=1024):
    """Diffusion metric between points in a shared finite Markov geometry."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not 2<=len(x)<=max_rows or not np.isfinite(x).all() or gamma<=0 or not isinstance(time,int) or time<1 or not 0<=i<len(x) or not 0<=j<len(x):raise ValueError("Invalid diffusion geometry")
    K=np.exp(-gamma*cdist(x,x,"sqeuclidean"));d=K.sum(1);pi=d/d.sum()
    P=np.linalg.matrix_power(K/d[:,None],time)
    return float(np.linalg.norm((P[i]-P[j])/np.sqrt(pi)))

def cross_spectral_distance(a,b,nperseg=16,fs=1.):
    """L2 distance of complex cross spectral matrices of aligned channel pairs.
    Input rows are time samples and columns are two channels; no cross-series
    pairing is assumed between the two supplied windows.
    """
    from scipy.signal import csd
    a,b=np.asarray(a,float),np.asarray(b,float)
    if any(x.ndim!=2 or x.shape[1]!=2 or len(x)<nperseg or not np.isfinite(x).all() for x in (a,b)) or nperseg<4 or fs<=0:raise ValueError("Two-channel ordered windows")
    p=csd(a[:,0],a[:,1],fs=fs,nperseg=nperseg)[1];q=csd(b[:,0],b[:,1],fs=fs,nperseg=nperseg)[1]
    return float(np.linalg.norm(p-q))

def wasserstein_barycenter(samples,weights=None,support=None,max_rows=256,max_support=256):
    """Discrete fixed-support W2 barycenter via exact finite linear program.
    Optimize common output masses and one coupling per input measure.
    The support is declared or the pooled unique points; not free-support OT.
    """
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    xs=[np.asarray(x,float) for x in samples]
    if not xs or any(x.ndim!=2 or not len(x) or not np.isfinite(x).all() or x.shape[1]!=xs[0].shape[1] for x in xs) or sum(map(len,xs))>max_rows:raise ValueError("Bounded compatible empirical measures")
    z=np.unique(np.concatenate(xs),axis=0) if support is None else np.asarray(support,float)
    if z.ndim!=2 or z.shape[1]!=xs[0].shape[1] or not 1<=len(z)<=max_support or not np.isfinite(z).all():raise ValueError("Fixed support cap")
    w=np.ones(len(xs)) if weights is None else vector(weights)
    if len(w)!=len(xs) or np.any(w<0) or w.sum()<=0:raise ValueError("Invalid measure weights")
    w=w/w.sum();m=len(z);N=sum(len(x)*m for x in xs)
    A=lil_matrix((sum(len(x)+m for x in xs),m+N));rhs=[];cost=np.zeros(m+N);r=0;offset=m
    for x,q in zip(xs,w):
        n=len(x);cost[offset:offset+n*m]=(q*cdist(x,z,"sqeuclidean")).ravel()
        for i in range(n):
            A[r,offset+i*m:offset+(i+1)*m]=1;rhs.append(1/n);r+=1
        for j in range(m):
            A[r,j]=-1;A[r,offset+j:offset+n*m:m]=1;rhs.append(0);r+=1
        offset+=n*m
    fit=linprog(cost,A_eq=A.tocsr(),b_eq=rhs,bounds=(0,None),method="highs")
    if not fit.success:raise RuntimeError("Barycenter LP failed: "+fit.message)
    mass=fit.x[:m];mass=mass/mass.sum()
    return {"support":z,"mass":mass,"squared_cost":float(fit.fun)}

def wfr_static(a,b,mass_a=None,mass_b=None,scale=1.,max_pairs=4096,tolerance=1e-8):
    """Static entropy-transport squared Hellinger-Kantorovich convention.

    Cost -2 log cos(distance/(2*scale)), forbidden at and beyond pi/2.
    Unit KL marginal penalties; objective scaled by scale**2. Optimized
    coupling is nonnegative. Returns square root of the optimal objective,
    with explicit numerical convergence tolerance.
    """
    from scipy.optimize import minimize
    a,b=empirical(a,b)
    if scale<=0 or len(a)*len(b)>max_pairs or tolerance<=0:raise ValueError("Invalid WFR cap/scale")
    u=np.full(len(a),1/len(a)) if mass_a is None else vector(mass_a)
    v=np.full(len(b),1/len(b)) if mass_b is None else vector(mass_b)
    if len(u)!=len(a) or len(v)!=len(b) or np.any(u<=0) or np.any(v<=0):raise ValueError("Positive finite masses required")
    d=cdist(a,b)/(2*scale);i,j=np.where(d<np.pi/2)
    if not len(i):return float(scale*np.sqrt(u.sum()+v.sum()))
    c=-2*np.log(np.cos(d[i,j]))
    # Dual constraints f_i+g_j<=c_ij. Optimize smooth convex negative dual.
    # Isolated vertices have optimal dual potential +infinity; remove them.
    ai,ii=np.unique(i,return_inverse=True);bj,jj=np.unique(j,return_inverse=True)
    n,m=len(ai),len(bj);U=u[ai];V=v[bj]
    from scipy.sparse import coo_matrix
    from scipy.optimize import LinearConstraint
    row=np.arange(len(c));A=coo_matrix((np.ones(2*len(c)),(np.r_[row,row],np.r_[ii,n+jj])),shape=(len(c),n+m)).toarray()
    w=np.r_[U,V]
    def fun(z):return float(np.sum(w*np.exp(-z)))
    def jac(z):return -w*np.exp(-z)
    fit=minimize(fun,np.zeros(n+m),jac=jac,bounds=[(-50,50)]*(n+m),constraints=[LinearConstraint(A,-np.inf,c)],method="SLSQP",options={"ftol":tolerance,"maxiter":1000})
    if not fit.success or np.max(A@fit.x-c)>10*tolerance:raise RuntimeError("WFR dual optimization failed")
    val=u.sum()+v.sum()-fit.fun
    if val<-100*tolerance:raise FloatingPointError("Negative squared WFR")
    return float(scale*np.sqrt(max(0.,val)))
