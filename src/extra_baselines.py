"""Explicit offline comparators, with sample-count bounds for dense affinities."""
import numpy as np
from scipy import spatial, sparse, linalg
from sklearn.cluster import KMeans
from .graph_transport import knn_graph

def kernel_kmeans(x,k,gamma=1.,seed=42,iterations=100,max_samples=5000):
    x=np.asarray(x,float);n=len(x)
    if not 1<=k<=n<=max_samples or gamma<=0:raise ValueError("Invalid k or kernel budget")
    K=np.exp(-gamma*spatial.distance.cdist(x,x,"sqeuclidean"));diag=np.diag(K)
    rng=np.random.default_rng(seed);labels=rng.permutation(np.arange(n)%k)
    for _ in range(iterations):
        d=np.full((n,k),np.inf)
        for j in range(k):
            i=np.flatnonzero(labels==j)
            if len(i):d[:,j]=diag-2*K[:,i].mean(1)+K[np.ix_(i,i)].mean()
        new=d.argmin(1)
        for j in set(range(k))-set(new.tolist()):
            counts=np.bincount(new,minlength=k);valid=counts[new]>1
            idx=np.argmax(np.where(valid,d[np.arange(n),new],-np.inf));new[idx]=j
        if np.array_equal(labels,new):break
        labels=new
    return labels

def normalized_cuts(x,k,neighbors=10,seed=42,max_samples=5000,normalized=True):
    x=np.asarray(x,float)
    if not 1<=k<=len(x)<=max_samples:raise ValueError("Invalid graph budget")
    A=knn_graph(x,neighbors);d=A.sum(1);L=np.diag(d)-A
    if normalized:
        if np.any(d<=0):raise ValueError("Isolated vertices")
        inv=1/np.sqrt(d);L=inv[:,None]*L*inv[None,:]
    _,u=linalg.eigh(L,subset_by_index=(0,k-1))
    if normalized:u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-12)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(u)

def ratio_cuts(x,k,**kw):return normalized_cuts(x,k,normalized=False,**kw)

def markov_clustering(x,neighbors=10,inflation=2.,iterations=100,tol=1e-6,max_samples=2000):
    x=np.asarray(x,float)
    if len(x)>max_samples or inflation<=1:raise ValueError("Graph budget/inflation")
    A=knn_graph(x,neighbors)+np.eye(len(x));A/=A.sum(0)
    for _ in range(iterations):
        B=(A@A)**inflation;B[B<1e-10]=0;B/=B.sum(0)
        if np.max(abs(A-B))<tol:A=B;break
        A=B
    labels=A.argmax(0)
    return np.unique(labels,return_inverse=True)[1]

def nmf_clustering(x,k,rank=10,seed=42):
    from sklearn.decomposition import NMF
    x=np.asarray(x,float)
    if np.any(x<0) or not 1<=k<=len(x) or rank<1:raise ValueError("NMF needs nonnegative input")
    z=NMF(n_components=rank,init="random",random_state=seed,max_iter=500).fit_transform(x)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def isomap_clustering(x,k,dimension=2,neighbors=10,seed=42):
    from sklearn.manifold import Isomap
    z=Isomap(n_neighbors=neighbors,n_components=dimension).fit_transform(x)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def dictionary_clustering(x,k,rank=10,seed=42):
    from sklearn.decomposition import DictionaryLearning
    z=DictionaryLearning(n_components=rank,random_state=seed,max_iter=100).fit_transform(x)
    return KMeans(k,n_init=10,random_state=seed).fit_predict(z)

def leiden(x,neighbors=10,seed=42):
    import igraph as ig
    import leidenalg
    a=knn_graph(x,neighbors);i,j=np.where(np.triu(a,1)>0)
    g=ig.Graph(n=len(a),edges=list(zip(i.tolist(),j.tolist())),directed=False)
    return np.array(leidenalg.find_partition(g,leidenalg.ModularityVertexPartition,weights=a[i,j].tolist(),seed=seed).membership)

ALGORITHMS={n:globals()[n] for n in ("kernel_kmeans","normalized_cuts","ratio_cuts","markov_clustering","nmf_clustering","isomap_clustering","dictionary_clustering","leiden")}
