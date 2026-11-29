"""Matched synthetic distribution diagnostics, separate from semantic learning.

Each case yields two types of independent observed windows. Fixed statistic
and distance signatures are computed without labels, then balanced pair
ranking AUC is evaluated using known generating regime identity. No fitted
thresholds, final labels, or learned state are passed into a learner.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from .utils import atomic_json

CASES=("mean","variance","covariance","skewness","tails","xor","parity4","copula","subspace","manifold","temporal","density","outliers","missing","support")

def sample(case,k,rng,n=96):
    x=rng.normal(size=(n,4))
    if case=="mean":x[:,0]+=2*k
    elif case=="variance":x[:,0]*=1+k
    elif case=="covariance":x[:,1]=(.8 if k else -.8)*x[:,0]+.6*x[:,1]
    elif case=="skewness":
        x[:,0]=(rng.exponential(size=n)-1)*(1 if k else -1)
    elif case=="tails":
        if k:x[:,0]=rng.standard_t(5,size=n)*np.sqrt(3/5)
    elif case in ("xor","parity4"):
        x=rng.choice([-1.,1.],size=(n,4));order=3 if case=="xor" else 4
        x[:,order-1]=np.prod(x[:,:order-1],axis=1)*(1 if k else -1)
    elif case=="copula":
        from scipy.special import ndtr
        x[:,1]=(.8 if k else -.8)*x[:,0]+.6*x[:,1];x=ndtr(x)
    elif case=="subspace":
        x[:,2:]*=.02
        if k:x=x[:,[2,3,0,1]]
    elif case=="manifold":
        theta=rng.uniform(0,2*np.pi,n);x=np.c_[np.cos(theta),np.sin(theta),np.cos((2+k)*theta),np.sin((2+k)*theta)]
    elif case=="temporal":
        if k:
            for i in range(1,n):x[i]=.85*x[i-1]+np.sqrt(1-.85**2)*x[i]
    elif case=="density":x[:,0]+=rng.choice([-2.,2.],size=n,p=[.8,.2] if k else [.2,.8])
    elif case=="outliers":
        if k:x[:max(1,n//20),0]+=8
    elif case=="missing":
        if k:x[rng.random(x.shape)<.3]=0
    elif case=="support":
        if not k:x[:,3]=0
    else:raise ValueError(case)
    return x

def signatures(x):
    z=x-x.mean(0);cov=np.cov(x,rowvar=False)
    from scipy.spatial.distance import pdist
    s=np.linalg.svd(z,full_matrices=False)[2][:2].T
    return {"mean":x.mean(0),"variance":np.diag(cov),"covariance":cov.ravel(),
            "moments3":np.mean(z**3,0),"moments4":np.mean(z**4,0),
            "interaction3":np.array([np.mean(z[:,0]*z[:,1]*z[:,2])]),
            "interaction4":np.array([np.mean(np.prod(z,axis=1))]),
            "recursive_spectrum":np.linalg.eigvalsh(cov),
            "rank_dependence":np.corrcoef(np.apply_along_axis(rankdata,0,x),rowvar=False).ravel() if np.all(x.std(0)>0) else np.zeros(16),
            "quantiles":np.quantile(x,[.05,.25,.5,.75,.95],axis=0).ravel(),
            "subspace":(s@s.T).ravel(),"geometry":np.quantile(pdist(x),[.1,.5,.9]),
            "lag":np.mean(z[1:]*z[:-1],0),"zero_mass":np.mean(x==0,0)}

def run_diagnostics(cfg,out):
    rng=np.random.default_rng(cfg.get("seed",42));n=cfg.get("windows_per_regime",12)
    if n<4:raise ValueError("At least four windows per regime")
    rows=[]
    for case in CASES:
        windows=[sample(case,k,rng) for k in (0,1) for _ in range(n)]
        truth=np.repeat([0,1],n);ii,jj=np.triu_indices(2*n,1);target=(truth[ii]!=truth[jj]).astype(int)
        sig=[signatures(x) for x in windows]
        for kind in sig[0]:
            D=cdist(np.stack([s[kind] for s in sig]),np.stack([s[kind] for s in sig]),"euclidean")
            rows.append({"case":case,"method":kind,"auc":float(roc_auc_score(target,D[ii,jj]))})
        from .divergences import mmd2,energy2
        for name,fn in (("mmd2",mmd2),("energy2",energy2)):
            d=[fn(windows[i],windows[j]) for i,j in zip(ii,jj)]
            rows.append({"case":case,"method":name,"auc":float(roc_auc_score(target,d))})
    # Dedicated nonvector fixtures, with actual graph, tensor and persistence objects.
    rows.extend(structured_diagnostics(rng,n))
    result={"seed":cfg.get("seed",42),"cases":len(CASES)+3,"comparisons":rows,
            "note":"Diagnostic same/different window pair AUC only. Pairs are dependent; do not treat them as independent replicates. No semantic or continual-learning claim."}
    atomic_json(out,result);return result

def structured_diagnostics(rng,n):
    from .graph_transport import graph_degree
    from .extended_distances import graph_spectrum
    from .tensor_geometry import tucker_signature,tt_signature
    from .registry import availability,resolve
    result=[];truth=np.repeat([0,1],n);ii,jj=np.triu_indices(2*n,1);target=(truth[ii]!=truth[jj]).astype(int)
    def evaluate(case,name,objects,fn):
        try:
            values=[float(fn(objects[i],objects[j])) for i,j in zip(ii,jj)]
            result.append({"case":case,"method":name,"auc":float(roc_auc_score(target,values)),"status":"completed"})
        except (ValueError,TypeError,ImportError,FloatingPointError) as e:
            result.append({"case":case,"method":name,"auc":None,"status":"unavailable_or_rejected","reason":repr(e)})
    graphs=[];tensors=[];clouds=[]
    for k in (0,1):
        for _ in range(n):
            labels=np.repeat([0,1],8)
            prob=np.where(labels[:,None]==labels[None,:],.75,.12) if k else np.full((16,16),.43)
            g=np.triu((rng.random((16,16))<prob).astype(float),1);g+=g.T
            graphs.append(g)
            # Match marginal scale approximately; differ in multilinear rank.
            a,b,c=(rng.normal(size=4) for _ in range(3))
            x=np.einsum("i,j,k->ijk",a,b,c)
            if k:
                a,b,c=(rng.normal(size=4) for _ in range(3));x+=np.einsum("i,j,k->ijk",a,b,c)
            tensors.append(x/max(np.linalg.norm(x),1e-12))
            theta=rng.uniform(0,2*np.pi,48);rad=np.ones(48) if k else np.sqrt(rng.uniform(size=48))
            clouds.append(np.c_[rad*np.cos(theta),rad*np.sin(theta)]+rng.normal(0,.02,(48,2)))
    evaluate("graph","dist.graph_spectrum",graphs,graph_spectrum)
    evaluate("graph","degree_profile",[np.sort(graph_degree(g)) for g in graphs],lambda a,b:np.linalg.norm(a-b))
    evaluate("tensor","tucker_signature",[tucker_signature(x,(2,2,2)) for x in tensors],lambda a,b:np.linalg.norm(a-b))
    evaluate("tensor","tt_signature",[tt_signature(x,(2,2)) for x in tensors],lambda a,b:np.linalg.norm(a-b))
    try:
        from ripser import ripser
        diagrams=[ripser(x,maxdim=1)["dgms"][1] for x in clouds]
        persistence=[float(np.max(d[:,1]-d[:,0])) if len(d) else 0. for d in diagrams]
        evaluate("topology","max_h1_persistence",persistence,lambda a,b:abs(a-b))
        if availability("dist.persistence_bottleneck")!="missing_dependency":
            evaluate("topology","dist.persistence_bottleneck",diagrams,resolve("dist.persistence_bottleneck").function)
    except ImportError as e:result.append({"case":"topology","method":"ripser_h1","auc":None,"status":"unavailable","reason":repr(e)})
    return result
