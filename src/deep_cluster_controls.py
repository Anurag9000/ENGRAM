"""Offline vector-domain controls for IIC, SCAN and DeepCluster objectives.

These methods learn small heads/embedders on a fixed feature matrix. They
are not original image-architecture reproductions and never see semantic
labels. The caller must separate transductive metrics from causal results.
"""
import numpy as np

def _setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples):
    import torch
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or not 2<=k<=len(x)<=max_samples or not x.shape[1] or not np.isfinite(x).all() or min(hidden,epochs,batch_size)<1 or lr<=0:
        raise ValueError("Invalid deep vector control")
    torch.manual_seed(seed)
    if str(device).startswith("cuda") and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    return torch.as_tensor(x,device=device),np.random.default_rng(seed)

def _batches(n,batch_size,rng):
    order=rng.permutation(n)
    return np.array_split(order,int(np.ceil(n/batch_size)))

def iic_loss(p,q,eps=1e-8):
    """Negative MI of paired cluster probabilities, symmetric empirical joint."""
    import torch
    if p.ndim!=2 or p.shape!=q.shape or not len(p):raise ValueError("Matching paired probabilities")
    joint=p.T@q;joint=(joint+joint.T)/2
    joint=joint/joint.sum().clamp_min(eps)
    logj=joint.clamp_min(eps).log()
    row=joint.sum(1,keepdim=True).clamp_min(eps).log()
    col=joint.sum(0,keepdim=True).clamp_min(eps).log()
    return -(joint*(logj-row-col)).sum()

def scan_loss(p,q,entropy_weight=2.,eps=1e-8):
    """Neighbor probability agreement with marginal-entropy regularization."""
    if p.ndim!=2 or p.shape!=q.shape or not len(p) or entropy_weight<0:raise ValueError("Invalid neighbor probabilities")
    import torch
    agreement=-(p*q).sum(1).clamp_min(eps).log().mean()
    marginal=p.mean(0);entropy=-(marginal*marginal.clamp_min(eps).log()).sum()
    return agreement-entropy_weight*entropy

def _head(d,hidden,k,device):
    from torch import nn
    return nn.Sequential(nn.Linear(d,hidden),nn.ReLU(),nn.Linear(hidden,k)).to(device)

def iic_vectors(x,k,hidden=64,epochs=30,batch_size=128,lr=.001,noise=.05,
                seed=42,device="cpu",max_samples=50000):
    import torch
    z,rng=_setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples)
    if noise<=0 or batch_size<2:raise ValueError("IIC needs positive noise and paired minibatches")
    h=_head(z.shape[1],hidden,k,device);opt=torch.optim.Adam(h.parameters(),lr=lr)
    g=torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        for ids in _batches(len(z),batch_size,rng):
            a=z[ids];b=a+noise*torch.randn(a.shape,device=device,dtype=a.dtype,generator=g)
            c=a+noise*torch.randn(a.shape,device=device,dtype=a.dtype,generator=g)
            loss=iic_loss(h(b).softmax(1),h(c).softmax(1))
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():return h(z).argmax(1).cpu().numpy()

def scan_vectors(x,k,hidden=64,epochs=30,batch_size=128,lr=.001,neighbors=5,entropy_weight=2.,
                 seed=42,device="cpu",max_samples=50000):
    import torch
    from sklearn.neighbors import NearestNeighbors
    z,rng=_setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples)
    if not 1<=neighbors<len(z) or entropy_weight<0:raise ValueError("Invalid SCAN neighbors/weight")
    # Fit solely on the supplied frozen feature split. Explicitly exclude self
    # even in tied/duplicate-vector neighborhoods.
    q=NearestNeighbors(n_neighbors=neighbors+1).fit(np.asarray(x)).kneighbors(np.asarray(x),return_distance=False)
    q=np.array([row[row!=i][:neighbors] for i,row in enumerate(q)])
    h=_head(z.shape[1],hidden,k,device);opt=torch.optim.Adam(h.parameters(),lr=lr)
    for _ in range(epochs):
        for ids in _batches(len(z),batch_size,rng):
            other=q[ids,rng.integers(neighbors,size=len(ids))]
            loss=scan_loss(h(z[ids]).softmax(1),h(z[other]).softmax(1),entropy_weight)
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():return h(z).argmax(1).cpu().numpy()

def deepcluster_vectors(x,k,hidden=64,latent=16,epochs=10,inner_epochs=2,batch_size=128,
                        lr=.001,seed=42,device="cpu",max_samples=50000):
    import torch
    from torch import nn
    from sklearn.cluster import KMeans
    z,rng=_setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples)
    if min(latent,inner_epochs)<1:raise ValueError("Invalid DeepCluster embedding/training epochs")
    enc=nn.Sequential(nn.Linear(z.shape[1],hidden),nn.ReLU(),nn.Linear(hidden,latent)).to(device)
    for iteration in range(epochs):
        with torch.no_grad():features=torch.nn.functional.normalize(enc(z),dim=1).cpu().numpy()
        labels=KMeans(k,n_init=10,random_state=seed+iteration).fit_predict(features)
        target=torch.as_tensor(labels,device=device,dtype=torch.long)
        counts=np.bincount(labels,minlength=k)
        weight=torch.as_tensor(np.divide(len(z),np.maximum(1,counts)*k),dtype=z.dtype,device=device)
        # Reset classifier after every re-clustering, since IDs have no fixed meaning.
        h=nn.Linear(latent,k).to(device);opt=torch.optim.Adam(list(enc.parameters())+list(h.parameters()),lr=lr)
        for _ in range(inner_epochs):
            for ids in _batches(len(z),batch_size,rng):
                logits=h(enc(z[ids]));loss=torch.nn.functional.cross_entropy(logits,target[ids],weight=weight)
                opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():features=torch.nn.functional.normalize(enc(z),dim=1).cpu().numpy()
    return KMeans(k,n_init=10,random_state=seed+epochs).fit_predict(features)

ALGORITHMS={n:globals()[n] for n in ("iic_vectors","scan_vectors","deepcluster_vectors")}
