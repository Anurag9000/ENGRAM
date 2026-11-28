"""Image-domain deep clustering controls, distinct from fixed-vector controls.

All methods learn an actual convolutional image encoder, on supplied training
images only. They are transductive, fixed-K research comparators, not online
ENGRAM learners or exact reproductions of published large-model hyperparameters.
PyTorch is imported only on execution.
"""
import numpy as np
from .deep_cluster_controls import iic_loss,scan_loss
from .deep_mixture_controls import balanced_codes,mixture_elbo

METHODS=("deepcluster","swav","iic","scan","vade")

def train_images(images,method,k,hidden=32,latent=16,epochs=10,pretrain_epochs=5,
                 inner_epochs=1,refine_epochs=1,batch_size=64,lr=.001,seed=42,
                 device="cpu",neighbors=5,entropy_weight=2.,confidence=.9,
                 temperature=.1,epsilon=.05,sinkhorn_iterations=10,
                 local_crops=2,observation_variance=.1,max_samples=50000):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestNeighbors
    a=np.asarray(images)
    if (method not in METHODS or a.ndim!=4 or a.shape[-1] not in (1,3)
        or min(a.shape[1:3])<4 or not 2<=k<=len(a)<=max_samples
        or min(hidden,latent,epochs,pretrain_epochs,inner_epochs,batch_size,sinkhorn_iterations)<1
        or batch_size<2 or refine_epochs<0 or local_crops<0 or min(lr,temperature,epsilon,observation_variance)<=0
        or not 0<confidence<=1 or entropy_weight<0 or not np.isfinite(a).all()):
        raise ValueError("Invalid deep image configuration")
    if a.dtype==np.uint8:a=a.astype(np.float32)/255.
    else:a=a.astype(np.float32)
    if np.any(a<0) or np.any(a>1):raise ValueError("Expected RGB/grayscale values in [0,1] or uint8")
    if str(device).startswith("cuda") and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    data=torch.from_numpy(np.ascontiguousarray(a.transpose(0,3,1,2)))
    n,c,h,w=data.shape
    enc=nn.Sequential(nn.Conv2d(c,hidden,3,padding=1),nn.ReLU(),
                      nn.Conv2d(hidden,hidden,3,stride=2,padding=1),nn.ReLU(),
                      nn.Conv2d(hidden,2*hidden,3,stride=2,padding=1),nn.ReLU(),
                      nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
                      nn.Linear(8*hidden,latent)).to(device)
    gen=torch.Generator(device=device).manual_seed(seed)
    losses=[];head=None;extras={}
    def batches():
        order=rng.permutation(n)
        return [i for i in np.array_split(order,int(np.ceil(n/batch_size))) if len(i)]
    def batch(ids):return data[ids].to(device)
    def augment(x,local=False):
        # Per-example seeded spatial crop, resize, flip and intensity jitter.
        out=[]
        for v in x:
            scale=rng.uniform(.35,.65) if local else rng.uniform(.7,1.)
            hh=max(2,int(h*scale));ww=max(2,int(w*scale))
            i=int(rng.integers(h-hh+1));j=int(rng.integers(w-ww+1))
            u=v[:,i:i+hh,j:j+ww]
            if rng.random()<.5:u=u.flip(-1)
            u=F.interpolate(u[None],size=(h,w),mode="bilinear",align_corners=False)[0]
            out.append((u*float(rng.uniform(.8,1.2))+float(rng.uniform(-.05,.05))).clamp(0,1))
        return torch.stack(out)
    def step(opt,loss):
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite deep clustering loss")
        opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
    def extract(fn):
        with torch.no_grad():
            return torch.cat([fn(batch(np.arange(i,min(n,i+batch_size)))).detach().cpu()
                              for i in range(0,n,batch_size)])
    def embeddings():return extract(lambda x:F.normalize(enc(x),dim=1)).numpy()
    if method=="deepcluster":
        for epoch in range(epochs):
            labels=KMeans(k,n_init=5,random_state=seed+epoch).fit_predict(embeddings())
            target=torch.as_tensor(labels,device=device,dtype=torch.long)
            counts=np.bincount(labels,minlength=k)
            weights=torch.as_tensor(n/np.maximum(1,counts)/k,dtype=torch.float32,device=device)
            head=nn.Linear(latent,k).to(device)
            opt=torch.optim.Adam(list(enc.parameters())+list(head.parameters()),lr=lr)
            for _ in range(inner_epochs):
                for ids in batches():step(opt,F.cross_entropy(head(enc(augment(batch(ids)))),target[ids],weight=weights))
        labels=KMeans(k,n_init=5,random_state=seed+epochs).fit_predict(embeddings())
    elif method=="swav":
        prototypes=nn.Parameter(torch.randn(k,latent,device=device,generator=gen))
        opt=torch.optim.Adam(list(enc.parameters())+[prototypes],lr=lr)
        def logits(x):return F.normalize(enc(x),dim=1)@F.normalize(prototypes,dim=1).T
        for _ in range(epochs):
            for ids in batches():
                if len(ids)<2:continue
                x=batch(ids);views=[logits(augment(x)) for _ in range(2)]
                views += [logits(augment(x,True)) for _ in range(local_crops)]
                terms=[]
                for j in range(2):
                    q=balanced_codes(views[j],epsilon,sinkhorn_iterations)
                    for i,v in enumerate(views):
                        if i!=j:terms.append(-(q*(v/temperature).log_softmax(1)).sum(1).mean())
                step(opt,torch.stack(terms).mean())
        labels=extract(logits).argmax(1).numpy()
        extras["prototypes"]=prototypes.detach().cpu()
    elif method=="iic":
        head=nn.Linear(latent,k).to(device)
        opt=torch.optim.Adam(list(enc.parameters())+list(head.parameters()),lr=lr)
        for _ in range(epochs):
            for ids in batches():
                if len(ids)<2:continue
                x=batch(ids)
                step(opt,iic_loss(head(enc(augment(x))).softmax(1),head(enc(augment(x))).softmax(1)))
        labels=extract(lambda x:head(enc(x))).argmax(1).numpy()
    elif method=="scan":
        if not 1<=neighbors<n:raise ValueError("Invalid SCAN neighbor count")
        # Stage 1: contrastive image representation learning.
        projector=nn.Sequential(nn.Linear(latent,latent),nn.ReLU(),nn.Linear(latent,latent)).to(device)
        opt=torch.optim.Adam(list(enc.parameters())+list(projector.parameters()),lr=lr)
        for _ in range(pretrain_epochs):
            for ids in batches():
                if len(ids)<2:continue
                x=batch(ids);m=len(ids)
                z=F.normalize(projector(enc(torch.cat([augment(x),augment(x)]))),dim=1)
                sim=z@z.T/temperature
                sim=sim.masked_fill(torch.eye(2*m,dtype=torch.bool,device=device),-torch.inf)
                target=(torch.arange(2*m,device=device)+m)%(2*m)
                step(opt,F.cross_entropy(sim,target))
        # Stage 2: neighbor discovery using the independently learned image features.
        features=embeddings()
        raw=NearestNeighbors(n_neighbors=neighbors+1).fit(features).kneighbors(features,return_distance=False)
        near=np.array([row[row!=i][:neighbors] for i,row in enumerate(raw)])
        head=nn.Linear(latent,k).to(device)
        opt=torch.optim.Adam(head.parameters(),lr=lr)
        for _ in range(epochs):
            for ids in batches():
                other=near[ids,rng.integers(neighbors,size=len(ids))]
                with torch.no_grad():z1=enc(augment(batch(ids)));z2=enc(augment(batch(other)))
                step(opt,scan_loss(head(z1).softmax(1),head(z2).softmax(1),entropy_weight))
        # Stage 3: confidence-gated self-label refinement, no semantic labels.
        opt=torch.optim.Adam(list(enc.parameters())+list(head.parameters()),lr=lr)
        accepted=0
        for _ in range(refine_epochs):
            for ids in batches():
                x=batch(ids)
                with torch.no_grad():conf,target=head(enc(x)).softmax(1).max(1)
                mask=conf>=confidence;accepted+=int(mask.sum())
                if mask.any():step(opt,F.cross_entropy(head(enc(augment(x)))[mask],target[mask]))
        labels=extract(lambda x:head(enc(x))).argmax(1).numpy()
        extras["refinement_accepted"]=accepted
    else:
        # Convolutional variational encoder + image decoder and trainable GMM prior.
        mu=nn.Linear(latent,latent).to(device);lv=nn.Linear(latent,latent).to(device)
        dec=nn.Sequential(nn.Linear(latent,hidden*4),nn.ReLU(),
                          nn.Linear(hidden*4,c*h*w),nn.Sigmoid()).to(device)
        params=list(enc.parameters())+list(mu.parameters())+list(lv.parameters())+list(dec.parameters())
        opt=torch.optim.Adam(params,lr=lr)
        for _ in range(pretrain_epochs):
            for ids in batches():
                x=batch(ids);step(opt,F.mse_loss(dec(mu(enc(x))),x.flatten(1)))
        features=extract(lambda x:mu(enc(x))).numpy()
        gm=GaussianMixture(k,covariance_type="diag",random_state=seed,reg_covar=1e-4).fit(features)
        centers=nn.Parameter(torch.as_tensor(gm.means_,device=device,dtype=torch.float32))
        log_scale=nn.Parameter(torch.as_tensor(np.log(gm.covariances_),device=device,dtype=torch.float32))
        prior_logits=nn.Parameter(torch.as_tensor(np.log(gm.weights_),device=device,dtype=torch.float32))
        opt=torch.optim.Adam(params+[centers,log_scale,prior_logits],lr=lr)
        for _ in range(epochs):
            for ids in batches():
                x=batch(ids);z=enc(x);m=mu(z);v=lv(z).clamp(-12,12)
                sampled=m+(v/2).exp()*torch.randn(m.shape,device=device,generator=gen)
                loss,_=mixture_elbo(x.flatten(1),dec(sampled),m,v,prior_logits,centers,log_scale,observation_variance)
                step(opt,loss)
        def posterior(x):
            z=enc(x);m=mu(z);v=lv(z).clamp(-12,12)
            return mixture_elbo(x.flatten(1),dec(m),m,v,prior_logits,centers,log_scale,observation_variance)[1]
        labels=extract(posterior).argmax(1).numpy()
        extras.update(mu=mu.state_dict(),logvar=lv.state_dict(),decoder=dec.state_dict(),
                      centers=centers.detach().cpu(),log_scale=log_scale.detach().cpu(),
                      prior_logits=prior_logits.detach().cpu())
    if not losses:raise ValueError("No optimization steps; choose a suitable batch size")
    state={"encoder":{k:v.detach().cpu() for k,v in enc.state_dict().items()}}
    if head is not None:state["head"]={k:v.detach().cpu() for k,v in head.state_dict().items()}
    def cpu(v):
        return {k:cpu(x) for k,x in v.items()} if isinstance(v,dict) else v.detach().cpu() if torch.is_tensor(v) else v
    state.update(cpu(extras))
    return {"assignments":np.asarray(labels,dtype=np.int64),"losses":losses,"state":state}

def image_partition(x,method,**params):
    return train_images(x,method,**params)["assignments"]
