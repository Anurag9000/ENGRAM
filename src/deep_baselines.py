"""Offline DEC/IDEC on supplied vectors, not causal learning.

Autoencoder pretraining and subsequent global target distribution refinement
use the whole selected stream split. No labels or test set are used.
"""
import numpy as np

def dec(x,k,latent=10,hidden=128,pretrain_epochs=20,epochs=30,batch_size=128,
        lr=.001,alpha=1.,reconstruction_weight=0.,seed=42,device="cpu",max_samples=50000):
    import torch
    from torch import nn
    from sklearn.cluster import KMeans
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or not 1<=k<=len(x)<=max_samples or min(latent,hidden,batch_size,pretrain_epochs,epochs)<1 or min(lr,alpha)<=0 or reconstruction_weight<0:
        raise ValueError("Invalid DEC configuration")
    torch.manual_seed(seed)
    z=torch.as_tensor(x,device=device)
    enc=nn.Sequential(nn.Linear(x.shape[1],hidden),nn.ReLU(),nn.Linear(hidden,latent)).to(device)
    decoder=nn.Sequential(nn.Linear(latent,hidden),nn.ReLU(),nn.Linear(hidden,x.shape[1])).to(device)
    opt=torch.optim.Adam(list(enc.parameters())+list(decoder.parameters()),lr=lr)
    rng=np.random.default_rng(seed)
    for _ in range(pretrain_epochs):
        for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/batch_size))):
            a=z[ids];loss=(decoder(enc(a))-a).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():h=enc(z).cpu().numpy()
    centers=nn.Parameter(torch.as_tensor(KMeans(k,n_init=20,random_state=seed).fit(h).cluster_centers_,device=device,dtype=z.dtype))
    opt=torch.optim.Adam(list(enc.parameters())+list(decoder.parameters())+[centers],lr=lr)
    def q(h):
        d=(h[:,None,:]-centers[None,:,:]).square().sum(-1)
        a=(1+d/alpha)**(-(alpha+1)/2)
        return a/a.sum(1,keepdim=True)
    for _ in range(epochs):
        with torch.no_grad():
            prob=q(enc(z));p=prob.square()/prob.sum(0).clamp_min(1e-12)
            p=p/p.sum(1,keepdim=True)
        for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/batch_size))):
            a=z[ids];h=enc(a);prob=q(h)
            loss=torch.nn.functional.kl_div(prob.clamp_min(1e-12).log(),p[ids],reduction="batchmean")
            if reconstruction_weight:loss=loss+reconstruction_weight*(decoder(h)-a).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():return q(enc(z)).argmax(1).cpu().numpy()

def idec(x,k,reconstruction_weight=1.,**kwargs):
    if reconstruction_weight<=0:raise ValueError("IDEC needs positive reconstruction weight")
    return dec(x,k,reconstruction_weight=reconstruction_weight,**kwargs)
