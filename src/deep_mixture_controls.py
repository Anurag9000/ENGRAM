"""Offline vector-domain SwAV and variational deep embedding controls."""
import numpy as np

def balanced_codes(logits,epsilon=.05,iterations=10):
    """Entropic balanced transport between samples and prototype codes."""
    import torch
    if logits.ndim!=2 or min(logits.shape)<1 or epsilon<=0 or iterations<1:raise ValueError("Invalid balancing")
    n,k=logits.shape
    q=(logits.detach()/epsilon).double()
    for _ in range(iterations):
        q=q-torch.logsumexp(q,dim=0,keepdim=True)-np.log(k)
        q=q-torch.logsumexp(q,dim=1,keepdim=True)-np.log(n)
    return (q+np.log(n)).exp().to(logits.dtype)

def swav_vectors(x,k,hidden=64,latent=16,epochs=30,batch_size=128,lr=.001,
                 noise=.05,temperature=.1,epsilon=.05,sinkhorn_iterations=10,seed=42,
                 device="cpu",max_samples=50000):
    import torch
    from torch import nn
    from .deep_cluster_controls import _setup,_batches
    z,rng=_setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples)
    if min(latent,temperature,epsilon,noise)<=0 or batch_size<2:raise ValueError("Invalid SwAV configuration")
    enc=nn.Sequential(nn.Linear(z.shape[1],hidden),nn.ReLU(),nn.Linear(hidden,latent)).to(device)
    prototypes=nn.Parameter(torch.randn(k,latent,device=device))
    opt=torch.optim.Adam(list(enc.parameters())+[prototypes],lr=lr)
    generator=torch.Generator(device=device).manual_seed(seed)
    def forward(a):
        return torch.nn.functional.normalize(enc(a),dim=1)@torch.nn.functional.normalize(prototypes,dim=1).T
    for _ in range(epochs):
        for ids in _batches(len(z),batch_size,rng):
            a=z[ids]
            b=forward(a+noise*torch.randn(a.shape,device=device,generator=generator))
            c=forward(a+noise*torch.randn(a.shape,device=device,generator=generator))
            qb=balanced_codes(b,epsilon,sinkhorn_iterations)
            qc=balanced_codes(c,epsilon,sinkhorn_iterations)
            loss=-.5*((qb*(c/temperature).log_softmax(1)).sum(1).mean()+(qc*(b/temperature).log_softmax(1)).sum(1).mean())
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():return forward(z).argmax(1).cpu().numpy()

def mixture_elbo(x,reconstruction,mean,logvar,logits,centers,log_scale,observation_variance):
    """ELBO with q(z,c|x)=q(z|x)q(c|x), diagonal Gaussian mixture prior."""
    import torch
    if observation_variance<=0:raise ValueError("Positive observation variance")
    log_pi=logits.log_softmax(0)
    lv=log_scale.clamp(-12,12)
    kl=.5*(lv[None,:,:]-logvar[:,None,:]-1+
        (logvar.exp()[:,None,:]+(mean[:,None,:]-centers[None,:,:]).square())/lv.exp()[None,:,:]).sum(2)
    log_q=(log_pi[None,:]-kl).log_softmax(1);q=log_q.exp()
    prior=(q*(kl+log_q-log_pi[None,:])).sum(1)
    recon=.5*((x-reconstruction).square()/observation_variance+np.log(2*np.pi*observation_variance)).sum(1)
    return (recon+prior).mean(),q

def vade_vectors(x,k,hidden=64,latent=8,epochs=30,pretrain_epochs=10,batch_size=128,
                 lr=.001,observation_variance=1.,seed=42,device="cpu",max_samples=50000):
    import torch
    from torch import nn
    from sklearn.mixture import GaussianMixture
    from .deep_cluster_controls import _setup,_batches
    z,rng=_setup(x,k,hidden,epochs,batch_size,lr,seed,device,max_samples)
    if latent<1 or pretrain_epochs<1 or observation_variance<=0:raise ValueError("Invalid VaDE configuration")
    enc=nn.Sequential(nn.Linear(z.shape[1],hidden),nn.ReLU()).to(device)
    mu=nn.Linear(hidden,latent).to(device);lv=nn.Linear(hidden,latent).to(device)
    dec=nn.Sequential(nn.Linear(latent,hidden),nn.ReLU(),nn.Linear(hidden,z.shape[1])).to(device)
    params=list(enc.parameters())+list(mu.parameters())+list(lv.parameters())+list(dec.parameters())
    opt=torch.optim.Adam(params,lr=lr)
    for _ in range(pretrain_epochs):
        for ids in _batches(len(z),batch_size,rng):
            a=z[ids];loss=(dec(mu(enc(a)))-a).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():h=mu(enc(z)).cpu().numpy()
    gm=GaussianMixture(k,covariance_type="diag",random_state=seed,reg_covar=1e-4).fit(h)
    centers=nn.Parameter(torch.as_tensor(gm.means_,device=device,dtype=z.dtype))
    log_scale=nn.Parameter(torch.as_tensor(np.log(gm.covariances_),device=device,dtype=z.dtype))
    logits=nn.Parameter(torch.as_tensor(np.log(gm.weights_),device=device,dtype=z.dtype))
    opt=torch.optim.Adam(params+[centers,log_scale,logits],lr=lr)
    gen=torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        for ids in _batches(len(z),batch_size,rng):
            a=z[ids];h=enc(a);m=mu(h);v=lv(h).clamp(-12,12)
            zz=m+(v/2).exp()*torch.randn(m.shape,device=device,generator=gen)
            loss,_=mixture_elbo(a,dec(zz),m,v,logits,centers,log_scale,observation_variance)
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        h=enc(z);m=mu(h);v=lv(h).clamp(-12,12)
        _,q=mixture_elbo(z,dec(m),m,v,logits,centers,log_scale,observation_variance)
        return q.argmax(1).cpu().numpy()
