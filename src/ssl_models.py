"""Local vector SSL objectives and checkpoint-compatible encoders.

These are small vector-domain controls, not canonical ImageNet backbone
reproductions. Masked reconstruction uses feature masks, not image patches.
"""
import copy
import numpy as np
from .generative_models import GenerativeEncoder,tensor_hash

MODES=("simclr","moco","byol","vicreg","barlow_twins","mae")
SOURCES={k:("embedding","auxiliary_loss","input_gradient") for k in MODES}
SOURCES["mae"]+=("reconstruction_residual",)

def architecture(spec):
    k=spec["id"];d=spec["input_dim"];h=spec.get("hidden",64);z=spec.get("latent",16)
    if k not in MODES or any(not isinstance(v,int) or v<1 for v in (d,h,z)) or d>4096 or h>1024 or z>512:raise ValueError("Bounded vector SSL specification")
    return k,d,h,z

def build(spec):
    from torch import nn
    k,d,h,z=architecture(spec)
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=nn.Sequential(nn.Linear(d if k!="mae" else 2*d,h),nn.SiLU(),nn.Linear(h,z))
            if k=="mae":self.decoder=nn.Sequential(nn.Linear(z,h),nn.SiLU(),nn.Linear(h,d))
            else:
                self.projector=nn.Sequential(nn.Linear(z,h),nn.SiLU(),nn.Linear(h,z))
                if k=="byol":self.predictor=nn.Sequential(nn.Linear(z,h),nn.SiLU(),nn.Linear(h,z))
        def encode(self,x,mask=None):
            import torch
            if k=="mae":
                if mask is None:mask=torch.ones_like(x)
                x=torch.cat([x*mask,mask],1)
            return self.encoder(x)
        def forward(self,x):return self.encode(x)
    return Model()

def simclr_loss(a,b,temperature=.2):
    import torch
    from torch.nn import functional as F
    if temperature<=0 or a.shape!=b.shape or a.ndim!=2 or len(a)<2:raise ValueError("Aligned SSL batch and positive temperature")
    n=len(a);z=F.normalize(torch.cat([a,b]),dim=1)
    q=z@z.T/temperature;q=q.masked_fill(torch.eye(2*n,dtype=torch.bool,device=z.device),-torch.inf)
    return F.cross_entropy(q,(torch.arange(2*n,device=z.device)+n)%(2*n))

def vicreg_loss(a,b,invariance=25.,variance=25.,covariance=1.,epsilon=1e-4):
    import torch
    if a.shape!=b.shape or a.ndim!=2 or len(a)<2 or min(invariance,variance,covariance)<0 or epsilon<=0:raise ValueError("Invalid VICReg")
    def reg(z):
        c=z-z.mean(0);S=c.T@c/(len(z)-1);std=(S.diag()+epsilon).sqrt()
        return (1-std).relu().mean(),(S.square().sum()-S.diag().square().sum())/z.shape[1]
    va,ca=reg(a);vb,cb=reg(b)
    return invariance*(a-b).square().mean()+variance*(va+vb)/2+covariance*(ca+cb)

def barlow_loss(a,b,offdiag=.005,epsilon=1e-5):
    if a.shape!=b.shape or a.ndim!=2 or len(a)<2 or offdiag<0 or epsilon<=0:raise ValueError("Invalid Barlow Twins")
    def norm(z):
        z=z-z.mean(0);return z/(z.square().mean(0)+epsilon).sqrt()
    c=norm(a).T@norm(b)/len(a);d=c.diag()
    return (d-1).square().sum()+offdiag*(c.square().sum()-d.square().sum())

def augment(x,g,noise=.05,drop=.1):
    import torch
    if noise<0 or not 0<=drop<1:raise ValueError("Invalid vector augmentation")
    mask=(torch.rand(x.shape,device=x.device,generator=g)>=drop).to(x.dtype)
    return x*mask+noise*torch.randn(x.shape,device=x.device,generator=g,dtype=x.dtype)

def fit_ssl(spec,x,epochs=10,batch_size=64,lr=.001,seed=42,device="cpu",max_rows=50000):
    import torch
    from torch.nn import functional as F
    k,d,h,z=architecture(spec);x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=d or not 2<=len(x)<=max_rows or not np.isfinite(x).all() or epochs<1 or batch_size<2 or lr<=0:raise ValueError("Invalid SSL training matrix")
    torch.manual_seed(seed);m=build(spec).to(device);g=torch.Generator(device=device).manual_seed(seed)
    target=copy.deepcopy(m).eval() if k in ("moco","byol") else None
    if target:
        for p in target.parameters():p.requires_grad_(False)
    momentum=spec.get("momentum",.99);temp=spec.get("temperature",.2);queue_size=spec.get("queue_size",256)
    if not 0<=momentum<1 or temp<=0 or not 2<=queue_size<=65536:raise ValueError("Invalid momentum/queue/temperature")
    queue=F.normalize(torch.randn((queue_size,z),generator=g,device=device),dim=1) if k=="moco" else None
    x=torch.tensor(x,device=device,dtype=torch.float32);opt=torch.optim.Adam(m.parameters(),lr=lr);rng=np.random.default_rng(seed);trace=[]
    for _ in range(epochs):
        losses=[]
        for idx in np.array_split(rng.permutation(len(x)),min(len(x)//2,int(np.ceil(len(x)/batch_size)))):
            b=x[idx]
            if k=="mae":
                ratio=spec.get("mask_ratio",.5)
                if not 0<ratio<1:raise ValueError("Mask ratio")
                mask=(torch.rand(b.shape,device=device,generator=g)>ratio).to(b.dtype)
                mask[:,0]=0
                loss=((m.decoder(m.encode(b,mask))-b).square()*(1-mask)).sum()/(1-mask).sum()
            else:
                a=augment(b,g,spec.get("noise",.05),spec.get("drop",.1));v=augment(b,g,spec.get("noise",.05),spec.get("drop",.1))
                p=m.projector(m.encode(a));q=m.projector(m.encode(v))
                if k=="simclr":loss=simclr_loss(p,q,temp)
                elif k=="vicreg":loss=vicreg_loss(p,q)
                elif k=="barlow_twins":loss=barlow_loss(p,q)
                elif k=="byol":
                    with torch.no_grad():ta=target.projector(target.encode(a));tv=target.projector(target.encode(v))
                    loss=2-F.cosine_similarity(m.predictor(p),tv).mean()-F.cosine_similarity(m.predictor(q),ta).mean()
                else:
                    with torch.no_grad():key=F.normalize(target.projector(target.encode(v)),dim=1)
                    query=F.normalize(p,dim=1)
                    logits=torch.cat([(query*key).sum(1,keepdim=True),query@queue.T],1)/temp
                    loss=F.cross_entropy(logits,torch.zeros(len(b),dtype=torch.long,device=device))
            opt.zero_grad();loss.backward();opt.step()
            if target:
                with torch.no_grad():
                    for tp,p in zip(target.parameters(),m.parameters()):tp.mul_(momentum).add_(p,alpha=1-momentum)
            if k=="moco":queue=torch.cat([queue,key.detach()],0)[-queue_size:]
            losses.append(float(loss.detach()))
        if not np.isfinite(losses).all():raise FloatingPointError("Nonfinite SSL objective")
        trace.append(float(np.mean(losses)))
    return m.eval(),trace

class SSLEncoder(GenerativeEncoder):
    def __init__(self,spec,device="cpu"):
        import torch
        self.spec=dict(spec);self.kind,self.d,_,self.z=architecture(spec)
        if not spec.get("provenance") or not spec.get("checkpoint"):raise ValueError("Checkpoint provenance required")
        self.weight_hash=tensor_hash(spec["checkpoint"])
        if self.weight_hash!=spec.get("sha256"):raise ValueError("Checkpoint SHA256 mismatch")
        self.model=build(spec)
        state=torch.load(spec["checkpoint"],map_location="cpu",weights_only=True)
        if not isinstance(state,dict) or not all(torch.is_tensor(v) for v in state.values()):raise ValueError("Plain tensor checkpoint required")
        self.model.load_state_dict(state);self.model.to(device).eval();self.device=device
        for p in self.model.parameters():p.requires_grad_(False)
    def outputs(self,x,spec):
        import torch
        from torch.nn import functional as F
        m=self.model;z=m.encode(x);g=torch.Generator(device=x.device).manual_seed(spec.get("seed",42))
        if self.kind=="mae":
            mask=torch.ones_like(x);mask[:,::2]=0
            residual=m.decoder(m.encode(x,mask))-x
            return {"embedding":z,"reconstruction_residual":residual,"auxiliary_loss":(residual.square()*(1-mask)).sum(1)/(1-mask).sum(1)}
        # Pointwise extraction uses consistency, not a fake batch SSL objective.
        y=augment(x,g,self.spec.get("noise",.05),self.spec.get("drop",.1))
        return {"embedding":z,"auxiliary_loss":1-F.cosine_similarity(z,m.encode(y),dim=1)}
    def probe(self,x,spec):
        import torch
        source=spec["source"]
        if source not in SOURCES[self.kind]:raise ValueError("Unsupported SSL observable")
        a=self.preprocess(np.asarray(x)[None])
        if source=="input_gradient":
            a=a.detach().requires_grad_(True);z=torch.autograd.grad(self.outputs(a,spec)["auxiliary_loss"].sum(),a)[0]
        else:
            with torch.no_grad():z=self.outputs(a,spec)[source]
        return z.detach().cpu().numpy().ravel(),""
