"""Small fixed-architecture generative models with explicit local checkpoints.

These are vector-domain models (images use fixed flattening), not replicas of
large pretrained image generators. PyTorch is imported only when invoked.
"""
import hashlib
from pathlib import Path
import numpy as np

MODES=("autoencoder","vae","normalizing_flow","diffusion","gan")
SOURCES={
    "autoencoder":("embedding","reconstruction_residual","auxiliary_loss","input_gradient"),
    "vae":("embedding","vae_posterior","reconstruction_residual","auxiliary_loss","input_gradient"),
    "normalizing_flow":("embedding","flow_logdet","auxiliary_loss","input_gradient"),
    "diffusion":("embedding","diffusion_score","auxiliary_loss","input_gradient"),
    "gan":("embedding","gan_discriminator","auxiliary_loss","input_gradient")
}
def architecture(spec):
    kind=spec["id"];d=spec["input_dim"];h=spec.get("hidden",64);z=spec.get("latent",16)
    if kind not in MODES or any(not isinstance(v,int) or v<1 for v in (d,h,z)) or d>4096 or h>1024 or z>512:raise ValueError("Invalid bounded generative architecture")
    if kind=="normalizing_flow" and (d<2 or not 1<=spec.get("layers",4)<=16):raise ValueError("Flow needs dimension >=2 and bounded layers")
    if kind=="diffusion" and not 2<=spec.get("steps",100)<=1000:raise ValueError("Invalid diffusion schedule")
    return kind,d,h,z

def build(spec):
    import torch
    from torch import nn
    kind,d,h,z=architecture(spec)
    def mlp(a,b):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if kind in ("autoencoder","vae"):
                self.encoder=mlp(d,z if kind=="autoencoder" else 2*z);self.decoder=mlp(z,d)
            elif kind=="normalizing_flow":
                self.nets=nn.ModuleList([mlp(d,2*d) for _ in range(spec.get("layers",4))])
                self.register_buffer("masks",torch.stack([((torch.arange(d)+i)%2).float() for i in range(len(self.nets))]))
            elif kind=="diffusion":
                self.net=mlp(d+1,d);steps=spec.get("steps",100)
                self.register_buffer("alpha_bar",torch.cumprod(1-torch.linspace(.0001,.02,steps),0))
            else:
                self.generator=mlp(z,d);self.features=nn.Sequential(nn.Linear(d,h),nn.LeakyReLU(.2),nn.Linear(h,z),nn.LeakyReLU(.2))
                self.discriminator=nn.Linear(z,1)
        def flow(self,x,inverse=False):
            ld=torch.zeros(len(x),device=x.device,dtype=x.dtype)
            layers=range(len(self.nets)-1,-1,-1) if inverse else range(len(self.nets))
            for i in layers:
                m=self.masks[i];s,t=self.nets[i](x*m).chunk(2,-1);s=2*torch.tanh(s)*(1-m);t=t*(1-m)
                if inverse:x=x*m+(1-m)*(x-t)*torch.exp(-s);ld=ld-s.sum(1)
                else:x=x*m+(1-m)*(x*torch.exp(s)+t);ld=ld+s.sum(1)
            return x,ld
        def noise_prediction(self,x,t):
            return self.net(torch.cat([x,t[:,None].to(x.dtype)/(len(self.alpha_bar)-1)],1))
        def diffuse(self,x,t,noise):
            a=self.alpha_bar[t,None]
            return a.sqrt()*x+(1-a).sqrt()*noise
        def discriminate(self,x):return self.discriminator(self.features(x)).squeeze(1)
    return Model()

def tensor_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()

class GenerativeEncoder:
    MODES=MODES
    def __init__(self,spec,device="cpu"):
        import torch
        self.spec=dict(spec);self.kind,self.d,_,self.z=architecture(spec)
        if not spec.get("provenance") or not spec.get("checkpoint"):raise ValueError("Checkpoint and documented provenance required")
        self.weight_hash=tensor_hash(spec["checkpoint"])
        if self.weight_hash!=spec.get("sha256"):raise ValueError("Checkpoint SHA256 mismatch")
        self.model=build(spec)
        s=torch.load(spec["checkpoint"],map_location="cpu",weights_only=True)
        if not isinstance(s,dict) or not all(torch.is_tensor(v) for v in s.values()):raise ValueError("Plain tensor checkpoint required")
        self.model.load_state_dict(s,strict=True);self.model.to(device).eval()
        for p in self.model.parameters():p.requires_grad_(False)
        self.device=device
    def preprocess(self,x):
        import torch
        a=np.asarray(x)
        if a.ndim not in (2,4):raise ValueError("Batched vectors or NHWC images")
        z=torch.as_tensor(a,device=self.device,dtype=torch.float32).flatten(1)
        if a.dtype==np.uint8:z=z/255.
        if z.shape[1]!=self.d or not torch.isfinite(z).all():raise ValueError("Input dimension/finite mismatch")
        return z
    def _noise(self,x,seed):
        import torch
        g=torch.Generator(device=x.device).manual_seed(seed)
        # Shared deterministic per-row noise, batch-size invariant.
        return torch.randn((1,x.shape[1]),generator=g,device=x.device,dtype=x.dtype).expand_as(x)
    def outputs(self,x,spec):
        import torch
        m=self.model;kind=self.kind;seed=spec.get("seed",42)
        if kind=="autoencoder":
            z=m.encoder(x);r=m.decoder(z)-x
            return {"embedding":z,"reconstruction_residual":r,"auxiliary_loss":r.square().mean(1)}
        if kind=="vae":
            mu,lv=m.encoder(x).chunk(2,1);lv=lv.clamp(-12,12)
            z=mu+(.5*lv).exp()*self._noise(mu,seed)
            r=m.decoder(mu)-x
            variance=self.spec.get("observation_variance",1.)
            if variance<=0:raise ValueError("Positive observation variance")
            # One fixed-reparameterization-sample negative ELBO; reconstruction
            # residual is separately evaluated at the posterior mean.
            loss=.5*((m.decoder(z)-x).square()/variance+np.log(2*np.pi*variance)).sum(1)+.5*(mu.square()+lv.exp()-lv-1).sum(1)
            return {"embedding":mu,"vae_posterior":torch.cat([mu,lv],1),"reconstruction_residual":r,"auxiliary_loss":loss}
        if kind=="normalizing_flow":
            z,ld=m.flow(x)
            return {"embedding":z,"flow_logdet":ld,"auxiliary_loss":.5*(z.square()+np.log(2*np.pi)).sum(1)-ld}
        if kind=="diffusion":
            t=spec.get("timestep",self.spec.get("timestep",len(m.alpha_bar)//2))
            if not 0<=t<len(m.alpha_bar):raise ValueError("Invalid diffusion timestep")
            ts=torch.full((len(x),),t,dtype=torch.long,device=x.device);eps=self._noise(x,seed)
            pred=m.noise_prediction(m.diffuse(x,ts,eps),ts)
            return {"embedding":pred,"diffusion_score":-pred/(1-m.alpha_bar[t]).sqrt(),"auxiliary_loss":(pred-eps).square().mean(1)}
        logits=m.discriminate(x)
        return {"embedding":m.features(x),"gan_discriminator":logits,"auxiliary_loss":torch.nn.functional.softplus(-logits)}
    def extract(self,images):
        import torch
        with torch.no_grad():return self.outputs(self.preprocess(images),{})["embedding"].cpu().numpy()
    def probe(self,x,spec):
        import torch
        source=spec["source"]
        if source not in SOURCES[self.kind]:raise ValueError("Unsupported generative observable")
        a=self.preprocess(np.asarray(x)[None])
        if source=="input_gradient":
            a=a.detach().requires_grad_(True);v=self.outputs(a,spec)["auxiliary_loss"].sum()
            z=torch.autograd.grad(v,a)[0]
        else:
            with torch.no_grad():z=self.outputs(a,spec)[source]
        return z.detach().cpu().numpy().ravel(),""

def fit_auxiliary(spec,x,epochs=10,batch_size=64,lr=.001,seed=42,device="cpu",max_rows=50000):
    """Offline unlabeled pretraining of the declared small model.
    Input must be a separately provisioned training-only matrix.
    """
    import torch
    from torch.nn import functional as F
    kind,d,h,z=architecture(spec);a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=d or not 1<=len(a)<=max_rows or not np.isfinite(a).all() or min(epochs,batch_size)<1 or lr<=0:raise ValueError("Invalid auxiliary training matrix")
    torch.manual_seed(seed);model=build(spec).to(device).train()
    a=torch.as_tensor(a,dtype=torch.float32,device=device);rng=np.random.default_rng(seed);gen=torch.Generator(device=device).manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=lr);history=[]
    if kind=="gan":
        opt=torch.optim.Adam(list(model.features.parameters())+list(model.discriminator.parameters()),lr=lr)
        gen_opt=torch.optim.Adam(model.generator.parameters(),lr=lr)
    for _ in range(epochs):
        losses=[]
        for idx in np.array_split(rng.permutation(len(a)),int(np.ceil(len(a)/batch_size))):
            b=a[idx]
            if kind=="autoencoder":loss=(model.decoder(model.encoder(b))-b).square().mean()
            elif kind=="vae":
                mu,lv=model.encoder(b).chunk(2,1);lv=lv.clamp(-12,12)
                latent=mu+(.5*lv).exp()*torch.randn(mu.shape,device=device,generator=gen)
                variance=spec.get("observation_variance",1.)
                if variance<=0:raise ValueError("Positive variance")
                loss=.5*((model.decoder(latent)-b).square()/variance+mu.new_tensor(np.log(2*np.pi*variance))).sum(1).mean()+.5*(mu.square()+lv.exp()-lv-1).sum(1).mean()
            elif kind=="normalizing_flow":
                latent,ld=model.flow(b);loss=(.5*(latent.square()+np.log(2*np.pi)).sum(1)-ld).mean()
            elif kind=="diffusion":
                t=torch.randint(len(model.alpha_bar),(len(b),),device=device,generator=gen);eps=torch.randn(b.shape,device=device,generator=gen)
                loss=(model.noise_prediction(model.diffuse(b,t,eps),t)-eps).square().mean()
            else:
                latent=torch.randn((len(b),z),device=device,generator=gen);fake=model.generator(latent)
                loss=F.softplus(-model.discriminate(b)).mean()+F.softplus(model.discriminate(fake.detach())).mean()
                opt.zero_grad();loss.backward();opt.step()
                gl=F.softplus(-model.discriminate(model.generator(latent))).mean()
                gen_opt.zero_grad();gl.backward();gen_opt.step()
                losses.append(float((loss+gl).detach()));continue
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        if not np.isfinite(losses).all():raise FloatingPointError("Nonfinite auxiliary objective")
        history.append(float(np.mean(losses)))
    return model.eval(),history

def train_checkpoint(spec):
    """Train only on an explicit local .npy matrix; never opens runner splits."""
    import torch
    from .utils import atomic_json
    p=Path(spec["output"]);source=Path(spec["training_matrix"])
    if p.exists() or p.with_suffix(".json").exists():raise FileExistsError("Checkpoint output exists")
    if not spec.get("provenance"):raise ValueError("Explicit training data provenance required")
    x=np.load(source,allow_pickle=False)
    from .ssl_models import MODES as SSL,fit_ssl
    from .structured_models import MODES as STRUCTURED,fit_structured
    fit=fit_structured if spec["model"]["id"] in STRUCTURED else fit_ssl if spec["model"]["id"] in SSL else fit_auxiliary
    model,history=fit(spec["model"],x,**spec.get("training",{}))
    p.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),p)
    cfg={**spec["model"],"checkpoint":str(p),"sha256":tensor_hash(p),"provenance":spec["provenance"]}
    atomic_json(p.with_suffix(".json"),{"model":cfg,"training":spec.get("training",{}),"matrix_sha256":tensor_hash(source),"loss":history,
        "note":"Offline pretraining; caller must ensure independent training-only data. Provenance not independently attested."})
    return cfg
