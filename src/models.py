"""Frozen model adapter. No automatic model downloads without explicit configuration."""
import numpy as np

class DINO:
    def __init__(self,repo,revision,device="cpu",allow_download=False):
        import torch
        if not revision or revision in ("main","master","resolve_and_record"):
            raise ValueError("Specify immutable DINOv2 git revision")
        if not allow_download:
            raise ValueError("DINO hub requires explicit allow_download=true (or use a separately provisioned local adapter)")
        self.torch=torch
        self.device=device
        self.model=torch.hub.load(repo+":"+revision,"dinov2_vitb14_reg",trust_repo=True).to(device).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        import hashlib
        digest=hashlib.sha256()
        for name,p in self.model.state_dict().items():
            digest.update(name.encode()); digest.update(p.detach().cpu().contiguous().numpy().tobytes())
        self.weight_hash=digest.hexdigest()

    def preprocess(self,images):
        t=self.torch
        x=t.as_tensor(np.asarray(images),device=self.device).permute(0,3,1,2).float()/255
        x=t.nn.functional.interpolate(x,(224,224),mode="bilinear",align_corners=False,antialias=True)
        mean=t.tensor([.485,.456,.406],device=self.device)[None,:,None,None]
        std=t.tensor([.229,.224,.225],device=self.device)[None,:,None,None]
        return (x-mean)/std

    def extract(self,images):
        t=self.torch; norm=t.nn.functional.normalize
        with t.inference_mode():
            x=self.preprocess(images)
            f=self.model.forward_features(x)
            c=norm(f["x_norm_clstoken"],dim=-1)
            p=f["x_norm_patchtokens"]
            m=norm(p.mean(1),dim=-1)
            grid=p.reshape(len(x),16,16,768)
            regional=[norm(grid[:,i:i+8,j:j+8,:].mean((1,2)),dim=-1) for i in (0,8) for j in (0,8)]
            s=norm(t.cat(regional,dim=-1),dim=-1)
            b=norm(t.cat([.55**.5*c,.45**.5*m],dim=-1),dim=-1)
            z=norm(t.cat([.80**.5*b,.20**.5*s],dim=-1),dim=-1)
            return z.cpu().numpy()
