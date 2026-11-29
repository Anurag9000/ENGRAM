"""Frozen model adapter. No automatic model downloads without explicit configuration."""
import numpy as np

class DINO:
    def __init__(self,repo,revision,device="cpu",allow_download=False):
        import torch
        import re
        if not isinstance(revision,str) or re.fullmatch(r"[0-9a-fA-F]{40}",revision) is None:
            raise ValueError("Specify a full immutable DINOv2 git commit SHA")
        if not allow_download:
            raise ValueError("DINO hub requires explicit allow_download=true (or use a separately provisioned local adapter)")
        self.torch=torch
        self.device=device
        self.model=torch.hub.load(repo+":"+revision,"dinov2_vitb14_reg",trust_repo=True,skip_validation=True).to(device).eval()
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

    def probe(self,image,spec):
        """Pointwise frozen ViT probe. Tensor rows correspond to declared token axes."""
        import torch
        source=spec["source"]
        if source=="embedding": return self.extract(np.asarray(image)[None])[0],""
        x=self.preprocess(np.asarray(image)[None])
        from .parameter_geometry import PARAMETER_SOURCES,feature_parameter_probe
        if source in PARAMETER_SOURCES:
            bank=getattr(self,"observation_bank",None)
            def sketch_cache(descriptor,compute):
                values,_=bank.get(image,descriptor,lambda:(tuple(v.detach().cpu().numpy() for v in compute()),""))
                return tuple(torch.as_tensor(v,device=x.device) for v in values)
            return feature_parameter_probe(self.model,x,spec,"dino",sketch_cache=sketch_cache if bank is not None else None)
        from .neural_probes_extra import FORWARD_SOURCES,module_probe,attention_probability_gradient,token_parameter_gradients
        if source in FORWARD_SOURCES:
            def rows(a):
                if a.ndim!=3 or a.shape[0]!=1:raise ValueError("Expected ViT token rows")
                return a[0],"vit_tokens"
            return module_probe(self.model,self.model.forward_features,x,spec,rows)
        if source=="attention_gradient":
            from .objectives import pair_objective,augment_input
            f=lambda z:self.model.forward_features(z)["x_norm_clstoken"]
            with torch.no_grad():target=f(augment_input(x,spec.get("augmentation"))).detach()
            return attention_probability_gradient(self.model,f,x,spec,lambda y:pair_objective(y,target,spec.get("objective")).sum())
        if source=="per_token_gradient":
            return token_parameter_gradients(self.model,lambda z:self.model.forward_features(z)["x_norm_patchtokens"],x,spec)
        if source in ("patch_tokens","cls_token","register_tokens"):
            import os
            keys={"patch_tokens":"x_norm_patchtokens","cls_token":"x_norm_clstoken","register_tokens":"x_norm_regtokens"}
            bank=getattr(self,"observation_bank",None)
            if bank is not None and os.environ.get("ENGRAM_OMEGA")=="1" and set(spec)=={"source"}:
                def compute():
                    with torch.no_grad():
                        f=self.model.forward_features(x)
                    return tuple(f[k][0].detach().cpu().numpy() for k in keys.values()),""
                values,_=bank.get(image,{"type":"omega_exact_token_tuple","keys":list(keys.values())},compute)
                return values[list(keys).index(source)],"patch_tokens" if source=="patch_tokens" else ""
            with torch.no_grad():
                f=self.model.forward_features(x)
            return f[keys[source]][0].detach().cpu().numpy(),"patch_tokens" if source=="patch_tokens" else ""
        if source in ("activation","preactivation","qkv","attention","firing_mask","topk_activation"):
            values=[]
            module=self.model.get_submodule(spec["module"])
            if source=="preactivation":
                handle=module.register_forward_pre_hook(lambda m,a:values.append(a[0].detach()))
            else:
                handle=module.register_forward_hook(lambda m,a,o:values.append(o.detach()))
            try:
                with torch.no_grad(): self.model.forward_features(x)
            finally: handle.remove()
            if len(values)!=1: raise ValueError("Probe module did not execute exactly once")
            a=values[0]
            if a.ndim!=3 or a.shape[0]!=1: raise ValueError("Expected batch/token/feature tensor")
            if source=="attention":
                heads=spec["heads"]; head=spec.get("head",0)
                if a.shape[-1]%(3*heads) or not 0<=head<heads: raise ValueError("Invalid QKV/heads")
                q,k,v=a.reshape(1,a.shape[1],3,heads,-1).permute(2,0,3,1,4)
                scores=(q[0,head]@k[0,head].T)/(q.shape[-1]**.5)
                return scores.softmax(-1).cpu().numpy(),""
            if source=="qkv":
                if a.shape[-1]%3: raise ValueError("QKV projection required")
                part={"q":0,"k":1,"v":2}[spec.get("part","q")]
                a=a.chunk(3,dim=-1)[part]
            if source=="firing_mask":a=(a>spec.get("threshold",0.)).float()
            if source=="topk_activation":
                k=spec.get("k",8)
                if not 1<=k<=a.shape[-1]:raise ValueError("Invalid top-k")
                a=torch.topk(a,k,dim=-1).values
            return a[0].cpu().numpy(),"vit_tokens"
        if source in ("activation_gradient","preactivation_gradient","gradient_times_activation",
                      "hessian_trace","hessian_spectrum","jacobian_frobenius","integrated_gradients","perturbation_response","qkv_gradient"):
            from .objectives import pair_objective,augment_input
            from . import neural_geometry as ng
            from .representations import countsketch
            # Fixed detached augmented reference; derivative is with respect to
            # the original observation only, unlike symmetric consistency probes.
            with torch.no_grad():
                target=self.model.forward_features(augment_input(x,spec.get("augmentation")))["x_norm_clstoken"].detach()
            f=lambda z:self.model.forward_features(z)["x_norm_clstoken"]
            loss=lambda z:pair_objective(f(z),target,spec.get("objective")).sum()
            if source in ("activation_gradient","preactivation_gradient","gradient_times_activation","qkv_gradient"):
                a,g=ng.activation_gradient(self.model,f,x,spec["module"],
                                            lambda out:pair_objective(out,target,spec.get("objective")).sum(),pre=source=="preactivation_gradient")
                if a.ndim!=3 or a.shape[0]!=1:raise ValueError("Expected token-valued module")
                out=a*g if source=="gradient_times_activation" else g
                if source=="qkv_gradient":
                    if out.shape[-1]%3:raise ValueError("Select QKV projection module")
                    out=out.chunk(3,dim=-1)[{"q":0,"k":1,"v":2}[spec.get("part","q")]]
                return out[0].cpu().numpy(),"vit_tokens"
            if source=="hessian_trace":
                out=ng.hessian_trace(loss,x,spec.get("probes",8),spec.get("seed",42)).reshape(1)
            elif source=="hessian_spectrum":
                nodes,weights=ng.hessian_spectrum(loss,x,spec.get("steps",8),spec.get("seed",42))
                # Fixed-size weighted moments of the quadrature spectral measure.
                out=torch.stack([(weights*nodes.pow(i)).sum() for i in range(1,spec.get("moments",4)+1)])
            elif source=="jacobian_frobenius":
                out=ng.jacobian_frobenius2(f,x,spec.get("probes",8),spec.get("seed",42)).reshape(1)
            elif source=="integrated_gradients":
                out=ng.integrated_gradients(loss,x,steps=spec.get("steps",16)).flatten()
            else:
                scale=spec.get("scale",.01)
                if scale<=0:raise ValueError("Positive perturbation scale")
                with torch.no_grad():
                    out=(f(x+scale*ng._rademacher(x,spec.get("seed",42)))-f(x)).flatten()
            arr=out.detach().cpu().float().numpy()
            if "sketch" in spec:arr=countsketch(arr,spec["sketch"],spec.get("seed",0))
            return arr,""
        if source in ("consistency_loss","auxiliary_loss","input_gradient","parameter_gradient","gradient_times_weight","layer_gradient_flow"):
            from .objectives import pair_objective,augment_input
            from .representations import countsketch
            selected=[]; old=[]
            if source=="input_gradient": x=x.detach().requires_grad_(True)
            if source in ("parameter_gradient","gradient_times_weight","layer_gradient_flow"):
                ps=dict(self.model.named_parameters())
                selected=[ps[name] for name in spec["parameters"]]
                if not selected: raise ValueError("Select parameters explicitly")
                old=[p.requires_grad for p in selected]
                for p in selected: p.requires_grad_(True)
            try:
                # Fixed deterministic horizontal flip, no labels and no updates.
                a=self.model.forward_features(x)["x_norm_clstoken"]
                b=self.model.forward_features(augment_input(x,spec.get("augmentation")))["x_norm_clstoken"]
                if spec.get("detach_target",False):b=b.detach()
                loss=pair_objective(a,b,spec.get("objective")).sum()
                if source in ("consistency_loss","auxiliary_loss"): return np.array([float(loss.detach().cpu())]),""
                gs=torch.autograd.grad(loss,[x] if source=="input_gradient" else selected)
                if source=="layer_gradient_flow":return np.array([float(g.norm().detach().cpu()) for g in gs]),""
                if source=="gradient_times_weight":gs=[g*p for g,p in zip(gs,selected)]
                vectors=[g.detach().cpu().float().numpy().ravel() for g in gs]
                arr=np.concatenate(vectors)
                if "sketch" in spec: arr=countsketch(arr,spec["sketch"],spec.get("seed",0))
                return arr,""
            finally:
                for p,flag in zip(selected,old): p.requires_grad_(flag)
        raise ValueError("Unsupported neural source "+source)
