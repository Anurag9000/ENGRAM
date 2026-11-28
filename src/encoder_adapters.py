"""Local frozen SSL checkpoint adapters.

Checkpoints must be provisioned by the experimenter, with recorded file hash,
source and training provenance. This module cannot attest to label-free
pretraining from a filename. Only plain tensor state dictionaries are loaded.
"""
import hashlib
from pathlib import Path
import numpy as np

class LocalEncoder:
    MODES=("resnet_ssl","vit_ssl")
    def __init__(self,spec,device="cpu"):
        import torch
        from torchvision import models
        self.torch=torch;self.device=device;self.id=spec["id"]
        if not spec.get("provenance"):raise ValueError("Document checkpoint source/training provenance")
        path=Path(spec["checkpoint"]);h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1048576),b""):h.update(block)
        if h.hexdigest()!=spec["sha256"]:raise ValueError("Checkpoint SHA256 mismatch")
        self.weight_hash=h.hexdigest()
        if self.id=="resnet_ssl":
            arch=spec.get("architecture","resnet18")
            if arch not in ("resnet18","resnet50"):raise ValueError("Unsupported ResNet")
            model=getattr(models,arch)(weights=None)
            model.fc=torch.nn.Identity()
        elif self.id=="vit_ssl":
            arch=spec.get("architecture","vit_b_16")
            if arch!="vit_b_16":raise ValueError("Unsupported ViT")
            model=models.vit_b_16(weights=None);model.heads=torch.nn.Identity()
        else:raise ValueError("Unknown local encoder")
        state=torch.load(path,map_location="cpu",weights_only=True)
        if not isinstance(state,dict) or not all(torch.is_tensor(x) for x in state.values()):
            raise ValueError("Expected a plain state dictionary without classifier")
        model.load_state_dict(state,strict=True)
        self.model=model.to(device).eval()
        for p in model.parameters():p.requires_grad_(False)
        self.size=spec.get("image_size",224)
        self.mean=spec.get("mean",[.485,.456,.406]);self.std=spec.get("std",[.229,.224,.225])
        if self.size<1 or len(self.mean)!=3 or len(self.std)!=3 or min(self.std)<=0:raise ValueError("Invalid preprocessing")
        if self.id=="vit_ssl" and self.size!=224:raise ValueError("This torchvision ViT expects 224")
    def preprocess(self,images):
        t=self.torch;x=t.as_tensor(np.asarray(images),device=self.device).permute(0,3,1,2).float()/255
        x=t.nn.functional.interpolate(x,(self.size,self.size),mode="bilinear",align_corners=False,antialias=True)
        return (x-t.tensor(self.mean,device=self.device)[None,:,None,None])/t.tensor(self.std,device=self.device)[None,:,None,None]
    def extract(self,images):
        t=self.torch
        with t.inference_mode():return t.nn.functional.normalize(self.model(self.preprocess(images)),dim=-1).cpu().numpy()
    def _rows(self,a):
        if a.ndim==4 and a.shape[0]==1:
            # Align spatial rows only when grid dimensions match.
            return a[0].permute(1,2,0).reshape(-1,a.shape[1]),f"cnn_grid_{a.shape[2]}x{a.shape[3]}"
        if a.ndim==3 and a.shape[0]==1:return a[0],f"vit_tokens_{a.shape[1]}"
        raise ValueError("Select spatial/token-valued module")
    def probe(self,image,spec):
        import torch
        from .objectives import pair_objective,augment_input
        from .neural_geometry import activation_gradient
        from .representations import countsketch
        source=spec["source"]
        if source=="embedding":return self.extract(np.asarray(image)[None])[0],""
        x=self.preprocess(np.asarray(image)[None])
        from .parameter_geometry import PARAMETER_SOURCES,feature_parameter_probe
        if source in PARAMETER_SOURCES:return feature_parameter_probe(self.model,x,spec)
        from .neural_probes_extra import FORWARD_SOURCES,module_probe
        if source in FORWARD_SOURCES:return module_probe(self.model,self.model,x,spec,self._rows)
        if source in ("activation","preactivation","firing_mask","topk_activation","cnn_channel_gram","cnn_spatial_gram"):
            values=[];layer=self.model.get_submodule(spec["module"])
            h=layer.register_forward_pre_hook(lambda m,a:values.append(a[0].detach())) if source=="preactivation" else layer.register_forward_hook(lambda m,a,o:values.append(o.detach()))
            try:
                with torch.no_grad():self.model(x)
            finally:h.remove()
            if len(values)!=1:raise ValueError("Exactly one module invocation required")
            a,align=self._rows(values[0])
            if source=="firing_mask":a=(a>spec.get("threshold",0.)).float()
            if source=="topk_activation":a=torch.topk(a,spec.get("k",8),dim=-1).values
            if source in ("cnn_channel_gram","cnn_spatial_gram"):
                if self.id!="resnet_ssl":raise ValueError("CNN only")
                if source=="cnn_channel_gram":a=a.T@a/len(a)
                else:
                    if len(a)>spec.get("max_rows",1024):raise ValueError("Spatial Gram cap")
                    a=a@a.T/a.shape[1]
                align=""
            return a.cpu().numpy(),align
        with torch.no_grad():target=self.model(augment_input(x,spec.get("augmentation"))).detach()
        objective=lambda y:pair_objective(y,target,spec.get("objective")).sum()
        if source in ("activation_gradient","preactivation_gradient","gradient_times_activation"):
            a,g=activation_gradient(self.model,self.model,x,spec["module"],objective,pre=source=="preactivation_gradient")
            z,align=self._rows(a*g if source=="gradient_times_activation" else g)
            return z.cpu().numpy(),align
        if source in ("consistency_loss","auxiliary_loss"):return np.array([float(objective(self.model(x)).detach().cpu())]),""
        if source in ("input_gradient","parameter_gradient","gradient_times_weight","layer_gradient_flow"):
            selected=[];old=[]
            if source=="input_gradient":x=x.detach().requires_grad_(True)
            else:
                ps=dict(self.model.named_parameters());selected=[ps[n] for n in spec["parameters"]];old=[p.requires_grad for p in selected]
                if not selected:raise ValueError("Select parameters")
                for p in selected:p.requires_grad_(True)
            try:
                gs=torch.autograd.grad(objective(self.model(x)),[x] if source=="input_gradient" else selected)
                if source=="layer_gradient_flow":return np.array([float(g.norm().detach().cpu()) for g in gs]),""
                if source=="gradient_times_weight":gs=[g*p for g,p in zip(gs,selected)]
                z=np.concatenate([g.detach().cpu().numpy().ravel() for g in gs])
                if "sketch" in spec:z=countsketch(z,spec["sketch"],spec.get("seed",42))
                return z,""
            finally:
                for p,flag in zip(selected,old):p.requires_grad_(flag)
        raise ValueError("Unsupported source for local adapter: "+source)
