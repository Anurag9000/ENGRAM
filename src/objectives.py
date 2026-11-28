"""Auxiliary objectives; no true class labels."""
def consistency(a,b):
    import torch
    return 1-torch.nn.functional.cosine_similarity(a.flatten(1),b.flatten(1),dim=-1)

def reconstruction(output,target):
    return (output-target).flatten(1).square().mean(1)

def entropy(logits):
    logp=logits.log_softmax(-1)
    return -(logp.exp()*logp).sum(-1)

def uniform_kl(logits):
    import math
    return math.log(logits.shape[-1])-entropy(logits)

def contrastive(a,b,negatives,temperature=.1):
    import torch
    if temperature<=0: raise ValueError("temperature must be positive")
    a,b=torch.nn.functional.normalize(a,dim=-1),torch.nn.functional.normalize(b,dim=-1)
    negatives=torch.nn.functional.normalize(negatives,dim=-1)
    logits=torch.cat([(a*b).sum(-1,keepdim=True),a@negatives.T],dim=1)/temperature
    return -logits.log_softmax(-1)[:,0]


def augment_input(x,spec=None):
    """Deterministic pointwise perturbation of a preprocessed NCHW tensor."""
    import torch
    p=dict(spec or {});kind=p.pop("id","horizontal_flip")
    if x.ndim!=4:raise ValueError("Expected NCHW image")
    if kind in ("horizontal_flip","vertical_flip","identity","rotate90"):
        if p:raise ValueError("Unexpected augmentation parameters")
        if kind=="horizontal_flip":return x.flip(-1)
        if kind=="vertical_flip":return x.flip(-2)
        if kind=="rotate90":
            if x.shape[-1]!=x.shape[-2]:raise ValueError("Square input required")
            return x.rot90(1,(-2,-1))
        return x
    if kind=="gaussian_noise":
        sigma=p.pop("sigma",.05);seed=p.pop("seed",42)
        if p or sigma<0:raise ValueError("Invalid Gaussian augmentation")
        generator=torch.Generator(device=x.device).manual_seed(seed)
        return x+sigma*torch.randn(x.shape,dtype=x.dtype,device=x.device,generator=generator)
    if kind=="center_mask":
        fraction=p.pop("fraction",.25);value=p.pop("value",0.)
        if p or not 0<fraction<=1:raise ValueError("Invalid mask")
        h,w=x.shape[-2:];dh=max(1,round(h*fraction));dw=max(1,round(w*fraction))
        mask=torch.ones_like(x);mask[..., (h-dh)//2:(h-dh)//2+dh,(w-dw)//2:(w-dw)//2+dw]=0
        return x*mask+value*(1-mask)
    raise ValueError("Unknown perturbation "+kind)

def pair_objective(a,b,spec=None):
    """Per-sample feature consistency; categorical coordinates are synthetic.

    No true class logits/labels are needed or implied. For KL the second
    output defines the target distribution, and callers decide whether
    gradients flow through it. All reductions are per sample.
    """
    import math,torch
    p=dict(spec or {});kind=p.pop("id","cosine")
    if a.shape!=b.shape or a.ndim<2:raise ValueError("Matching batched features required")
    a,b=a.flatten(1),b.flatten(1)
    if kind=="cosine":
        if p:raise ValueError("Unexpected cosine parameters")
        return consistency(a,b)
    if kind in ("mse","l1","huber"):
        if kind=="huber":
            delta=p.pop("delta",1.)
            if delta<=0:raise ValueError("Positive Huber delta")
            out=torch.nn.functional.huber_loss(a,b,reduction="none",delta=delta).mean(1)
        else:out=((a-b).square() if kind=="mse" else (a-b).abs()).mean(1)
        if p:raise ValueError("Unexpected objective parameters")
        return out
    if kind in ("feature_kl","feature_js","feature_cross_entropy"):
        if p.pop("categorical_feature",False) is not True:raise ValueError("Declare synthetic categorical feature model")
        temperature=p.pop("temperature",1.)
        if p or temperature<=0:raise ValueError("Invalid categorical objective")
        la=(a/temperature).log_softmax(-1);lb=(b/temperature).log_softmax(-1)
        if kind=="feature_kl":return (lb.exp()*(lb-la)).sum(-1)
        if kind=="feature_cross_entropy":return -(lb.exp()*la).sum(-1)
        lm=torch.logaddexp(la,lb)-math.log(2)
        return .5*((la.exp()*(la-lm)).sum(-1)+(lb.exp()*(lb-lm)).sum(-1))
    raise ValueError("Unknown auxiliary objective "+kind)
