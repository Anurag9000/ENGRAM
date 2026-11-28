"""Explicit module and higher-order probes. No optimizer mutation."""
import numpy as np

FORWARD_SOURCES=("synaptic_contribution","activation_derivative","normalization_pre_post","residual_branch")
DERIVATIVE_SOURCES=("attention_gradient","per_token_gradient")
def module_probe(model,forward,x,spec,rows):
    import torch
    from torch import nn
    source=spec["source"];layer=model.get_submodule(spec["module"])
    inputs=[];outputs=[]
    # The pre-hook captures the actual input before in-place activations.
    def pre(m,a):
        if not torch.is_tensor(a[0]):raise ValueError("Tensor-valued input required")
        inputs.append(a[0].detach().clone())
    def post(m,a,o):
        if not torch.is_tensor(o):raise ValueError("Tensor-valued output required")
        outputs.append(o.detach().clone())
    h=layer.register_forward_pre_hook(pre);j=layer.register_forward_hook(post)
    try:
        with torch.no_grad():forward(x)
    finally:h.remove();j.remove()
    if len(inputs)!=1 or len(outputs)!=1:raise ValueError("Exactly one module invocation required")
    a,b=inputs[0],outputs[0]
    if source=="synaptic_contribution":
        if not isinstance(layer,nn.Linear):raise ValueError("Select a linear projection")
        i=spec["coordinate"]
        if not 0<=i<layer.out_features:raise ValueError("Output coordinate")
        z=a*layer.weight[i].detach()
        if spec.get("include_bias",False):
            bias=0. if layer.bias is None else float(layer.bias[i].detach())
            z=torch.cat([z,torch.full_like(z[...,:1],bias)],dim=-1)
        value,align=rows(z)
    elif source=="activation_derivative":
        if not isinstance(layer,(nn.ReLU,nn.GELU,nn.SiLU,nn.Sigmoid,nn.Tanh,nn.LeakyReLU,nn.Softplus)):
            raise ValueError("Select a supported elementwise activation module")
        with torch.enable_grad():
            q=a.detach().requires_grad_(True)
            # Functional formulas avoid mutating the source tensor with in-place ReLU.
            if isinstance(layer,nn.ReLU):v=torch.relu(q)
            elif isinstance(layer,nn.LeakyReLU):v=torch.nn.functional.leaky_relu(q,layer.negative_slope)
            else:v=layer(q)
            g=torch.autograd.grad(v.sum(),q)[0]
        value,align=rows(g)
    elif source=="normalization_pre_post":
        if not isinstance(layer,(nn.LayerNorm,nn.BatchNorm1d,nn.BatchNorm2d,nn.GroupNorm,nn.InstanceNorm2d)):
            raise ValueError("Select a normalization module")
        u,al=rows(a);v,bl=rows(b)
        if u.shape!=v.shape or al!=bl:raise ValueError("Normalization row alignment")
        value=torch.cat([u,v],dim=-1);align=al
    elif source=="residual_branch":
        if spec.get("identity_skip") is not True:raise ValueError("Explicit identity-skip block required")
        u,al=rows(a);v,bl=rows(b)
        if u.shape!=v.shape or al!=bl:raise ValueError("Identity residual must preserve shape")
        value=v-u;align=al
    else:raise ValueError("Unsupported module probe")
    return value.detach().cpu().numpy(),align

def attention_probability_gradient(model,forward,x,spec,objective):
    """Derive dL/dP from actual gradient of the head-concatenated projection input.

    Verify reconstructed P@V equals the real projection input. This supports
    ordinary scaled dot-product attention with no masks/extra normalization.
    Unsupported attention variants fail instead of returning a fictitious gradient.
    """
    import torch
    heads=spec["heads"];head=spec.get("head",0)
    if heads<1 or not 0<=head<heads:raise ValueError("Invalid heads")
    qkv=[];proj=[]
    q=model.get_submodule(spec["qkv_module"]);p=model.get_submodule(spec["projection_module"])
    h=q.register_forward_hook(lambda m,a,o:qkv.append(o))
    j=p.register_forward_pre_hook(lambda m,a:proj.append(a[0]))
    try:
        x=x.detach().requires_grad_(True);out=forward(x)
        if len(qkv)!=1 or len(proj)!=1:raise ValueError("Exactly one QKV/projection invocation required")
        a=qkv[0];b=proj[0]
        if a.ndim!=3 or a.shape[0]!=1 or a.shape[-1]%(3*heads):raise ValueError("Expected QKV tokens")
        Q,K,V=a.reshape(1,a.shape[1],3,heads,-1).permute(2,0,3,1,4)
        scale=spec.get("scale",Q.shape[-1]**-.5)
        if scale<=0:raise ValueError("Positive attention scale")
        P=(Q@K.transpose(-2,-1)*scale).softmax(-1);z=(P@V).transpose(1,2).reshape_as(b)
        if not torch.allclose(z,b,rtol=spec.get("rtol",1e-3),atol=spec.get("atol",1e-5)):
            raise ValueError("Reconstructed attention differs from real computation")
        loss=objective(out);g=torch.autograd.grad(loss,b)[0]
        g=g.reshape(1,a.shape[1],heads,-1).transpose(1,2)
        G=g@V.transpose(-2,-1)
        if spec.get("wrt","probability")=="logit":G=P*(G-(P*G).sum(-1,keepdim=True))
        elif spec.get("wrt","probability")!="probability":raise ValueError("Unknown attention coordinate")
        return G[0,head].detach().cpu().numpy(),""
    finally:h.remove();j.remove()

def token_parameter_gradients(model,forward_tokens,x,spec):
    """Gradient of each selected token's consistency loss wrt selected parameters."""
    import torch
    from .objectives import augment_input,pair_objective
    from .representations import countsketch
    ps=dict(model.named_parameters());names=spec["parameters"]
    if not names or len(set(names))!=len(names):raise ValueError("Unique selected parameters")
    selected=[ps[n] for n in names];size=sum(p.numel() for p in selected)
    if size>spec.get("max_parameters",65536):raise ValueError("Token gradient parameter cap")
    with torch.no_grad():target=forward_tokens(augment_input(x,spec.get("augmentation"))).detach()
    # Arbitrary augmentation requires a declared token correspondence. This
    # implementation supports only spatially preserving perturbations.
    aug=(spec.get("augmentation") or {}).get("id","horizontal_flip")
    if aug not in ("identity","center_mask","gaussian_noise"):raise ValueError("Token correspondence requires spatially preserving augmentation")
    old=[p.requires_grad for p in selected]
    try:
        for p in selected:p.requires_grad_(True)
        z=forward_tokens(x)
        if z.ndim!=3 or z.shape[0]!=1 or target.shape!=z.shape:raise ValueError("Aligned token tensor")
        ids=spec.get("tokens",list(range(min(8,z.shape[1]))))
        if not ids or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=z.shape[1] or len(ids)>spec.get("max_tokens",32):raise ValueError("Invalid token subset")
        arr=[]
        for j,i in enumerate(ids):
            loss=pair_objective(z[:,i],target[:,i],spec.get("objective")).sum()
            g=torch.autograd.grad(loss,selected,retain_graph=j<len(ids)-1)
            a=np.concatenate([p.detach().cpu().numpy().ravel() for p in g])
            if "sketch" in spec:a=countsketch(a,spec["sketch"],spec.get("seed",42))
            arr.append(a)
        return np.stack(arr),"selected_patch_tokens_"+",".join(map(str,ids))
    finally:
        for p,flag in zip(selected,old):p.requires_grad_(flag)

def relu_nngp(a,b=None,depth=2,weight_variance=2.,bias_variance=0.,max_rows=1024):
    """Analytic infinite-width fully connected ReLU NNGP covariance.
    Zero-mean iid Gaussian weights; each weight variance divided by fan-in.
    Not a transformer NNGP or empirical trained-model covariance.
    """
    a=np.asarray(a,float);b=a if b is None else np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not a.shape[1] or min(len(a),len(b))<1 or max(len(a),len(b))>max_rows or depth<0 or int(depth)!=depth or weight_variance<=0 or bias_variance<0 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("Invalid NNGP input")
    d=a.shape[1];K=weight_variance*(a@b.T)/d+bias_variance
    va=weight_variance*np.sum(a*a,axis=1)/d+bias_variance;vb=weight_variance*np.sum(b*b,axis=1)/d+bias_variance
    for _ in range(depth):
        s=np.sqrt(va[:,None]*vb[None,:]);c=np.divide(K,s,out=np.zeros_like(K),where=s>0)
        theta=np.arccos(np.clip(c,-1,1))
        K=weight_variance*s*(np.sin(theta)+(np.pi-theta)*np.cos(theta))/(2*np.pi)+bias_variance
        va=weight_variance*va/2+bias_variance;vb=weight_variance*vb/2+bias_variance
    return K

def directional_derivative(fn,x,direction,order=3,max_order=5):
    import torch
    if not 1<=order<=max_order<=8 or x.shape!=direction.shape:raise ValueError("Invalid derivative order/direction")
    z=x.detach().requires_grad_(True);v=fn(z)
    if v.numel()!=1:raise ValueError("Scalar function")
    for _ in range(order):
        if not v.requires_grad:return torch.zeros((),device=x.device,dtype=x.dtype)
        g=torch.autograd.grad(v,z,create_graph=True,allow_unused=True)[0]
        if g is None:return torch.zeros((),device=x.device,dtype=x.dtype)
        v=(g*direction).sum()
    return v.detach()

def virtual_optimizer(fn,objective,theta,method="adam",step_size=.001,moment=None,second=None,step=1,beta1=.9,beta2=.999,epsilon=1e-8):
    """One virtual step with supplied state; no actual optimizer or weight mutation."""
    import torch
    if method not in ("sgd","momentum","adam","rmsprop") or step_size<=0 or step<1 or not 0<=beta1<1 or not 0<=beta2<1 or epsilon<=0:raise ValueError("Invalid optimizer")
    z=theta.detach().requires_grad_(True);before=fn(z);loss=objective(before)
    g=torch.autograd.grad(loss,z)[0]
    m=torch.zeros_like(z) if moment is None else torch.as_tensor(moment,device=z.device,dtype=z.dtype)
    v=torch.zeros_like(z) if second is None else torch.as_tensor(second,device=z.device,dtype=z.dtype)
    if m.shape!=z.shape or v.shape!=z.shape or not torch.isfinite(m).all() or not torch.isfinite(v).all() or torch.any(v<0):raise ValueError("Invalid virtual state")
    if method=="sgd":u=g
    elif method=="momentum":u=beta1*m+g
    elif method=="rmsprop":
        v=beta2*v+(1-beta2)*g.square();u=g/(v.sqrt()+epsilon)
    else:
        m=beta1*m+(1-beta1)*g;v=beta2*v+(1-beta2)*g.square()
        u=(m/(1-beta1**step))/((v/(1-beta2**step)).sqrt()+epsilon)
    with torch.no_grad():
        after=fn(z-step_size*u)
        return torch.stack([loss.detach().reshape(()),objective(after).reshape(()),g.norm(),u.norm(),(after-before).norm()])
