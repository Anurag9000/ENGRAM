"""Finite-dimensional functional neural geometry; explicit coordinate budgets.

A caller selects a parameter subset and output map. No mutation or optimizer
step on the original model. Exact output-coordinate kernels are not claimed
to be infinite-width limiting kernels.
"""
def functional_parameters(model,names,max_parameters=2048):
    import torch
    allp=dict(model.named_parameters());ps=[allp[n] for n in names]
    if not ps or len(set(names))!=len(names) or sum(p.numel() for p in ps)>max_parameters:
        raise ValueError("Parameter subset exceeds budget or is empty")
    flat=torch.cat([p.detach().flatten() for p in ps])
    def call(z,x):
        chunks=z.split([p.numel() for p in ps])
        return torch.func.functional_call(model,{n:a.reshape_as(p) for n,a,p in zip(names,chunks,ps)},(x,),strict=False)
    return flat,call

def ntk(fn,a,b,theta,max_elements=262144):
    from .neural_geometry import exact_jacobian
    A=exact_jacobian(lambda z:fn(z,a),theta,max_elements)
    B=exact_jacobian(lambda z:fn(z,b),theta,max_elements)
    if len(A)*len(B)>max_elements:raise ValueError("Kernel output exceeds budget")
    return A@B.T

def ggn(fn,loss,theta,max_elements=262144):
    import torch
    from .neural_geometry import exact_jacobian
    y=fn(theta).detach().flatten()
    if y.numel()**2>max_elements or theta.numel()**2>max_elements:raise ValueError("GGN exceeds exact budget")
    J=exact_jacobian(lambda z:fn(z).flatten(),theta,max_elements)
    H=torch.autograd.functional.hessian(loss,y)
    return (J.T@H@J).detach()

def jacobian_spectrum(fn,x,max_elements=65536):
    import torch
    from .neural_geometry import exact_jacobian
    return torch.linalg.svdvals(exact_jacobian(fn,x,max_elements))

def virtual_update(fn,objective,theta,step_size=.001):
    """Loss and output changes after a single virtual SGD step."""
    import torch
    if step_size<=0:raise ValueError("Positive step size")
    z=theta.detach().requires_grad_(True);before=fn(z);loss=objective(before)
    if loss.numel()!=1:raise ValueError("Scalar loss")
    g=torch.autograd.grad(loss,z)[0]
    with torch.no_grad():
        after=fn(z-step_size*g)
        return torch.stack([loss.detach().reshape(()),objective(after).reshape(()),(after-before).norm(),g.norm()])

def parameter_fisher(fn,theta,max_elements=262144,max_classes=128):
    from .neural_geometry import model_fisher
    return model_fisher(fn,theta,max_classes,max_elements)

def directional_third(fn,x,direction):
    import torch
    z=x.detach().requires_grad_(True)
    g=torch.autograd.grad(fn(z),z,create_graph=True)[0]
    h=torch.autograd.grad((g*direction).sum(),z,create_graph=True)[0]
    j=torch.autograd.grad((h*direction).sum(),z)[0]
    return (j*direction).sum().detach()


SKETCH_SOURCES=("parameter_sketch_ntk","parameter_sketch_ggn_trace","parameter_sketch_fisher_trace","parameter_sketch_spectrum")

def sketched_jacobian(fn,theta,dimension=256,seed=42,max_work_bytes=268435456,max_outputs=128):
    """Reverse-mode CountSketch of parameter gradients; no dense Jacobian.

    One graph, one reverse pass per selected output coordinate. Numeric scratch
    reservation excludes the model graph/allocator; record actual GPU peaks.
    """
    import torch
    if not isinstance(dimension,int) or dimension<1 or not isinstance(max_outputs,int) or max_outputs<1:raise ValueError("Invalid sketch dimensions")
    z=theta.detach().requires_grad_(True);n=z.numel()
    if n*(32+4*z.element_size())+dimension*z.element_size()>max_work_bytes:raise MemoryError("Parameter sketch numeric workspace exceeds cap")
    y=fn(z).flatten();m=y.numel()
    if not 1<=m<=max_outputs or n*(32+4*z.element_size())+m*dimension*z.element_size()>max_work_bytes:raise MemoryError("Parameter sketch output/workspace cap")
    gen=torch.Generator(device=z.device).manual_seed(seed)
    bins=torch.randint(dimension,(n,),device=z.device,generator=gen)
    signs=torch.randint(2,(n,),device=z.device,generator=gen).to(z.dtype)*2-1
    rows=[]
    for i in range(m):
        g=torch.autograd.grad(y[i],z,retain_graph=i+1<m)[0].flatten().detach()
        row=torch.zeros(dimension,device=z.device,dtype=z.dtype)
        row.scatter_add_(0,bins,signs*g);rows.append(row)
    J=torch.stack(rows)
    if not torch.isfinite(J).all():raise FloatingPointError("Nonfinite Jacobian sketch")
    return J,y.detach()

PARAMETER_SOURCES=("parameter_ntk","parameter_ggn","parameter_jacobian_spectrum",
                   "parameter_feature_fisher","parameter_virtual_update","parameter_third","parameter_optimizer","parameter_higher_derivative")+SKETCH_SOURCES

def feature_parameter_probe(model,x,spec,forward_kind="standard",sketch_cache=None):
    """Exact selected-coordinate geometry of a fixed feature output map.

    For DINO the wrapped forward returns CLS features. No supervised head.
    The feature Fisher is the categorical Fisher of a declared synthetic
    softmax over selected feature coordinates, not a semantic classifier Fisher.
    """
    import torch
    from .neural_geometry import exact_jacobian,_rademacher
    source=spec["source"]
    if source not in PARAMETER_SOURCES:raise ValueError("Unknown parameter geometry")
    if model.training or any(m.training for m in model.modules()):
        raise ValueError("Frozen evaluation-mode model required")
    class FeatureMap(torch.nn.Module):
        def __init__(self,m):
            super().__init__();self.backbone=m
        def forward(self,z):
            out=self.backbone.forward_features(z)["x_norm_clstoken"] if forward_kind=="dino" else self.backbone(z)
            return out.flatten()
    wrap=FeatureMap(model).eval()
    names=spec["parameters"]
    if not isinstance(names,list) or not names:raise ValueError("Explicit parameter names required")
    theta,call=functional_parameters(wrap,["backbone."+n for n in names],spec.get("max_parameters",1000000 if source in SKETCH_SOURCES else 2048))
    cap=spec.get("max_elements",262144)
    if cap<1:raise ValueError("Positive geometry budget")
    with torch.no_grad():full=call(theta,x)
    coordinates=spec.get("coordinates",list(range(min(32,full.numel()))))
    if not coordinates or len(set(coordinates))!=len(coordinates) or min(coordinates)<0 or max(coordinates)>=full.numel():
        raise ValueError("Invalid output coordinate subset")
    idx=torch.tensor(coordinates,device=theta.device,dtype=torch.long)
    def f(z,a=x):return call(z,a)[idx]
    with torch.no_grad():target=f(theta,x.flip(-1)).detach()
    # Fixed squared feature-consistency loss, distinct from the cosine probe.
    loss=lambda y:.5*(y-target).square().sum()
    if source in SKETCH_SOURCES:
        def compute():return sketched_jacobian(f,theta,spec.get("sketch_dimension",256),spec.get("seed",42),spec.get("max_work_bytes",268435456),spec.get("max_outputs",128))
        # Source name and synthetic categorical interpretation affect only the
        # downstream contraction, not J or logits. All other settings retained.
        descriptor={"type":"parameter_sketch","spec":{k:v for k,v in spec.items() if k not in ("source","categorical_feature")},"forward_kind":forward_kind}
        J,logits=compute() if sketch_cache is None else sketch_cache(descriptor,compute)
        if source=="parameter_sketch_ntk":
            if len(J)**2>cap:raise MemoryError("Sketched kernel output cap")
            value=J@J.T
        elif source=="parameter_sketch_ggn_trace":value=J.square().sum().reshape(1)
        elif source=="parameter_sketch_fisher_trace":
            if spec.get("categorical_feature") is not True:raise ValueError("Explicit synthetic categorical feature model required")
            p=logits.softmax(0);center=J-p@J
            value=(p[:,None]*center.square()).sum().reshape(1)
        else:value=torch.linalg.svdvals(J)
    elif source=="parameter_ntk":
        J=exact_jacobian(f,theta,cap)
        if len(J)**2>cap:raise ValueError("NTK output exceeds budget")
        value=J@J.T
    elif source=="parameter_ggn":
        if theta.numel()**2>cap:raise ValueError("GGN output exceeds budget")
        J=exact_jacobian(f,theta,cap)
        value=J.T@J
    elif source=="parameter_jacobian_spectrum":
        value=jacobian_spectrum(f,theta,cap)
    elif source=="parameter_feature_fisher":
        if spec.get("categorical_feature") is not True:
            raise ValueError("Explicit synthetic categorical feature model required")
        value=parameter_fisher(f,theta,cap,spec.get("max_classes",128))
    elif source=="parameter_virtual_update":
        value=virtual_update(f,loss,theta,spec.get("step_size",.001))
    elif source=="parameter_optimizer":
        from .neural_probes_extra import virtual_optimizer
        value=virtual_optimizer(f,loss,theta,**spec.get("optimizer",{}))
    else:
        from .neural_probes_extra import directional_derivative
        d=_rademacher(theta,spec.get("seed",42));d=d/d.norm()
        value=directional_derivative(lambda z:loss(f(z)),theta,d,order=spec.get("order",3) if source=="parameter_higher_derivative" else 3).reshape(1)
    return value.detach().cpu().double().numpy(),""
