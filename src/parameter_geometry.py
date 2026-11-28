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


PARAMETER_SOURCES=("parameter_ntk","parameter_ggn","parameter_jacobian_spectrum",
                   "parameter_feature_fisher","parameter_virtual_update","parameter_third","parameter_optimizer","parameter_higher_derivative")

def feature_parameter_probe(model,x,spec,forward_kind="standard"):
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
    theta,call=functional_parameters(wrap,["backbone."+n for n in names],spec.get("max_parameters",2048))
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
    if source=="parameter_ntk":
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
