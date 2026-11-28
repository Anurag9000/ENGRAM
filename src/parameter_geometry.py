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
