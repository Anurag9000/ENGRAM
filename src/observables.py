"""Explicit forward and derivative probes, using caller-defined label-free objectives."""
def capture(model,x,modules,pre=False):
    values={}
    handles=[]
    def hook(name):
        def receive(module,args,output):
            value=args[0] if pre else output
            if not hasattr(value,"detach"): raise TypeError("Select a tensor-valued module")
            values[name]=value.detach().cpu()
        return receive
    try:
        for name in modules:
            handles.append(model.get_submodule(name).register_forward_hook(hook(name)))
        import torch
        with torch.no_grad(): output=model(x)
        return output,values
    finally:
        for h in handles: h.remove()

def input_gradient(model,x,objective):
    """One observation at a time; objective returns a scalar."""
    import torch
    x=x.detach().requires_grad_(True)
    loss=objective(model(x))
    if loss.numel()!=1: raise ValueError("Objective must return one scalar")
    return torch.autograd.grad(loss,x)[0].detach()

def parameter_gradient(model,x,objective,names):
    import torch
    ps=dict(model.named_parameters())
    selected=[ps[n] for n in names]
    old=[p.requires_grad for p in selected]
    try:
        for p in selected: p.requires_grad_(True)
        loss=objective(model(x))
        if loss.numel()!=1: raise ValueError("Objective must return one scalar")
        g=torch.autograd.grad(loss,selected,allow_unused=False)
        return {n:v.detach() for n,v in zip(names,g)}
    finally:
        for p,r in zip(selected,old): p.requires_grad_(r)

def jvp(fn,x,direction):
    import torch
    return torch.autograd.functional.jvp(fn,x,direction)[1]

def hvp(fn,x,direction):
    import torch
    return torch.autograd.functional.hvp(fn,x,direction)[1]
