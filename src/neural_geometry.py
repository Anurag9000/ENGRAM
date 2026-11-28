"""Label-free derivative probes for caller-defined functions.

All random probes use a local seed, operate on one observation, and never update
model weights. Exact matrices are allowed only for explicitly small inputs.
"""
import math

def _rademacher(x,seed):
    import torch
    gen=torch.Generator(device=x.device);gen.manual_seed(seed)
    return torch.randint(0,2,x.shape,device=x.device,generator=gen).to(x.dtype)*2-1

def hessian_trace(fn,x,probes=16,seed=42):
    import torch
    if probes<1:raise ValueError("Positive probe count")
    vals=[]
    for i in range(probes):
        z=_rademacher(x,seed+i)
        hz=torch.autograd.functional.hvp(fn,x,z)[1]
        vals.append((z*hz).sum())
    return torch.stack(vals).mean().detach()

def hessian_spectrum(fn,x,steps=16,seed=42):
    """Single-probe Lanczos quadrature nodes and weights, with reorthogonalization."""
    import torch
    if steps<1:raise ValueError("Positive steps")
    q=_rademacher(x,seed).flatten();q=q/q.norm()
    basis=[];diag=[];off=[];prev=None;beta=0.
    for _ in range(min(steps,x.numel())):
        v=torch.autograd.functional.hvp(fn,x,q.reshape_as(x))[1].flatten()
        if prev is not None:v=v-beta*prev
        a=torch.dot(q,v);v=v-a*q
        for u in basis:v=v-torch.dot(u,v)*u
        v=v-torch.dot(q,v)*q
        diag.append(a);basis.append(q)
        beta=v.norm()
        if beta<=torch.finfo(x.dtype).eps*max(1.,float(a.abs())):break
        prev=q;q=v/beta;off.append(beta)
    T=torch.diag(torch.stack(diag))
    if len(diag)>1:
        edge=torch.stack(off[:len(diag)-1]);T=T+torch.diag(edge,1)+torch.diag(edge,-1)
    eig,vec=torch.linalg.eigh(T)
    return eig.detach(),vec[0].square().detach()

def jacobian_frobenius2(fn,x,probes=16,seed=42):
    """Hutchinson in input space: E||Jz||² = ||J||_F²."""
    import torch
    if probes<1:raise ValueError("Positive probe count")
    return torch.stack([torch.autograd.functional.jvp(fn,x,_rademacher(x,seed+i))[1].square().sum() for i in range(probes)]).mean().detach()

def exact_jacobian(fn,x,max_elements=65536):
    import torch
    n=fn(x).numel()*x.numel()
    if n>max_elements:raise ValueError("Exact Jacobian exceeds element cap")
    return torch.autograd.functional.jacobian(fn,x).reshape(-1,x.numel()).detach()

def model_fisher(fn,x,max_classes=128,max_elements=65536):
    """Exact input-coordinate Fisher for an explicit categorical logits function.

    Not the empirical loss-gradient second moment. Generalizing x to a small
    parameter vector is possible if the supplied function is functional.
    """
    import torch
    logits=fn(x).flatten()
    if logits.numel()>max_classes or logits.numel()*x.numel()>max_elements or x.numel()**2>max_elements:
        raise ValueError("Fisher exceeds configured exact budget")
    J=exact_jacobian(lambda z:fn(z).flatten(),x,max_elements)
    p=logits.softmax(0).detach()
    centered=J-p@J
    return (centered.T@(p[:,None]*centered)).detach()

def integrated_gradients(fn,x,baseline=None,steps=32):
    import torch
    if steps<1:raise ValueError("Positive quadrature steps")
    baseline=torch.zeros_like(x) if baseline is None else baseline
    if baseline.shape!=x.shape:raise ValueError("Baseline shape mismatch")
    delta=x-baseline;total=torch.zeros_like(x)
    for i in range(steps+1):
        z=(baseline+delta*i/steps).detach().requires_grad_(True)
        val=fn(z)
        if val.numel()!=1:raise ValueError("Scalar objective required")
        g=torch.autograd.grad(val,z)[0]
        total+=g*(.5 if i in (0,steps) else 1.)
    return (delta*total/steps).detach()

def activation_gradient(model,forward,x,module,objective,pre=False):
    """Return aligned value and gradient from exactly one module invocation.

    forward must execute that module once. objective consumes the forward output.
    x requires gradients so a fully frozen model still exposes the internal graph.
    """
    import torch
    x=x.detach().requires_grad_(True);values=[]
    layer=model.get_submodule(module)
    if pre:h=layer.register_forward_pre_hook(lambda m,a:values.append(a[0]))
    else:h=layer.register_forward_hook(lambda m,a,o:values.append(o))
    try:
        out=forward(x)
        if len(values)!=1 or not torch.is_tensor(values[0]):raise ValueError("Exactly one tensor-valued invocation required")
        loss=objective(out)
        if loss.numel()!=1:raise ValueError("Scalar objective")
        g=torch.autograd.grad(loss,values[0])[0]
        return values[0].detach(),g.detach()
    finally:h.remove()

def empirical_gradient_second_moment(gradients):
    """Sample gradient rows, uncentered matrix; not necessarily model Fisher."""
    import torch
    if gradients.ndim!=2 or not len(gradients):raise ValueError("Gradient matrix required")
    return (gradients.T@gradients/len(gradients)).detach()
