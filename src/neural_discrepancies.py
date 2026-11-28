"""Neural distribution comparisons with fixed features or held-out critics."""
import numpy as np
from .divergences import empirical,mmd2

def _feature_map(x,layers,max_width=512):
    z=np.asarray(x,float)
    if not isinstance(layers,list) or not 1<=len(layers)<=8:raise ValueError("Declare fixed neural feature layers")
    for layer in layers:
        W=np.asarray(layer["weight"],float);b=np.asarray(layer["bias"],float)
        if W.ndim!=2 or W.shape[0]!=z.shape[1] or not 1<=W.shape[1]<=max_width or b.shape!=(W.shape[1],) or not np.isfinite(W).all() or not np.isfinite(b).all():raise ValueError("Invalid fixed feature layer")
        z=z@W+b;activation=layer.get("activation","tanh")
        if activation=="tanh":z=np.tanh(z)
        elif activation=="relu":z=np.maximum(z,0)
        elif activation!="identity":raise ValueError("Unsupported activation")
    if not np.isfinite(z).all():raise FloatingPointError("Nonfinite features")
    return z

def deep_mmd(a,b,layers,gamma=1.,raw_gamma=1.,raw_weight=.1,max_rows=1024):
    """Biased squared MMD with a fixed deep-feature kernel plus raw RBF.

    Layer weights are supplied, never fitted on compared samples. Positive
    raw-kernel weight preserves the characteristic RBF contribution.
    """
    a,b=empirical(a,b)
    if max(len(a),len(b))>max_rows or not 0<=raw_weight<=1 or min(gamma,raw_gamma)<=0:raise ValueError("Invalid bounded deep kernel")
    z,w=_feature_map(a,layers),_feature_map(b,layers)
    return float((1-raw_weight)*mmd2(z,w,gamma)+raw_weight*mmd2(a,b,raw_gamma))

def neural_ipm(a,b,hidden=32,steps=100,lr=.01,seed=42,test_fraction=.4,max_rows=512,max_dimension=256):
    """Held-out neural critic discrepancy, not exact supremum/IPM metric.

    Fit an odd-signed mean contrast critic on independent per-source train
    subsets, then report absolute held-out mean difference. Matrix spectral
    norm projection after each optimizer step ensures a 1-Lipschitz
    tanh network in input coordinates. Output is bounded in [-1,1].
    """
    import torch
    from torch import nn
    a,b=empirical(a,b)
    if not 4<=min(len(a),len(b)) or max(len(a),len(b))>max_rows or a.shape[1]>max_dimension or not 1<=hidden<=256 or not 1<=steps<=1000 or lr<=0 or not 0<test_fraction<1:raise ValueError("Invalid neural critic cap")
    def split(x):
        idx=np.random.default_rng(seed).permutation(len(x));n=min(len(x)-1,max(1,int(test_fraction*len(x))))
        return tuple(torch.tensor(x[i],dtype=torch.float64) for i in (idx[n:],idx[:n]))
    A,U=split(a);B,V=split(b)
    # Symmetric ordering makes reversal deterministic; identical sets have
    # exactly equal train/test means. Local generator avoids global RNG mutation.
    if a.shape==b.shape and np.array_equal(a,b):return 0.
    if (a.shape,a.tobytes())>(b.shape,b.tobytes()):A,B,U,V=B,A,V,U
    g=torch.Generator().manual_seed(seed)
    W=torch.nn.Parameter(torch.randn((a.shape[1],hidden),generator=g,dtype=torch.float64)*.1)
    c=torch.nn.Parameter(torch.zeros(hidden,dtype=torch.float64))
    v=torch.nn.Parameter(torch.randn(hidden,generator=g,dtype=torch.float64)*.1)
    d=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    def f(x):return torch.tanh(torch.tanh(x@W+c)@v+d)
    def project():
        with torch.no_grad():
            W.div_(torch.linalg.matrix_norm(W,ord=2).clamp_min(1.))
            v.div_(v.norm().clamp_min(1.))
    project();opt=torch.optim.Adam([W,c,v,d],lr=lr)
    for _ in range(steps):
        loss=f(B).mean()-f(A).mean()
        opt.zero_grad();loss.backward();opt.step();project()
    with torch.no_grad():return float(abs(f(U).mean()-f(V).mean()))

def flow_density(x,model,log=True):
    """Evaluate a frozen local affine-coupling model's normalized density."""
    from .generative_models import GenerativeEncoder
    if model.get("id")!="normalizing_flow":raise ValueError("Explicit flow checkpoint required")
    import torch
    enc=GenerativeEncoder(model,"cpu")
    with torch.no_grad():z=-enc.outputs(enc.preprocess(x),{})["auxiliary_loss"].cpu().numpy()
    return z if log else np.exp(z)

def score_model(x,model,timestep=None,seed=42):
    """Frozen flow score at x, or diffusion score at declared noisy input.

    Diffusion inputs here are already noisy observations, not clean rows
    that should be corrupted again. The score is a learned approximation.
    """
    import torch
    from .generative_models import GenerativeEncoder
    if model.get("id") not in ("normalizing_flow","diffusion"):raise ValueError("Flow or diffusion checkpoint required")
    enc=GenerativeEncoder(model,"cpu");a=enc.preprocess(x)
    if model["id"]=="normalizing_flow":
        a=a.detach().requires_grad_(True)
        q=-enc.outputs(a,{})["auxiliary_loss"].sum()
        return torch.autograd.grad(q,a)[0].detach().numpy()
    t=timestep
    if not isinstance(t,int) or not 0<=t<len(enc.model.alpha_bar):raise ValueError("Declare diffusion timestep")
    with torch.no_grad():
        ts=torch.full((len(a),),t,dtype=torch.long)
        return (-enc.model.noise_prediction(a,ts)/(1-enc.model.alpha_bar[t]).sqrt()).numpy()

def virtual_intervention(fn,x,delta):
    """Signed finite output response to an explicit virtual perturbation."""
    import torch
    if x.shape!=delta.shape:raise ValueError("Matched input perturbation")
    with torch.no_grad():a=fn(x);b=fn(x+delta)
    if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError("Invalid output response")
    return b-a

def cross_model_alignment(a,b,train_fraction=.5):
    """Held-out orthogonal Procrustes residual on paired equal-width rows."""
    from scipy.linalg import orthogonal_procrustes
    a,b=empirical(a,b)
    if a.shape!=b.shape or not 0<train_fraction<1:raise ValueError("Aligned equal-width rows")
    cut=int(len(a)*train_fraction)
    if cut<2 or cut>=len(a):raise ValueError("Insufficient fit/probe rows")
    ma,mb=a[:cut].mean(0),b[:cut].mean(0)
    R,_=orthogonal_procrustes(a[:cut]-ma,b[:cut]-mb)
    return float(np.mean(((a[cut:]-ma)@R+mb-b[cut:])**2))

def hypergraph_interaction(*views,threshold=0.,max_rows=2048):
    """Aligned higher-order coactivation of all declared feature blocks.

    Each row is an observed hyperedge across one node per view. Return
    normalized counts for the explicitly bounded Cartesian feature tuples.
    This is a joint incidence statistic, not a causal dependence claim.
    """
    x=[np.asarray(v,float) for v in views]
    if len(x)<2 or any(v.ndim!=2 or not v.shape[1] or not np.isfinite(v).all() for v in x) or not 1<=len(x[0])<=max_rows or any(len(v)!=len(x[0]) for v in x):raise ValueError("Aligned finite views")
    from math import prod
    if prod(v.shape[1] for v in x)>65536 or len(x)>6:raise ValueError("Hyperedge enumeration cap")
    out=np.ones((len(x[0]),1))
    for v in x:out=(out[:,:,None]*(v>threshold)[:,None,:]).reshape(len(v),-1)
    return out.mean(0)
