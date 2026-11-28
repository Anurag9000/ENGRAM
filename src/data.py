"""Dataset and split creation, evaluator-owned labels."""
import numpy as np

def synthetic(seed=42,n=600,d=8,classes=5):
    if n<classes or d<2 or classes<2: raise ValueError("Invalid synthetic dataset")
    rng=np.random.default_rng(seed)
    means=rng.normal(size=(classes,d))
    means/=np.linalg.norm(means,axis=1,keepdims=True)
    y=np.arange(n)%classes
    rng.shuffle(y)
    x=means[y]+rng.normal(scale=.08,size=(n,d))
    return x,y

def partition(n,stream_n,development_n,calibration_n,seed):
    if min(stream_n,development_n,calibration_n)<1 or stream_n+development_n+calibration_n>n:
        raise ValueError("Invalid split sizes")
    order=np.random.default_rng(seed).permutation(n)
    return {"stream":order[:stream_n],"development":order[stream_n:stream_n+development_n],
            "calibration":order[stream_n+development_n:stream_n+development_n+calibration_n]}

def load_images(name,root,download=False):
    from torchvision.datasets import CIFAR10,CIFAR100
    cls={"cifar10":CIFAR10,"cifar100":CIFAR100}[name]
    train=cls(root=root,train=True,download=download)
    return np.asarray(train.data),np.asarray(train.targets),None,None


def official_test(name,root,download=False):
    from torchvision.datasets import CIFAR10,CIFAR100
    cls={"cifar10":CIFAR10,"cifar100":CIFAR100}[name]
    test=cls(root=root,train=False,download=download)
    return np.asarray(test.data),np.asarray(test.targets)


def apply_shift(x,ids,kind="none",seed=42,strength=.5):
    """Evaluator-side covariate shift, applied only to listed stream samples.
    Probe sets stay clean. Return a separate array; no label or boundary exposed.
    """
    if kind=="none":return x
    if kind=="mixed_vector":
        # Ordered stages use independent RNGs and affect stream rows only.
        out=x
        for i,k in enumerate(("mean","covariance_rotation","heavy_tail","missing_zero")):
            out=apply_shift(out,ids,k,seed+i,min(strength,1.) if k=="missing_zero" else strength)
        return out
    if strength<0 or not np.isfinite(strength):raise ValueError("Nonnegative finite shift strength")
    previous=None
    rng=np.random.default_rng(seed);out=x.copy()
    for t,i in enumerate(ids):
        phase=t/max(1,len(ids)-1)
        a=x[i].astype(float)
        amount=strength*max(0,1-abs(phase-.5)*4)
        if kind=="noise":
            scale=255 if x.dtype==np.uint8 else 1.
            z=a+rng.normal(scale=amount*scale,size=a.shape)
        elif kind=="brightness":
            if a.ndim!=3:raise ValueError("Brightness needs image")
            z=a*(1+amount)
        elif kind in ("blur","rotation","resolution","color","combined"):
            from scipy import ndimage
            if a.ndim!=3 or a.shape[2]!=3:raise ValueError("RGB image required")
            if kind=="blur":z=ndimage.gaussian_filter(a,sigma=(2*amount,2*amount,0))
            elif kind=="rotation":z=ndimage.rotate(a,30*amount,axes=(0,1),reshape=False,order=1,mode="reflect")
            elif kind=="resolution":
                h,w=a.shape[:2];s=max(1,int(round(1+3*amount)))
                z=np.repeat(np.repeat(a[::s,::s],s,axis=0),s,axis=1)[:h,:w]
            elif kind=="color":z=a*np.array([1+amount,1.,max(0,1-amount)])[None,None,:]
            else:z=ndimage.gaussian_filter(a,sigma=(amount,amount,0))*(1+amount)+rng.normal(scale=10*amount,size=a.shape)
        elif kind in ("variance","heavy_tail","outlier","autocorrelation","mean","missing_zero"):
            if a.ndim!=1:raise ValueError("Vector shift required")
            if kind=="variance":z=a*(1+amount)
            elif kind=="heavy_tail":z=a+amount*rng.standard_t(3,size=a.shape)/np.sqrt(3)
            elif kind=="outlier":z=a+rng.normal(scale=10*amount,size=a.shape) if rng.random()<.1 else a
            elif kind=="mean":z=a+amount
            elif kind=="missing_zero":
                if strength>1:raise ValueError("Missingness probability <=1")
                z=np.where(rng.random(a.shape)<amount,0,a)
            else:
                rho=min(.99,amount)
                z=a if previous is None else (1-rho)*a+rho*previous
                previous=z.copy()
        elif kind=="support_expansion":
            if a.ndim!=1:raise ValueError("Support expansion needs vector")
            z=a.copy();z[-1]+=amount*float(rng.choice([-1.,1.]))
        elif kind=="covariance_rotation":
            if a.ndim!=1 or len(a)<2:raise ValueError("Rotation needs vector")
            z=a.copy();theta=amount*np.pi
            z[:2]=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@a[:2]
        else:raise ValueError("Unknown shift")
        out[i]=np.clip(z,0,255).astype(x.dtype) if x.dtype==np.uint8 else z
    return out
