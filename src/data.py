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
    if strength<0:raise ValueError("Nonnegative shift strength")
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
        elif kind=="covariance_rotation":
            if a.ndim!=1 or len(a)<2:raise ValueError("Rotation needs vector")
            z=a.copy();theta=amount*np.pi
            z[:2]=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@a[:2]
        else:raise ValueError("Unknown shift")
        out[i]=np.clip(z,0,255).astype(x.dtype) if x.dtype==np.uint8 else z
    return out
