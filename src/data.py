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
