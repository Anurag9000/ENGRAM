"""Finite lazy grid expansion with explicit trial cap."""
from copy import deepcopy
from itertools import product,islice
from .utils import fingerprint

def grid(base,axes,max_trials):
    if max_trials<1: raise ValueError("max_trials must be positive")
    if not all(isinstance(v,list) and v for v in axes.values()):
        raise ValueError("Grid axes must be nonempty lists")
    keys=list(axes)
    seen=set()
    for values in islice(product(*(axes[k] for k in keys)),max_trials):
        cfg=deepcopy(base)
        for key,value in zip(keys,values):
            obj=cfg
            parts=key.split(".")
            for part in parts[:-1]:
                if part not in obj or not isinstance(obj[part],dict):
                    raise ValueError("Invalid grid path "+key)
                obj=obj[part]
            obj[parts[-1]]=value
        h=fingerprint(cfg)
        if h not in seen:
            seen.add(h); yield cfg
