"""Small numerical and persistence helpers."""
import hashlib
import json
import os
import platform
import random
from pathlib import Path
import numpy as np

def vector(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty vector")
    return x

def unit(x):
    x = vector(x)
    norm = np.linalg.norm(x)
    if norm <= 0:
        raise ValueError("Zero vector has no direction")
    return x / norm

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)

def fingerprint(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def array_hash(x):
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(x.shape).encode())
    h.update(x.tobytes())
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)

def seed_all(seed, torch_enabled=False):
    random.seed(seed)
    np.random.seed(seed)
    if torch_enabled:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

def environment():
    import importlib.metadata as md
    import subprocess
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "torchvision", "matplotlib", "Pillow",
                 "POT", "river", "networkx", "igraph", "leidenalg", "ripser", "persim", "hdbscan",
                 "datasketches", "tensorly", "PyWavelets", "statsmodels", "arch", "diptest", "umap-learn"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.SubprocessError):
        git, dirty = None, None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "git": git, "dirty": dirty}
