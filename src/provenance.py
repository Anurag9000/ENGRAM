"""Content-addressed code identity and portable, JSON-only RNG checkpoints."""
import hashlib
from pathlib import Path
import random
import numpy as np

def code_identity():
    root=Path(__file__).resolve().parents[1]
    h=hashlib.sha256()
    for p in sorted([root/"run.py",*(root/"src").rglob("*.py")]):
        h.update(str(p.relative_to(root)).encode()+b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()

def capture_rng(torch_enabled=False):
    kind,keys,pos,gauss,cached=np.random.get_state()
    state={"python":random.getstate(),"numpy":[kind,keys.tolist(),pos,gauss,cached]}
    if torch_enabled:
        import torch
        state["torch_cpu"]=torch.get_rng_state().tolist()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            state["torch_cuda"]=[v.tolist() for v in torch.cuda.get_rng_state_all()]
    return state

def restore_rng(state,torch_enabled=False):
    def tuples(x):return tuple(tuples(v) for v in x) if isinstance(x,list) else x
    random.setstate(tuples(state["python"]))
    kind,keys,pos,gauss,cached=state["numpy"]
    np.random.set_state((kind,np.asarray(keys,dtype=np.uint32),pos,gauss,cached))
    if torch_enabled:
        import torch
        torch.set_rng_state(torch.tensor(state["torch_cpu"],dtype=torch.uint8))
        if "torch_cuda" in state:
            if not torch.cuda.is_available() or torch.cuda.device_count()!=len(state["torch_cuda"]):
                raise ValueError("Checkpoint CUDA RNG topology differs")
            torch.cuda.set_rng_state_all([torch.tensor(v,dtype=torch.uint8) for v in state["torch_cuda"]])

def check_identity(old,new):
    for key in ("config_hash","data_hash","split_hashes","model_hash","code_hash","device"):
        if key not in old or old[key]!=new[key]:
            raise ValueError("Run provenance mismatch: "+key+"; start a new run")
    for key in ("python","packages"):
        if old["environment"][key]!=new["environment"][key]:
            raise ValueError("Run environment mismatch: "+key+"; start a new run")
