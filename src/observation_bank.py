"""Content-addressed lazy frozen-observation cache, never fits on future samples."""
from pathlib import Path
import os,time
from functools import lru_cache
import numpy as np
from .utils import array_hash,fingerprint,environment
from .provenance import code_identity

@lru_cache(maxsize=1)
def code_hash():return code_identity()

class ObservationBank:
    def __init__(self,root,model_config,weight_hash,device="cpu",max_entry_bytes=33554432,max_bytes=8589934592):
        if not weight_hash or max_entry_bytes<1 or max_bytes<1:raise ValueError("Invalid frozen bank identity/budget")
        device=str(device);hardware=None
        if device.startswith("cuda"):
            import torch
            hardware={"name":torch.cuda.get_device_name(device),"capability":torch.cuda.get_device_capability(device)}
        model_config={k:v for k,v in model_config.items() if k not in ("allow_download","checkpoint")}
        self.identity={"model":model_config,"weight_hash":weight_hash,"device":device,"hardware":hardware,
                       "code":code_hash(),"packages":environment()["packages"],"batch_size":1}
        self.root=Path(root)/fingerprint(self.identity);self.root.mkdir(parents=True,exist_ok=True)
        self.max_entry_bytes=max_entry_bytes;self.max_bytes=max_bytes;self.used=sum(p.stat().st_size for p in self.root.rglob("*.npz"))
        self.hits=0;self.misses=0;self.skipped=0;self.compute_s=0.;self.logical_compute_s=0.
        self.by_type={}
    def get(self,x,descriptor,compute):
        # Only the current observation, never sample labels, stream suffix or fitted state.
        category=str(descriptor.get("type","other")) if isinstance(descriptor,dict) else "other"
        counts=self.by_type.setdefault(category,{"hits":0,"misses":0})
        key=fingerprint({"input_hash":array_hash(x),"descriptor":descriptor})
        p=self.root/key[:2]/(key+".npz")
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                values=tuple(z["v"+str(i)] for i in range(int(z["n"])))
                align=str(z["alignment"]);elapsed=float(z["compute_s"])
            if not values or not all(np.isfinite(a).all() for a in values):raise ValueError("Invalid cached observation")
            self.hits+=1;counts["hits"]+=1;self.logical_compute_s+=elapsed
            return values,align
        begin=time.perf_counter();values,align=compute();elapsed=time.perf_counter()-begin
        values=tuple(np.asarray(v) for v in values)
        if not values or not all(a.dtype.kind in "biufc" and np.isfinite(a).all() for a in values):raise ValueError("Invalid frozen observation")
        self.misses+=1;counts["misses"]+=1;self.compute_s+=elapsed;self.logical_compute_s+=elapsed
        size=sum(a.nbytes for a in values)
        if size<=self.max_entry_bytes and size+4096+self.used<=self.max_bytes:
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+"."+str(os.getpid())+".tmp")
            with tmp.open("wb") as f:np.savez(f,n=len(values),alignment=align,compute_s=elapsed,**{"v"+str(i):v for i,v in enumerate(values)})
            n=tmp.stat().st_size
            if self.used+n<=self.max_bytes:os.replace(tmp,p);self.used+=n
            else:tmp.unlink();self.skipped+=1
        else:self.skipped+=1
        return values,align
    def probe(self,encoder,x,spec):
        def compute():
            a,align=encoder.probe(x,spec);return (a,),align
        a,align=self.get(x,{"type":"source","spec":spec},compute)
        return a[0],align
    def metrics(self):
        return {"hits":self.hits,"misses":self.misses,"skipped_writes":self.skipped,"stored_bytes":self.used,
                "actual_compute_seconds":self.compute_s,"logical_uncached_seconds":self.logical_compute_s,
                "by_descriptor_type":self.by_type,
                "note":"Historical miss timings are estimates, not measured cold-run comparisons. Nested sketches are separately cached; logical time may double count nested work."}
