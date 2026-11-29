"""Conservative execution reuse with immutable scientific experiment identities."""
from collections import OrderedDict, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from contextvars import ContextVar
from copy import deepcopy
import time
import numpy as np
from .utils import fingerprint, atomic_json
from .provenance import capture_rng, restore_rng

_ACTIVE = ContextVar("omega_worker", default=None)
GROUPABLE = {"train","offline","multiview-offline","detect"}
PURE_BUILTINS={"concat","difference","product","ratio","outer","joint_tokens",
    "cross_covariance","flatten","mean","quantiles","summary","scalar_sample",
    "covariance","gram","row_projection","sequence","column","discretize",
    "tensor_reshape","positive"}

def pure_expression(spec):
    """Allow only closed, reviewed deterministic expression trees.
    Source calls already share the existing per-observation source cache.
    Arbitrary registered operators, fitted transforms and estimators are
    deliberately excluded until independently reviewed.
    """
    if "source" in spec:return True
    if spec.get("op") not in PURE_BUILTINS:return False
    children=spec.get("inputs",[spec.get("input")])
    return bool(children) and all(isinstance(c,dict) and pure_expression(c) for c in children)

def compile_bundles(rows):
    """Affinity hints only: not numerical equivalences or completed evidence."""
    from .master_campaign import resolve_config
    groups={}
    for r in rows:
        if r["command"] in GROUPABLE and not r["deps"]:
            cfg=deepcopy(resolve_config(r))
            for k in ("name","output","cluster","views","transforms","eval","cache"):
                cfg.pop(k,None)
            if r["command"]=="detect":
                for k in ("detector","alpha","threshold_mode"):cfg.pop(k,None)
            key=fingerprint([r["command"],cfg,r["gate"],r["deps"]])
        else:key=r["id"]
        groups.setdefault(key,[]).append(r["id"])
    bundles=[{"id":"O%04d"%(i+1),"jobs":ids,"contract":"affinity_only"}
             for i,ids in enumerate(groups.values())]
    if sorted(j for b in bundles for j in b["jobs"])!=sorted(r["id"] for r in rows):
        raise ValueError("Incomplete bundle partition")
    return bundles

def write_plan(root,rows,inventory):
    from .master_campaign import resolve_config
    from .ultra_campaign import deferred
    bundles=compile_bundles(rows)
    links=defaultdict(list)
    for r in rows:
        for h in r.get("hypotheses",[]):links[h].append(r["id"])
    eligible=[r["id"] for r in rows if Worker.eligible(r,resolve_config(r),None)]
    atomic_json(root/"omega_bundles.json",{"bundles":bundles,"scientific_rows":len(rows),
        "candidate_bundles":len(bundles),"persistent_cpu_eligible":eligible,
        "note":"Affinity groups are not measured launch counts. Original dependency order retained."})
    atomic_json(root/"omega_evidence.json",{"hypotheses":dict(links),
        "registry_ids":[r["id"] for r in inventory],
        "unmapped_fixtures":[r["id"] for r in inventory if not r.get("fixture_job")],
        "unlinked_methods":[r["id"] for r in inventory if not r.get("linked_job_count")],
        "blockers":[r for r in rows if r["command"]=="blocked"],
        "deferred_ids":[r["id"] for r in deferred()],
        "note":"No automatic pruning. Linkage does not certify sufficient scientific evidence."})

def _copy(value):
    if isinstance(value,np.ndarray):return value.copy()
    if isinstance(value,tuple):return tuple(_copy(v) for v in value)
    if isinstance(value,list):return [_copy(v) for v in value]
    if isinstance(value,dict):return {k:_copy(v) for k,v in value.items()}
    return deepcopy(value)

def _bytes(value):
    if isinstance(value,np.ndarray):return value.nbytes
    if isinstance(value,(tuple,list)):return sum(_bytes(v) for v in value)
    if isinstance(value,dict):return sum(_bytes(v) for v in value.values())
    return 0

class Worker:
    """Persistent CPU worker only for ungated synthetic identity offline runs.
    Replays exact preparation RNG transitions and gives each algorithm private arrays.
    Streaming states and resource controls retain process isolation.
    """
    def __init__(self,max_bytes=256*1024*1024):
        if max_bytes<1:raise ValueError("Positive cache budget required")
        self.max_bytes=max_bytes
        self.cache=OrderedDict()
        self.bytes=0
        self.hits=self.misses=self.jobs=self.failures=0
        self.compute_seconds=0.
    @staticmethod
    def eligible(row,cfg,device):
        return bool(cfg and row["command"] in ("offline","multiview-offline")
            and not row.get("deps") and row.get("gate")=="none"
            and device in (None,"cpu") and cfg.get("device","cpu")=="cpu"
            and cfg.get("model",{}).get("id")=="identity"
            and cfg.get("data",{}).get("dataset")=="synthetic")
    def prepared(self,kind,cfg,compute):
        before=capture_rng(False)
        resolved={k:v for k,v in cfg.items() if k not in ("name","output")}
        key=fingerprint([kind,resolved,before])
        if key in self.cache:
            value,after,size=self.cache.pop(key)
            self.cache[key]=(value,after,size)
            restore_rng(after,False)
            self.hits+=1
            return _copy(value)
        t=time.perf_counter()
        value=compute()
        self.compute_seconds+=time.perf_counter()-t
        self.misses+=1
        after=capture_rng(False)
        size=_bytes(value)
        if size<=self.max_bytes:
            while self.cache and self.bytes+size>self.max_bytes:
                _,(_,_,n)=self.cache.popitem(last=False)
                self.bytes-=n
            self.cache[key]=(_copy(value),after,size)
            self.bytes+=size
        return value
    def run(self,row,cfg,stdout,stderr):
        token=_ACTIVE.set(self)
        self.jobs+=1
        try:
            with redirect_stdout(stdout),redirect_stderr(stderr):
                if row["command"]=="offline":
                    from .offline_experiment import run_offline
                    print(run_offline(cfg,row["algorithm"],row["params"]))
                elif row["command"]=="multiview-offline":
                    from .multiview_experiment import run_multiview
                    print(run_multiview(cfg,row["algorithm"],row["params"]))
                else:raise ValueError("Unsupported persistent command")
        except Exception:
            self.failures+=1
            raise
        finally:_ACTIVE.reset(token)
    def metrics(self):
        return {"persistent_jobs":self.jobs,"persistent_failures":self.failures,
                "prepared_hits":self.hits,"prepared_misses":self.misses,
                "prepared_compute_seconds":self.compute_seconds,"cached_array_bytes":self.bytes,
                "cache_budget":self.max_bytes,"note":"Per invocation; array budget excludes metadata. No GPU-hour saving claimed."}

def prepared(kind,cfg,compute):
    worker=_ACTIVE.get()
    return compute() if worker is None else worker.prepared(kind,cfg,compute)

def dependency_closure(rows,ids):
    by={r["id"]:r for r in rows}
    done=set()
    active=set()
    def visit(i):
        if i in done:return
        if i not in by:raise ValueError("Unknown dependency "+i)
        if i in active:raise ValueError("Dependency cycle "+i)
        active.add(i)
        r=by[i]
        for d in r.get("deps",[]):visit(d)
        if r.get("canonical_job"):visit(r["canonical_job"])
        active.remove(i)
        done.add(i)
    for i in ids:visit(i)
    return done

def bundle_selection(rows,bundle_ids):
    groups={b["id"]:b["jobs"] for b in compile_bundles(rows)}
    if not set(bundle_ids)<=set(groups):raise ValueError("Unknown runtime bundle ID")
    ids={i for b in bundle_ids for i in groups[b]}
    ids.update(r["id"] for r in rows if r["stage"]=="preflight")
    return dependency_closure(rows,ids)

def bundle_status(root,rows):
    from collections import Counter
    from .master_campaign import state
    by={r["id"]:r for r in rows}
    results=[]
    for b in compile_bundles(rows):
        counts=Counter(state(root,by[i])["status"] for i in b["jobs"])
        results.append({**b,"counts":dict(counts)})
    atomic_json(root/"omega_bundle_status.json",{"bundles":results,
        "note":"Completion and failures are tracked per original scientific row, never inferred from bundle membership."})
