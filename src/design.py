"""Reproducible finite experimental designs and independent rung promotion.

Rungs are complete explicitly supplied development protocols, not prefixes of
the final stream. Selection uses only a common unlabeled target and resources.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json,math
import numpy as np
from scipy.stats import qmc
from .utils import fingerprint,atomic_json
from .selection import nondominated

def assign(base,values):
    c=deepcopy(base)
    for key,value in values.items():
        obj=c;parts=key.split(".")
        for part in parts[:-1]:
            if part not in obj or not isinstance(obj[part],dict):raise ValueError("Invalid design path "+key)
            obj=obj[part]
        obj[parts[-1]]=deepcopy(value)
    return c

def design(axes,n,method="sobol",seed=42):
    if not axes or n<1 or any(not isinstance(v,list) or not v for v in axes.values()):
        raise ValueError("Finite nonempty design axes required")
    keys=list(axes);levels=[axes[k] for k in keys]
    total=math.prod(map(len,levels));n=min(n,total)
    if method=="sobol":
        raw=qmc.Sobol(len(keys),scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(max(1,n*4)))))
    elif method=="latin_hypercube":
        raw=qmc.LatinHypercube(len(keys),seed=seed).random(n*4)
    elif method=="random":
        rng=np.random.default_rng(seed)
        if total>np.iinfo(np.int64).max:raise ValueError("Design too large for random index selection")
        raw=None;indices=rng.choice(total,size=n,replace=False)
    elif method=="fractional_factorial":
        if any(len(v)!=2 for v in levels) or len(keys)<3:raise ValueError("Two-level design, at least three factors")
        # Regular half fraction: last factor is product of coded earlier factors.
        # Defining relation I=A*B*... ; not arbitrary fractional designs.
        result=[]
        for i in range(min(n,2**(len(keys)-1))):
            bits=[(i>>j)&1 for j in range(len(keys)-1)]
            last=int(np.prod([2*b-1 for b in bits])>0)
            result.append(dict(zip(keys,[v[j] for v,j in zip(levels,bits+[last])])))
        return result
    else:raise ValueError("Unknown design")
    seen=set();out=[]
    def add(idx):
        idx=tuple(int(v) for v in idx)
        if idx in seen:return
        seen.add(idx);out.append(dict(zip(keys,[v[j] for v,j in zip(levels,idx)])))
    if raw is not None:
        for r in raw:
            add(np.minimum((r*np.array(list(map(len,levels)))).astype(int),np.array(list(map(len,levels)))-1))
            if len(out)==n:break
        # Discretization can collide. Deterministic fill is disclosed, not
        # represented as a pure space-filling design.
        if len(out)<n:
            for i in product(*(range(len(v)) for v in levels)):
                add(i)
                if len(out)==n:break
    else:
        for i in indices:
            idx=[]
            for v in reversed(levels):i,j=divmod(int(i),len(v));idx.append(j)
            add(idx[::-1])
    return out

def estimate(cfg):
    """Conservative shape-level persistent numeric estimate; not peak memory."""
    p=cfg["cluster"];mode=p["mode"];d=cfg["data"].get("d",4608) if cfg["model"]["id"]=="identity" else 4608
    for t in cfg["transforms"]:
        if t["id"] in ("transform.random_projection","transform.countsketch"):d=t["params"]["dimension"]
        elif t["id"]=="transform.norm":d=1
        elif t["id"]=="transform.summary":d=7
    n=cfg["data"]["stream_n"];cap=p.get("max_components") or p.get("max_microclusters") or n
    cap=min(cap,n);budget=p.get("max_state_bytes",268435456)
    if cfg.get("views"):return {"observations":n,"max_state_bytes":budget,"shape_estimate":None,"note":"View shape requires a measured probe"}
    b=128+8*(d+d*d) if mode=="dp_gmm_full" else 128+8*d*(2+p.get("exemplars",0)+p.get("bank_size",0))
    return {"observations":n,"dimension":d,"max_state_bytes":budget,"component_numeric_bytes_estimate":b,
            "uncapped_upper_estimate":128+b*cap,"note":"Approximate persistent numeric state, not actual heap or peak temporary allocations"}

def promote(spec,dry_run=False):
    from .experiments import run,validate
    candidates=design(spec["axes"],spec["trials"],spec.get("design","sobol"),spec.get("seed",42))
    rungs=spec["rungs"];eta=spec.get("eta",2)
    if not rungs or eta<2:raise ValueError("Need explicit development rungs and eta>=2")
    active=[{"candidate":i,"values":v} for i,v in enumerate(candidates)]
    root=Path(spec.get("output","runs"))/"promotion"/fingerprint(spec)[:16]
    history=[]
    for j,base in enumerate(rungs):
        results=[]
        for a in active:
            cfg=assign(base,a["values"])
            cfg["name"]=f"promotion_{fingerprint(spec)[:10]}_{j}_{a['candidate']}"
            cfg.setdefault("eval",{})["label_free_selection"]=True
            validate(cfg)
            row={"candidate":a["candidate"],"values":a["values"],"estimate":estimate(cfg)}
            if not dry_run:
                path=Path(cfg.get("output","runs"))/cfg["name"]/fingerprint(cfg)[:16]
                if (path/"status.json").exists() and json.loads((path/"status.json").read_text())["state"]=="completed":
                    s=json.loads((path/"summary.json").read_text())
                else:path,s=run(cfg)
                q=s["label_free_selection"];row.update(run=str(path),relative_mse=q["relative_mse"],
                    uncovered=1-q["coverage"],state_bytes=s["state_bytes_estimate"],latency=s["stream_latency_s"])
            results.append(row)
        history.append({"rung":j,"results":results})
        if dry_run:continue
        keys=["relative_mse","uncovered","state_bytes","latency"]
        valid=[r for r in results if all(r.get(k) is not None and np.isfinite(r[k]) for k in keys)]
        if not valid:raise ValueError("No comparable candidates")
        # Pareto layers, deterministic tie-break by common error then resources.
        ordered=[]
        while valid:
            front=nondominated(valid,keys)
            ordered.extend(sorted(front,key=lambda r:tuple(r[k] for k in keys)+(r["candidate"],)))
            ids={r["candidate"] for r in front};valid=[r for r in valid if r["candidate"] not in ids]
        count=max(1,math.ceil(len(ordered)/eta)) if j<len(rungs)-1 else len(ordered)
        active=[{"candidate":r["candidate"],"values":r["values"]} for r in ordered[:count]]
        history[-1]["promoted"]=[a["candidate"] for a in active]
        atomic_json(root/"promotion.json",{"history":history,"active":active,"selection":"label-free common-target Pareto layers"})
    return {"history":history,"active":active,"dry_run":dry_run,"path":str(root)}
