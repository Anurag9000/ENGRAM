"""Finite Hyperband bracket scheduling and isolated local subprocess workers.

Independent rungs are complete development streams, not continuation of a
checkpoint. This prevents short prefixes from silently omitting emergence.
No official test metric is consumed. GPU slots must be explicitly provided.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,math,os,subprocess,sys
import numpy as np
from .design import design,assign,estimate
from .utils import fingerprint,atomic_json

def brackets(levels,eta=3):
    if not 1<=levels<=12 or not isinstance(eta,int) or not 2<=eta<=8:raise ValueError("Invalid bracket schedule")
    smax=levels-1
    out=[]
    for s in range(smax,-1,-1):
        n=math.ceil(levels/(s+1)*eta**s)
        out.append({"bracket":s,"counts":[max(1,n//eta**i) for i in range(s+1)],
                    "rungs":list(range(smax-s,levels))})
    return out

def hyperband(spec,dry_run=False):
    from .experiments import run,validate
    rungs=spec["rungs"];eta=spec.get("eta",3);schedule=brackets(len(rungs),eta)
    sizes=[c["data"]["stream_n"] for c in rungs]
    if any(b<=a for a,b in zip(sizes,sizes[1:])):raise ValueError("Increasing independent stream budgets required")
    # Require the same target type and input/feature dimension across rungs;
    # resource ratios are approximate unless stream sizes scale exactly by eta.
    if any(c["data"]["dataset"]!=rungs[0]["data"]["dataset"] for c in rungs):raise ValueError("Rungs must share dataset")
    max_trials=spec.get("max_trials",100);seed=spec.get("seed",42)
    cov=spec.get("coverage_penalty",1.);bp=spec.get("byte_penalty",0.);ref=spec.get("byte_reference",268435456)
    if max_trials<1 or min(cov,bp)<0 or ref<=0:raise ValueError("Invalid budget or objective")
    root=Path(spec.get("output","runs"))/"hyperband"/fingerprint(spec)[:16]
    history=[];spent=0;finalists=[]
    for bracket in schedule:
        s=bracket["bracket"]
        candidates=design(spec["axes"],min(bracket["counts"][0],max_trials),spec.get("design","sobol"),seed+s)
        active=[(i,v) for i,v in enumerate(candidates)]
        for j,ri in enumerate(bracket["rungs"]):
            results=[]
            for i,v in active:
                if spent>=max_trials:break
                cfg=assign(rungs[ri],v)
                cfg["name"]=f"hb_{fingerprint(spec)[:10]}_{s}_{ri}_{i}"
                cfg.setdefault("eval",{})["label_free_selection"]=True
                row={"index":i,"values":v}
                try:
                    validate(cfg);row["estimate"]=estimate(cfg)
                    if not dry_run:
                        path=Path(cfg.get("output","runs"))/cfg["name"]/fingerprint(cfg)[:16]
                        if (path/"status.json").exists() and json.loads((path/"status.json").read_text())["state"]=="completed":
                            result=json.loads((path/"summary.json").read_text())
                        else:path,result=run(cfg)
                        q=result["label_free_selection"];err=q["relative_mse"]
                        if err is None or not np.isfinite(err):raise ValueError("Undefined selection objective")
                        row.update(run=str(path),objective=float(err+cov*(1-q["coverage"])+bp*result["state_bytes_estimate"]/ref))
                except Exception as error:row["failure"]=repr(error)
                results.append(row);spent+=1
            record={"bracket":s,"rung":ri,"rows":results};history.append(record)
            valid=[v for v in results if "failure" not in v and (dry_run or "objective" in v)]
            if not dry_run:valid.sort(key=lambda v:(v["objective"],v["index"]))
            if j+1<len(bracket["rungs"]):
                active=[(v["index"],v["values"]) for v in valid[:bracket["counts"][j+1]]]
                record["promoted"]=[i for i,_ in active]
            elif not dry_run:finalists.extend(valid)
            if not dry_run:atomic_json(root/"history.json",{"history":history,"spent":spent})
            if spent>=max_trials or not valid:break
        if spent>=max_trials:break
    return {"path":str(root),"schedule":schedule,"evaluations":spent,"history":history,
            "best":min(finalists,key=lambda v:v["objective"]) if finalists else None,
            "note":"Hyperband bracket arithmetic with independent, complete development rungs; not checkpoint-continuation Hyperband","dry_run":dry_run}

def parallel(spec,dry_run=False):
    """Independent configs, one lane per explicitly specified slot.

    Each worker starts a fresh Python process and writes separate logs.
    CUDA slots are physical CUDA_VISIBLE_DEVICES selectors; child uses cuda:0.
    Multiple CPU lanes are allowed. No shared learner or concurrent mutation.
    """
    from .experiments import validate
    configs=spec["configs"];slots=spec.get("slots",["cpu"])
    if not configs or len(configs)>spec.get("max_jobs",1000) or not slots or len(slots)>64:
        raise ValueError("Invalid parallel job limits")
    gpu=[s for s in slots if s!="cpu"]
    if any(not isinstance(s,str) or (s!="cpu" and (not s.startswith("cuda:") or not s[5:].isdigit())) for s in slots) or len(set(gpu))!=len(gpu):
        raise ValueError("Use cpu or unique cuda:<physical index> slots")
    root=Path(spec.get("output","runs"))/"parallel"/fingerprint(spec)[:16]
    jobs=[];seen=set()
    for i,cfg in enumerate(configs):
        slot=slots[i%len(slots)]
        cfg={**cfg,"device":"cpu" if slot=="cpu" else "cuda:0"}
        validate(cfg)
        # Job-level device is recorded in addition to the child configuration.
        key=fingerprint(cfg)
        if key in seen:raise ValueError("Duplicate resolved parallel config")
        seen.add(key);jobs.append((i,slot,cfg))
    if dry_run:return {"jobs":[{"index":i,"slot":s,"estimate":estimate(c)} for i,s,c in jobs],"dry_run":True}
    def lane(jobs):
        results=[]
        for i,slot,cfg in jobs:
            path=root/str(i);path.mkdir(parents=True,exist_ok=True)
            result=path/"result.json"
            if result.exists():
                old=json.loads(result.read_text())
                if old["returncode"]==0:results.append(old);continue
            atomic_json(path/"config.json",cfg)
            env=os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"]="" if slot=="cpu" else slot[5:]
            env["OMP_NUM_THREADS"]=str(spec.get("threads_per_worker",1))
            env["MKL_NUM_THREADS"]=env["OMP_NUM_THREADS"]
            with (path/"stdout.log").open("w") as out,(path/"stderr.log").open("w") as err:
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/"run.py"),"train","--config",str(path/"config.json")],env=env,stdout=out,stderr=err)
            row={"index":i,"slot":slot,"returncode":proc.returncode,"path":str(path)}
            atomic_json(result,row);results.append(row)
        return results
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        groups=[jobs[i::len(slots)] for i in range(len(slots))]
        rows=sorted([r for result in pool.map(lane,groups) for r in result],key=lambda r:r["index"])
    out={"jobs":rows,"completed":sum(r["returncode"]==0 for r in rows),"path":str(root)}
    atomic_json(root/"summary.json",out);return out
