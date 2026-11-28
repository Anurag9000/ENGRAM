"""Checkpoint continuation successive halving on one fixed stream order.

All candidates use the same complete dataset and split configuration.
Resource is the number of prefix observations consumed. A promoted candidate
continues from its own checkpoint; it is never reinitialized at a new rung.
Short prefixes may not include all future regimes; that is a limitation of
prefix-based allocation, not hidden by changing the stream order.
"""
from pathlib import Path
from copy import deepcopy
import json,math
import numpy as np
from .design import design,assign,estimate
from .utils import atomic_json,fingerprint

def successive_halving(spec,dry_run=False):
    from .experiments import run,validate
    base=spec["base_config"];rungs=spec["budgets"];total=base["data"]["stream_n"]
    eta=spec.get("eta",2);trials=spec.get("trials",8);max_updates=spec.get("max_updates",total*trials)
    if not rungs or any(not isinstance(r,int) or r<1 for r in rungs) or any(b<=a for a,b in zip(rungs,rungs[1:])) or rungs[-1]!=total or eta<2 or not isinstance(eta,int) or trials<1 or max_updates<1:
        raise ValueError("Increasing prefix budgets ending at full stream size required")
    # Changes to data/order/seed would violate equal-prefix comparability.
    allowed=("cluster.","views","transforms","model.")
    if any(not k.startswith(allowed) for k in spec["axes"]):raise ValueError("Only learner, view, transform and model hyperparameters may vary")
    coverage_penalty=spec.get("coverage_penalty",1.);byte_penalty=spec.get("byte_penalty",0.);byte_ref=spec.get("byte_reference",268435456)
    if min(coverage_penalty,byte_penalty)<0 or byte_ref<=0:raise ValueError("Invalid objective")
    values=design(spec["axes"],trials,spec.get("design","sobol"),spec.get("seed",42))
    if not values:raise ValueError("No candidates")
    root=Path(spec.get("output","runs"))/"continuation"/fingerprint(spec)[:16]
    configs=[]
    for i,v in enumerate(values):
        cfg=assign(base,v);cfg["name"]=f"continuation_{fingerprint(spec)[:10]}_{i}"
        cfg["output"]=str(root/"trials");cfg.setdefault("eval",{})["label_free_selection"]=True
        # Evaluator-only labels are not exposed by intermediate rungs.
        cfg["eval"]["checkpoint_probes"]=False
        validate(cfg);configs.append(cfg)
    active=list(range(len(values)));history=[];spent=0;last=0
    for j,budget in enumerate(rungs):
        if spent+len(active)*(budget-last)>max_updates:raise ValueError("Update budget cannot fund whole next rung")
        rows=[]
        for i in active:
            cfg=configs[i];row={"candidate":i,"values":values[i],"prefix":budget,"new_updates":budget-last}
            if dry_run:row["estimate"]=estimate(cfg)
            else:
                path=Path(cfg["output"])/cfg["name"]/fingerprint(cfg)[:16]
                rec=root/"rungs"/str(j)/(str(i)+".json")
                if rec.exists():
                    row=json.loads(rec.read_text())
                    if row["candidate"]!=i or row["prefix"]!=budget:raise ValueError("Invalid rung record")
                else:
                    checkpoint=path/"checkpoint.json";status=path/"status.json"
                    cursor=json.loads(checkpoint.read_text())["cursor"] if checkpoint.exists() else 0
                    if cursor>budget:raise ValueError("Checkpoint past missing rung result")
                    try:
                        if cursor==budget and status.exists():
                            state=json.loads(status.read_text())["state"]
                            expected="completed" if budget==total else "paused"
                            if state==expected:
                                s=json.loads((path/("summary.json" if budget==total else "prefix_summary.json")).read_text())
                            else:_,s=run(cfg,resume=path,stop_after=budget)
                        else:
                            _,s=run(cfg,resume=path if checkpoint.exists() else None,stop_after=budget)
                        q=s["label_free_selection"];err=q["relative_mse"]
                        if err is None or not np.isfinite(err):raise ValueError("Undefined common-target objective")
                        row.update(path=str(path),objective=float(err+coverage_penalty*(1-q["coverage"])+byte_penalty*s["state_bytes_estimate"]/byte_ref))
                    except Exception as error:row["failure"]=repr(error)
                    atomic_json(rec,row)
            rows.append(row)
        spent+=len(active)*(budget-last);last=budget
        good=[r for r in rows if "failure" not in r]
        if not dry_run:good.sort(key=lambda r:(r["objective"],r["candidate"]))
        take=max(1,math.ceil(len(good)/eta)) if j+1<len(rungs) else len(good)
        active=[r["candidate"] for r in good[:take]]
        history.append({"rung":j,"budget":budget,"rows":rows,"promoted":active})
        if not dry_run:atomic_json(root/"history.json",{"history":history,"planned_update_charges":spent,"active":active})
        if not active:break
    final=history[-1]["rows"] if history and history[-1]["budget"]==total and not dry_run else []
    final=[r for r in final if "objective" in r]
    return {"path":str(root),"history":history,"planned_update_charges":spent,"active":active,
            "best":min(final,key=lambda r:(r["objective"],r["candidate"])) if final else None,"dry_run":dry_run,
            "note":"Same-stream checkpoint continuation; prefix ranking may miss later regimes. Only unlabeled common-target scores select candidates."}
