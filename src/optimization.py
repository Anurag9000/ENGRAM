"""Bounded black-box optimization over finite, explicitly specified axes.

Candidates are selected using only a common unlabeled development target.
A single objective with optional coverage/bytes penalties is declared before
execution. No semantic metric or official test is consumed by this scheduler.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import math,json
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,ConstantKernel
from .design import assign
from .utils import fingerprint,atomic_json

def discrete_space(axes,max_candidates=10000):
    if not axes or any(not isinstance(v,list) or not v for v in axes.values()):
        raise ValueError("Finite nonempty axes")
    keys=list(axes);levels=[axes[k] for k in keys]
    total=math.prod(map(len,levels))
    if total>max_candidates or total*sum(map(len,levels))>4_000_000:raise ValueError("Finite candidate/encoding cap exceeded; narrow the search")
    if any(len({fingerprint(v) for v in a})!=len(a) for a in levels):raise ValueError("Duplicate levels")
    indices=list(product(*(range(len(a)) for a in levels)))
    values=[dict(zip(keys,[a[j] for a,j in zip(levels,idx)])) for idx in indices]
    # One-hot treats arbitrary JSON levels as categories; no invented ordinal scale.
    offsets=np.r_[0,np.cumsum(list(map(len,levels)))[:-1]]
    enc=np.zeros((total,sum(map(len,levels))))
    enc[np.arange(total)[:,None],np.asarray(indices)+offsets]=1.
    return values,np.array(indices),enc

def choose_candidate(indices,encoded,history,method="bayesian_optimization",seed=42,initial=4,beam=3):
    if initial<1 or beam<1:raise ValueError("Positive initial design and beam")
    n=len(indices);done={int(row["index"]) for row in history}
    remaining=np.array([j for j in range(n) if j not in done],int)
    if not len(remaining):return None
    rng=np.random.default_rng(np.random.SeedSequence([seed,len(history)]))
    valid=[r for r in history if r.get("objective") is not None and np.isfinite(r["objective"])]
    if len(valid)<initial:return int(rng.choice(remaining))
    ordered=sorted(valid,key=lambda r:(r["objective"],r["index"]))
    if method=="bayesian_optimization":
        ids=[r["index"] for r in valid];y=np.array([r["objective"] for r in valid])
        # Fixed kernel and nugget; avoids fitting noisy length scales to a tiny screen.
        gp=GaussianProcessRegressor(kernel=ConstantKernel(1.,constant_value_bounds="fixed")*RBF(1.,"fixed"),
                                    alpha=1e-6,normalize_y=True,optimizer=None)
        gp.fit(encoded[ids],y);mean,sd=gp.predict(encoded[remaining],return_std=True)
        improve=y.min()-mean
        z=np.divide(improve,sd,out=np.zeros_like(sd),where=sd>0)
        ei=improve*norm.cdf(z)+sd*norm.pdf(z)
        return int(remaining[np.argmax(ei)])
    parents=[r["index"] for r in ordered[:beam]]
    if method=="beam_search":
        d=np.min(np.sum(indices[remaining,None,:]!=indices[np.array(parents)][None,:,:],axis=-1),axis=1)
        return int(remaining[np.argmin(d)])
    if method=="evolutionary_search":
        a,b=rng.choice(parents,size=2,replace=True)
        child=np.where(rng.random(indices.shape[1])<.5,indices[a],indices[b]).copy()
        col=int(rng.integers(indices.shape[1]));child[col]=rng.choice(np.unique(indices[:,col]))
        d=np.sum(indices[remaining]!=child,axis=1);near=remaining[d==d.min()]
        return int(rng.choice(near))
    raise ValueError("Unknown optimization method")

def optimize(spec,dry_run=False):
    from .experiments import validate,run
    base=spec["base_config"];method=spec.get("method","bayesian_optimization")
    if method not in ("bayesian_optimization","evolutionary_search","beam_search"):raise ValueError("Unknown optimization method")
    values,idx,enc=discrete_space(spec["axes"],spec.get("max_candidates",10000))
    trials=min(len(values),spec.get("trials",20));seeds=spec.get("seeds",[base["seed"]])
    if trials<1 or not seeds or len(set(seeds))!=len(seeds):raise ValueError("Invalid trials/seeds")
    coverage_penalty=spec.get("coverage_penalty",1.);byte_penalty=spec.get("byte_penalty",0.)
    byte_reference=spec.get("byte_reference",268435456)
    if min(coverage_penalty,byte_penalty)<0 or byte_reference<=0:raise ValueError("Invalid objective")
    root=Path(spec.get("output","runs"))/"optimization"/fingerprint(spec)[:16]
    valid=[];rejected=[]
    for i,v in enumerate(values):
        try:
            cfg=assign(base,v);cfg.setdefault("eval",{})["label_free_selection"]=True
            validate(cfg);valid.append(i)
        except (ValueError,KeyError,TypeError) as e:rejected.append({"index":i,"reason":str(e)})
    if not valid:raise ValueError("No valid candidates")
    if dry_run:return {"valid":len(valid),"rejected":rejected,"max_trials":min(trials,len(valid)),"runs_per_trial":len(seeds)}
    state=root/"optimization.json"
    history=json.loads(state.read_text())["history"] if state.exists() else []
    banned=[{"index":r["index"],"objective":None} for r in rejected]
    while len(history)<min(trials,len(valid)):
        i=choose_candidate(idx,enc,history+banned,method,spec.get("seed",42),spec.get("initial",4),spec.get("beam",3))
        if i is None:break
        rows=[];failure=None
        for seed in seeds:
            cfg=assign(base,values[i]);cfg["seed"]=seed
            cfg.setdefault("eval",{})["label_free_selection"]=True
            cfg["name"]=f"opt_{fingerprint(spec)[:10]}_{i}_{seed}"
            path=Path(cfg.get("output","runs"))/cfg["name"]/fingerprint(cfg)[:16]
            try:
                if (path/"status.json").exists() and json.loads((path/"status.json").read_text())["state"]=="completed":
                    s=json.loads((path/"summary.json").read_text())
                else:path,s=run(cfg)
                q=s["label_free_selection"];error=q["relative_mse"]
                if error is None or not np.isfinite(error):raise ValueError("Undefined common-target score")
                obj=error+coverage_penalty*(1-q["coverage"])+byte_penalty*s["state_bytes_estimate"]/byte_reference
                rows.append({"seed":seed,"run":str(path),"objective":float(obj),"relative_mse":error,"coverage":q["coverage"],"bytes":s["state_bytes_estimate"]})
            except Exception as e:
                failure=repr(e);break
        history.append({"index":i,"values":values[i],"objective":float(np.mean([r["objective"] for r in rows])) if failure is None else None,
                        "runs":rows,"failure":failure})
        atomic_json(state,{"history":history,"rejected":rejected,"method":method,"selection":"label-free common-target development score"})
    good=[r for r in history if r["objective"] is not None]
    return {"path":str(root),"evaluated":len(history),"valid_candidates":len(valid),"best":min(good,key=lambda r:r["objective"]) if good else None,
            "failed":len(history)-len(good),"method":method}
