"""Whole-policy null-path calibration for structural events.

This is a finite synthetic development experiment, not a universal guarantee
of component equivalence. Independent paths are the statistical units.
Any post-warmup selected event on a stationary null is an alarm; merges
can in fact be beneficial duplicate cleanup, so this is conservative.
"""
from pathlib import Path
import numpy as np
from scipy.stats import beta
from .design import assign,design
from .utils import fingerprint,atomic_json

EVENTS=("birth","merge","split")
def upper_binomial(k,n,delta):
    """One-sided exact Clopper-Pearson upper limit."""
    if not 0<=k<=n or n<1 or not 0<delta<1:raise ValueError("Invalid binomial confidence limit")
    return 1. if k==n else float(beta.ppf(1-delta,k+1,n-k))

def paths(n,horizon,dimension,seed,null="gaussian",df=5.,rho=.6,scale=.1,shift_at=None,shift=2.):
    if min(n,horizon,dimension)<1 or scale<=0:raise ValueError("Invalid path shape")
    rng=np.random.default_rng(seed)
    for _ in range(n):
        if null=="gaussian":x=rng.normal(size=(horizon,dimension))
        elif null=="student_t":
            if df<=2:raise ValueError("Finite variance t null needs df>2")
            x=rng.standard_t(df,size=(horizon,dimension))*np.sqrt((df-2)/df)
        elif null=="ar1":
            if not -1<rho<1:raise ValueError("Stationary AR1 needs |rho|<1")
            x=rng.normal(size=(horizon,dimension))
            for j in range(1,horizon):x[j]=rho*x[j-1]+np.sqrt(1-rho*rho)*x[j]
        else:raise ValueError("Unknown null")
        x*=scale
        if shift_at is not None:x[shift_at:,0]+=shift
        yield x

def path_events(cfg,x,warmup):
    from .experiments import make_learner,feature_fn
    learner=make_learner(cfg);transform,_=feature_fn(cfg)
    first={k:None for k in EVENTS};counts={k:0 for k in EVENTS}
    for t,z in enumerate(x):
        v=transform(z);a=learner.predict(v);event=learner.observe(v,a)
        if t<warmup:continue
        for kind in EVENTS:
            if event.get("kind")==kind or event.get(kind):
                counts[kind]+=1
                if first[kind] is None:first[kind]=t
    return {"first":first,"counts":counts,"components":len(learner.components),"rejected":learner.rejected}

def calibrate_structure(spec,dry_run=False):
    from .experiments import validate
    base=spec["base_config"];h=spec.get("horizon",128);warm=spec.get("warmup",32)
    n=spec.get("calibration_paths",100);n_eval=spec.get("evaluation_paths",100)
    alpha=spec.get("alpha",.1);confidence=spec.get("confidence",.95);seed=spec.get("seed",42)
    selected=spec.get("events",["birth"]);nulls=spec.get("nulls",["gaussian"])
    change=spec.get("change_at",h//2);dimension=spec.get("dimension",base["data"].get("d",8))
    if base["model"]["id"]!="identity" or base["data"]["dataset"]!="synthetic" or base.get("cache",{}).get("enabled"):
        raise ValueError("Independent synthetic vector paths only")
    if not 0<=warm<change<h or min(n,n_eval,dimension)<1 or not 0<alpha<1 or not 0<confidence<1 or not selected or len(set(selected))!=len(selected) or any(k not in EVENTS for k in selected) or not nulls or len(set(nulls))!=len(nulls) or any(k not in ("gaussian","student_t","ar1") for k in nulls):
        raise ValueError("Invalid structural calibration protocol")
    candidates=design(spec["axes"],spec.get("trials",16),spec.get("design","sobol"),seed)
    if not candidates:raise ValueError("Need candidates")
    configs=[assign(base,v) for v in candidates]
    for c in configs:
        validate(c)
        if c["cluster"]["mode"] not in ("view_medoid","hybrid","dp_means"):
            raise ValueError("Supported structural event contracts: view_medoid, hybrid, dp_means")
    delta=(1-confidence)/(len(configs)*len(nulls))
    if dry_run:return {"candidates":len(configs),"null_families":nulls,"calibration_paths_per_candidate_null":n,
        "best_possible_upper_bound":upper_binomial(0,n,delta),"target":alpha,
        "calibration_can_certify_zero_alarms":upper_binomial(0,n,delta)<=alpha,
        "note":"Upper confidence bound for any selected structural event; simultaneous Bonferroni across candidates/nulls"}
    kwargs=dict(df=spec.get("df",5.),rho=spec.get("rho",.6),scale=spec.get("scale",.1))
    rng=np.random.SeedSequence(seed).spawn(3*len(nulls))
    rows=[]
    for v,cfg in zip(candidates,configs):
        per={}
        for j,null in enumerate(nulls):
            null_events=[path_events(cfg,x,warm) for x in paths(n,h,dimension,rng[j],null,**kwargs)]
            alarms=sum(any(r["first"][k] is not None for k in selected) for r in null_events)
            per[null]={"alarms":alarms,"paths":n,"fraction":alarms/n,"upper":upper_binomial(alarms,n,delta)}
        rows.append({"values":v,"null":per,"certified_on_calibration":all(q["upper"]<=alpha for q in per.values())})
    # Choose the most conservative feasible policy by worst upper bound,
    # then configuration order. No shifted evaluation feedback is used.
    eligible=[i for i,r in enumerate(rows) if r["certified_on_calibration"]]
    chosen=min(eligible,key=lambda i:(max(v["upper"] for v in rows[i]["null"].values()),i)) if eligible else None
    evaluation={}
    if chosen is not None:
        cfg=configs[chosen]
        for j,null in enumerate(nulls):
            control=[path_events(cfg,x,warm) for x in paths(n_eval,h,dimension,rng[len(nulls)+j],null,**kwargs)]
            changed=[path_events(cfg,x,warm) for x in paths(n_eval,h,dimension,rng[2*len(nulls)+j],null,shift_at=change,shift=spec.get("shift",2.),**kwargs)]
            def first(r):
                z=[r["first"][k] for k in selected if r["first"][k] is not None]
                return min(z) if z else None
            firsts=[first(r) for r in changed];delays=[t-change for t in firsts if t is not None and t>=change]
            k=sum(first(r) is not None for r in control)
            evaluation[null]={"null_alarm_fraction":k/n_eval,"null_upper":upper_binomial(k,n_eval,(1-confidence)/len(nulls)),
                "prechange_alarm_fraction":sum(t is not None and t<change for t in firsts)/n_eval,
                "postchange_first_alarm_fraction":len(delays)/n_eval,
                "mean_delay":float(np.mean(delays)) if delays else None}
    root=Path(spec.get("output","runs"))/"structure_calibration"/fingerprint(spec)[:16]
    out={"candidates":rows,"selected_index":chosen,"selected_values":None if chosen is None else candidates[chosen],
         "evaluation":evaluation,"alpha":alpha,"confidence":confidence,"warmup":warm,"horizon":h,"events":selected,
         "note":"Simulated null-specific, finite-horizon path alarms. No guarantee on real streams or semantic validity of births/merges/splits."}
    if (root/"summary.json").exists():raise FileExistsError("Calibration study exists")
    atomic_json(root/"config.json",spec);atomic_json(root/"summary.json",out)
    return out
