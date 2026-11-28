"""Executable causal/checkpoint audit of declared sample-stream configurations.

An audit is evidence for the finite tested prefix and environment, not a
mathematical proof for all inputs. No neural weights or datasets are downloaded.
Non-synthetic/external-model configs are reported as not exercised.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from .utils import atomic_json,fingerprint,seed_all,environment
from .provenance import code_identity
from .registry import availability
from .campaign import method_ids

def audit_config(cfg,prefix=12,suffix=6):
    from .experiments import validate,prepare,feature_fn,make_learner,restore_learner
    if min(prefix,suffix)<1:raise ValueError("Positive audit prefix and suffix")
    cfg=deepcopy(cfg)
    if cfg["data"]["dataset"]!="synthetic" or cfg["model"]["id"]!="identity":
        return {"status":"not_exercised","reason":"External data or model required"}
    missing=sorted(i for i in method_ids(cfg) if availability(i)=="missing_dependency")
    if missing:return {"status":"unavailable","methods":missing}
    cfg.pop("cache",None)
    validate(cfg);seed_all(cfg["seed"])
    x,_,_,_,splits=prepare(cfg);transform,_=feature_fn(cfg)
    ids=splits["stream"]
    if len(ids)<prefix+suffix:raise ValueError("Audit length exceeds stream")
    m=make_learner(cfg)
    def step(model,i):
        if hasattr(model,"selected_indices") and hasattr(transform,"subset"):
            z=transform.subset(x[i],model.selected_indices())
        else:z=transform(x[i])
        before=fingerprint(model.snapshot());a=model.predict(z)
        if fingerprint(model.snapshot())!=before:raise AssertionError("predict mutated state")
        if a!=model.predict(z):raise AssertionError("repeated prediction changed")
        event=model.observe(z,a)
        if model.nbytes()>model.params.get("max_state_bytes",float("inf")):raise AssertionError("State budget exceeded")
        return a,event
    for i in ids[:prefix]:step(m,i)
    state=json.loads(json.dumps(m.snapshot(),allow_nan=False));r=restore_learner(state)
    if fingerprint(r.snapshot())!=fingerprint(state):raise AssertionError("Restore state differs")
    for i in ids[prefix:prefix+suffix]:
        if step(m,i)!=step(r,i):raise AssertionError("Resume prediction or event differs")
        if fingerprint(m.snapshot())!=fingerprint(r.snapshot()):raise AssertionError("Resume state differs")
    return {"status":"passed","prefix":prefix,"suffix":suffix,"mode":cfg["cluster"]["mode"],
            "state_hash":fingerprint(m.snapshot()),"state_bytes_estimate":m.nbytes(),
            "note":"Prediction purity, repeatability, byte cap and checkpoint continuation on one finite prefix."}

def audit_directory(configs,output=None,prefix=12,suffix=6):
    rows=[]
    for p in sorted(Path(configs).glob("*.json")):
        try:
            cfg=json.loads(p.read_text())
            if not isinstance(cfg,dict) or not {"data","stream","model","cluster","transforms"}<=set(cfg):
                rows.append({"config":str(p),"status":"not_exercised","reason":"Separate experiment runner"});continue
            row=audit_config(cfg,prefix,suffix)
        except Exception as e:
            row={"status":"failed","reason":repr(e)}
        rows.append({"config":str(p),**row})
    result={"schema_version":1,"code_hash":code_identity(),"environment":environment(),
            "counts":dict(Counter(r["status"] for r in rows)),"configs":rows,
            "note":"Finite synthetic identity-model sample-stream audit; does not replace method fidelity, real data, GPU or independent experiment validation."}
    if output:atomic_json(output,result)
    return result
