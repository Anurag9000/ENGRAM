"""Standalone operations on frozen snapshots and deterministic feature caches."""
import json
from pathlib import Path
import numpy as np
from .experiments import validate,prepare,feature_fn,manifest,restore_learner
from .utils import atomic_json,fingerprint,array_hash
from .calibration import fit_mapping,predict_labels
from .evaluation import clustering,semantic,probe_intrinsic,calibration_diagnostics
from .data import official_test
from .provenance import check_identity

def read(path):
    return json.loads(Path(path).read_text())

def frozen_run(path):
    root=Path(path); cfg=read(root/"config.json")
    if read(root/"status.json")["state"]!="completed": raise ValueError("Need completed run")
    ck=read(root/"checkpoint.json")
    model=restore_learner(ck["learner"])
    if model.time!=ck["cursor"]: raise ValueError("Checkpoint cursor mismatch")
    return root,cfg,model,ck

def verify_data(root,cfg):
    x,y,_,_,splits=prepare(cfg); transform,identity=feature_fn(cfg)
    new=manifest(cfg,x,splits,identity); old=read(root/"manifest.json")
    check_identity(old,new)
    return x,y,splits,transform

def extract_cache(cfg,split="stream"):
    if split not in ("stream","development","calibration"): raise ValueError("No test extraction")
    if not cfg.get("cache",{}).get("enabled",False): raise ValueError("Enable cache explicitly")
    x,y,_,_,splits=prepare(cfg); transform,identity=feature_fn(cfg)
    if hasattr(transform,"warm"):created=transform.warm(x[i] for i in splits[split])
    else:
        for i in splits[split]:transform(x[i])
        created=None
    return {"split":split,"samples":len(splits[split]),"new_cache_entries":created,"model_hash":identity,
            "split_hash":array_hash(splits[split])}

def calibrate(path,beta=0.):
    root,cfg,model,ck=frozen_run(path)
    if (root/"final_lock.json").exists(): raise ValueError("Final readout locked")
    x,y,splits,transform=verify_data(root,cfg)
    ids=splits["calibration"]
    before=fingerprint(model.snapshot())
    mapping=fit_mapping(model,[transform(x[i]) for i in ids],y[ids],beta,soft=cfg.get("eval",{}).get("soft",False))
    assert before==fingerprint(model.snapshot())
    atomic_json(root/"calibration"/"mapping.json",mapping)
    atomic_json(root/"calibration"/"manifest.json",{"checkpoint_hash":fingerprint(ck["learner"]),
        "calibration_hash":array_hash(ids),"beta":beta})
    return {"mapped_components":len(mapping["mapping"]),"total_components":len(model.components)}

def lock(path):
    root,cfg,model,ck=frozen_run(path)
    if cfg["data"]["dataset"]=="synthetic": raise ValueError("Synthetic has no official test")
    if (root/"final_lock.json").exists(): return read(root/"final_lock.json")
    mapping=read(root/"calibration"/"mapping.json")
    info={"config_hash":fingerprint(cfg),"checkpoint_hash":fingerprint(ck["learner"]),
          "mapping_hash":fingerprint(mapping),"manifest_hash":fingerprint(read(root/"manifest.json")),
          "purpose":"explicit final test lock; no later training or recalibration permitted in this run"}
    atomic_json(root/"final_lock.json",info)
    return info

def evaluate(path,split="development"):
    root,cfg,model,ck=frozen_run(path)
    mapping=read(root/"calibration"/"mapping.json")
    if split=="test":
        info=read(root/"final_lock.json")
        checks={"config_hash":fingerprint(cfg),"checkpoint_hash":fingerprint(ck["learner"]),
          "mapping_hash":fingerprint(mapping),"manifest_hash":fingerprint(read(root/"manifest.json"))}
        if any(info[k]!=v for k,v in checks.items()): raise ValueError("Final lock mismatch")
        result=root/"final_test.json"
        if result.exists(): return read(result)
        # Verify training data and the model first. The test split is opened only here.
        _,_,_,transform=verify_data(root,cfg)
        p=cfg["data"]
        if p["dataset"]=="core50":
            from .core50 import load_core50
            x,y,_=load_core50(p["root"],test=True,stride=p.get("stride",5),label_level=p.get("label_level","object"))
        else:x,y=official_test(p["dataset"],p.get("root","data"),False)
        z=[transform(v) for v in x]
    else:
        if split not in ("development","calibration"): raise ValueError("Unknown split")
        x,y,splits,transform=verify_data(root,cfg); ids=splits[split]
        z=[transform(x[i]) for i in ids];y=y[ids]
        result=root/(split+"_evaluation.json")
    before=fingerprint(model.snapshot())
    pred=predict_labels(model,z,mapping,cfg.get("eval",{}).get("soft",False))
    report={"split":split,"n":len(y),"semantic":semantic(y,pred),"clustering":clustering(model,z,y),
            "mapped_components":len(mapping["mapping"]),"total_components":len(model.components),
            "checkpoint_hash":fingerprint(ck["learner"])}
    if cfg.get("eval",{}).get("extended_metrics",False):
        report["intrinsic"]=probe_intrinsic(model,z,seed=cfg["seed"])
        report["calibration_diagnostics"]=calibration_diagnostics(model,z,y,mapping,cfg["eval"].get("soft",False))
    assert before==fingerprint(model.snapshot())
    atomic_json(result,report);return report
