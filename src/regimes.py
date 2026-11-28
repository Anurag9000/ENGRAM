"""Separate causal window-level clustering experiment.

Window identities are not semantic class predictions. Trailing windows are
evaluated only at their end time. Labels are not provided to the window learner.
"""
import json,time
from collections import deque
from pathlib import Path
import numpy as np
from .experiments import validate,prepare,feature_fn,manifest
from .views import ViewExtractor,validate_views
from .view_engrams import ViewEngram
from .utils import atomic_json,fingerprint,seed_all

def run_regime(spec):
    cfg=spec["base_config"]
    validate(cfg)
    if cfg.get("views"): raise ValueError("Base extractor must return vectors")
    w=spec["window"]; length=w["length"];stride=w["stride"]
    if length<2 or stride<1: raise ValueError("Invalid window")
    views=validate_views(spec["window_views"],"window")
    seed_all(cfg["seed"],cfg["model"]["id"]!="identity")
    x,_,_,_,splits=prepare(cfg)
    feature,model_hash=feature_fn(cfg)
    extractor=ViewExtractor(None,views,model_kind="window")
    learner=ViewEngram(views,**spec["cluster"])
    root=Path(cfg.get("output","runs"))/"regimes"/fingerprint(spec)[:16]
    if (root/"status.json").exists(): raise FileExistsError("Regime run already exists")
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/"config.json",spec)
    atomic_json(root/"manifest.json",manifest(cfg,x,splits,model_hash))
    atomic_json(root/"status.json",{"state":"running"})
    window=deque(maxlen=length);window_ids=deque(maxlen=length); events=[]; start=time.perf_counter()
    budget=spec.get("max_total_state_bytes",536870912)
    try:
        for t,idx in enumerate(splits["stream"]):
            z=np.asarray(feature(x[idx]),float)
            if z.ndim!=1: raise ValueError("Expected pointwise vector")
            window.append(z.copy());window_ids.append(int(idx))
            bytes_window=sum(a.nbytes for a in window)
            if bytes_window+learner.params["max_state_bytes"]>budget:
                raise MemoryError("Window plus reserved learner budget exceeds total cap")
            if len(window)<length or (t+1-length)%stride: continue
            typed=extractor.extract_observations(np.stack(window),sample_ids=tuple(window_ids),time_range=(t-length+1,t))
            view=tuple(o.value for o in typed)
            a=learner.predict(view)
            event=learner.observe(view,a)
            events.append({"end_t":t,"start_t":t-length+1,"window_id":len(events),
                "prediction":a["id"],"score":a["score"],"new":a["new"],
                "event":event["kind"],"assigned":event["id"],"components":len(learner.components),
                "state_bytes_estimate":learner.nbytes()+bytes_window,
                "view_provenance":[o.provenance() for o in typed]})
        atomic_json(root/"checkpoint.json",{"learner":learner.snapshot(),"window":[a.tolist() for a in window]})
        with (root/"events.jsonl").open("w") as f:
            for e in events: f.write(json.dumps(e,allow_nan=False)+"\n")
        out={"task":"window_regime_discovery","windows":len(events),"components":len(learner.components),
             "births":sum(e["event"]=="birth" for e in events),
             "runtime_s":time.perf_counter()-start,"semantic_accuracy":None,
             "note":"No semantic readout: window clusters are not image classes."}
        atomic_json(root/"regime_summary.json",out)
        atomic_json(root/"status.json",{"state":"completed"})
        return root,out
    except Exception as e:
        atomic_json(root/"status.json",{"state":"failed","error":repr(e)})
        raise
