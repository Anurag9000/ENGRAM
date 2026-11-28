"""Separate partition-posterior experiment, without false persistent IDs."""
from pathlib import Path
import json
import numpy as np
from .experiments import prepare,feature_fn
from .particle_mixture import ParticleMixture
from .utils import fingerprint,atomic_json

def run_particles(spec):
    cfg=spec["base_config"]
    if cfg.get("views"):raise ValueError("Particle mixtures require vector observations")
    x,_,_,_,splits=prepare(cfg);transform,identity=feature_fn(cfg)
    m=ParticleMixture(**spec["particle"])
    root=Path(cfg.get("output","runs"))/"particles"/fingerprint(spec)[:16]
    if (root/"status.json").exists():raise FileExistsError("Run exists")
    atomic_json(root/"config.json",spec);atomic_json(root/"status.json",{"state":"running"})
    trace=[]
    try:
        for t,i in enumerate(splits["stream"]):
            z=transform(x[i]);pred=m.predict(z);event=m.observe(z)
            trace.append({"t":t,"p_new":pred["p_new"],**event})
        out={"task":"particle_partition_posterior","observations":m.time,
             "mean_prequential_nll":float(-np.mean([r["log_predictive"] for r in trace])),
             "posterior_mean_components":trace[-1]["posterior_mean_components"],
             "resampling_count":sum(r["resampled"] for r in trace),"model_hash":identity,
             "state_bytes_estimate":m.nbytes(),"semantic_accuracy":None}
        with (root/"events.jsonl").open("w") as f:
            for r in trace:f.write(json.dumps(r,allow_nan=False)+"\n")
        atomic_json(root/"checkpoint.json",m.snapshot());atomic_json(root/"summary_particle.json",out)
        atomic_json(root/"status.json",{"state":"completed"});return root,out
    except Exception as e:
        atomic_json(root/"status.json",{"state":"failed","error":repr(e)});raise
