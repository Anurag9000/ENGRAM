"""Independent synthetic null calibration and change detection benchmark."""
from pathlib import Path
import numpy as np
from .sequential import calibrate_max,first_alarm
from .utils import fingerprint,atomic_json

def run_detector(cfg):
    spec=cfg["detector"];h=cfg.get("horizon",256);change=cfg.get("change_at",h//2)
    n=cfg.get("calibration_paths",99);n_eval=cfg.get("evaluation_paths",100)
    if not 0<change<h or min(n,n_eval)<1:raise ValueError("Invalid benchmark")
    rngs=np.random.SeedSequence(cfg.get("seed",42)).spawn(3)
    def paths(rng,n,shift=False):
        for _ in range(n):
            a=rng.normal(size=h)
            if shift:a[change:]+=cfg.get("mean_shift",1.)
            yield a
    threshold=calibrate_max(spec,paths(np.random.default_rng(rngs[0]),n),cfg.get("alpha",.05))
    null=[first_alarm(spec,x,threshold) for x in paths(np.random.default_rng(rngs[1]),n_eval)]
    alarms=[first_alarm(spec,x,threshold) for x in paths(np.random.default_rng(rngs[2]),n_eval,True)]
    delays=[a-change for a in alarms if a is not None and a>=change]
    out={"threshold":threshold,"horizon":h,"change_at":change,"calibration_paths":n,"evaluation_paths":n_eval,
         "null_alarm_fraction":float(np.mean([a is not None for a in null])),
         "prechange_alarm_fraction":float(np.mean([a is not None and a<change for a in alarms])),
         "postchange_first_detection_fraction":len(delays)/n_eval,
         "mean_detection_delay":float(np.mean(delays)) if delays else None,
         "note":"Independent synthetic paths; first alarm only, fixed finite horizon."}
    root=Path(cfg.get("output","runs"))/"detectors"/fingerprint(cfg)[:16]
    if (root/"summary_detector.json").exists():raise FileExistsError("Run exists")
    atomic_json(root/"config.json",cfg);atomic_json(root/"summary_detector.json",out)
    return root,out
