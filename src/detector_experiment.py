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
            null=cfg.get("null","gaussian");dim=cfg.get("dimension",1)
            if dim<1:raise ValueError("Positive dimension")
            if null=="gaussian":a=rng.normal(size=(h,dim))
            elif null=="student_t":
                df=cfg.get("df",5.)
                if df<=2:raise ValueError("Finite variance Student-t null requires df>2")
                a=rng.standard_t(df,size=(h,dim))*np.sqrt((df-2)/df)
            elif null=="ar1":
                rho=cfg.get("rho",.6)
                if not -1<rho<1:raise ValueError("Stationary AR1 requires |rho|<1")
                a=rng.normal(size=(h,dim))
                for i in range(1,h):a[i]=rho*a[i-1]+np.sqrt(1-rho*rho)*a[i]
            elif null=="uniform":a=rng.uniform(size=(h,dim))
            elif null=="rademacher":a=rng.choice([-1.,1.],size=(h,dim))
            else:raise ValueError("Unknown null")
            if shift:
                kind=cfg.get("shift","mean")
                if kind=="mean":a[change:]+=cfg.get("mean_shift",1.)
                elif kind=="variance":a[change:]*=cfg.get("variance_scale",2.)
                elif kind=="correlation":
                    if dim<2:raise ValueError("Correlation shift needs dimension>=2")
                    r=cfg.get("correlation",.8)
                    if not -1<r<1:raise ValueError("Correlation out of bounds")
                    a[change:,1]=r*a[change:,0]+np.sqrt(1-r*r)*a[change:,1]
                elif kind=="parity":
                    if null!="rademacher" or dim<3:raise ValueError("Parity shift requires at least three Rademacher coordinates")
                    a[change:,-1]=np.prod(a[change:,:-1],axis=1)
                elif kind=="tail":
                    if null!="gaussian":raise ValueError("Matched variance tail shift requires Gaussian null")
                    df=cfg.get("df",5.)
                    if df<=2:raise ValueError("Finite variance requires df>2")
                    a[change:]=rng.standard_t(df,size=(h-change,dim))*np.sqrt((df-2)/df)
                else:raise ValueError("Unknown shift")
                if null=="uniform":a=np.clip(a,0,1)
            yield a[:,0] if dim==1 else a
    threshold_mode=cfg.get("threshold_mode","rank_calibrated")
    if threshold_mode=="native_alarm":
        if spec["id"] not in ("adwin","kswin"):raise ValueError("Native-alarm mode needs binary upstream monitor")
        threshold=.5
    elif threshold_mode=="rank_calibrated":
        threshold=calibrate_max(spec,paths(np.random.default_rng(rngs[0]),n),cfg.get("alpha",.05))
    else:raise ValueError("Unknown threshold mode")
    null=[first_alarm(spec,x,threshold) for x in paths(np.random.default_rng(rngs[1]),n_eval)]
    alarms=[first_alarm(spec,x,threshold) for x in paths(np.random.default_rng(rngs[2]),n_eval,True)]
    delays=[a-change for a in alarms if a is not None and a>=change]
    out={"threshold":threshold,"threshold_mode":threshold_mode,"horizon":h,"change_at":change,"calibration_paths":0 if threshold_mode=="native_alarm" else n,"evaluation_paths":n_eval,
         "null_alarm_fraction":float(np.mean([a is not None for a in null])),
         "prechange_alarm_fraction":float(np.mean([a is not None and a<change for a in alarms])),
         "postchange_first_detection_fraction":len(delays)/n_eval,
         "mean_detection_delay":float(np.mean(delays)) if delays else None,
         "null":cfg.get("null","gaussian"),"shift":cfg.get("shift","mean"),"dimension":cfg.get("dimension",1),
         "note":"Independent synthetic paths; first alarm only, fixed finite horizon. Parametric validity is not implied by empirical calibration."}
    root=Path(cfg.get("output","runs"))/"detectors"/fingerprint(cfg)[:16]
    if (root/"summary_detector.json").exists():raise FileExistsError("Run exists")
    atomic_json(root/"config.json",cfg);atomic_json(root/"summary_detector.json",out)
    return root,out
