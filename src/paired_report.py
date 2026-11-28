"""Matched run comparison; independent seeds are the resampling unit."""
import numpy as np
from scipy import stats
import json
from pathlib import Path
from .utils import fingerprint

def paired_difference(a,b,confidence=.95,bootstrap=2000,seed=42):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("At least two independent paired runs")
    if not 0<confidence<1 or bootstrap<100:raise ValueError("Invalid interval specification")
    d=a-b;n=len(d);sd=d.std(ddof=1);rng=np.random.default_rng(seed)
    samples=rng.choice(d,size=(bootstrap,n),replace=True).mean(1)
    q=(1-confidence)/2
    t=float(stats.t.ppf(1-q,n-1))*sd/np.sqrt(n)
    return {"pairs":n,"differences":d.tolist(),"mean":float(d.mean()),"sample_sd":float(sd),
         "t_interval":[float(d.mean()-t),float(d.mean()+t)],
         "bootstrap_percentile_interval":np.quantile(samples,[q,1-q]).tolist(),
         "confidence":confidence,"paired_standardized_effect":float(d.mean()/sd) if sd>0 else None,
         "note":"Independent paired runs assumed; small-n bootstrap is descriptive, not a guarantee."}

def compare_runs(a_paths,b_paths,metric="development.semantic.accuracy"):
    def load(paths):
        out={}
        for path in paths:
            root=Path(path)
            cfg=json.loads((root/"config.json").read_text());mf=json.loads((root/"manifest.json").read_text())
            status=json.loads((root/"status.json").read_text())
            if status["state"]!="completed":raise ValueError("Need completed runs")
            s=json.loads((root/"summary.json").read_text())
            for key in metric.split("."):s=s[key]
            key=fingerprint([cfg["seed"],mf["data_hash"],mf["split_hashes"],mf["model_hash"]])
            if key in out:raise ValueError("Duplicate matched manifest")
            out[key]=s
        return out
    if metric.startswith("test") or "final_test" in metric:raise ValueError("This report is development-only")
    a,b=load(a_paths),load(b_paths)
    if set(a)!=set(b):raise ValueError("Pairing requires identical seed/data/split/model manifests")
    keys=sorted(a)
    return {"metric":metric,**paired_difference([a[k] for k in keys],[b[k] for k in keys])}
