"""Label-free model-selection diagnostics using a common, fixed prediction target.

The auxiliary target is raw input (image: fixed block-pooled RGB), not a
method-specific latent representation. Fit cluster-conditioned means on a
separate unlabeled calibration partition and score development examples.
This is a proxy objective, not a semantic accuracy claim.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

def target(x):
    x=np.asarray(x,float)
    if x.ndim==3 and x.shape==(32,32,3):
        return x.reshape(8,4,8,4,3).mean((1,3)).ravel()/255.
    if x.ndim==1:return x
    raise ValueError("Unsupported common target shape")

def reconstruction_score(model,cal_features,cal_raw,dev_features,dev_raw):
    c=np.stack([target(x) for x in cal_raw]);d=np.stack([target(x) for x in dev_raw])
    if len(c)!=len(cal_features) or len(d)!=len(dev_features):raise ValueError("Mismatched target rows")
    if c.shape[1]!=d.shape[1] or not len(c) or not len(d):raise ValueError("Invalid target data")
    mean=c.mean(0)
    sums={};counts=defaultdict(int)
    for z,x in zip(cal_features,c):
        k=model.predict(z,allow_new=False)["id"]
        if k is None:continue
        if k not in sums:sums[k]=np.zeros_like(mean)
        sums[k]+=x;counts[k]+=1
    sq=[];base=[];covered=0
    for z,x in zip(dev_features,d):
        k=model.predict(z,allow_new=False)["id"]
        supported=k in sums
        prediction=sums[k]/counts[k] if supported else mean
        covered+=supported
        sq.append(np.mean((prediction-x)**2));base.append(np.mean((mean-x)**2))
    mse=float(np.mean(sq));null=float(np.mean(base))
    return {"target":"raw_vector_or_fixed_8x8_rgb_block_mean_v1","mse":mse,"null_mse":null,
        "relative_mse":mse/null if null>0 else None,"coverage":covered/len(d),
        "calibration_samples":len(c),"development_samples":len(d)}

def nondominated(rows,keys):
    """Minimize all specified metrics; ties are both nondominated."""
    good=[r for r in rows if all(r.get(k) is not None and np.isfinite(r[k]) for k in keys)]
    result=[]
    for i,r in enumerate(good):
        a=np.array([r[k] for k in keys])
        dominated=False
        for j,q in enumerate(good):
            if i==j:continue
            b=np.array([q[k] for k in keys])
            if np.all(b<=a) and np.any(b<a):dominated=True;break
        if not dominated:result.append(r)
    return result

def rank_runs(root):
    """Compare only matching data/split/target manifests; never open test results."""
    groups=defaultdict(list)
    for path in sorted(Path(root).rglob("summary.json")):
        try:
            s=json.loads(path.read_text())
            m=json.loads((path.parent/"manifest.json").read_text())
            status=json.loads((path.parent/"status.json").read_text())
            if status["state"]!="completed" or "label_free_selection" not in s:continue
            r=s["label_free_selection"]
            # Identical stream ordering, development and calibration splits.
            key=json.dumps([m["data_hash"],m["split_hashes"],r["target"]],sort_keys=True)
            groups[key].append({"run":str(path.parent),"relative_mse":r["relative_mse"],
                "uncovered_fraction":1-r["coverage"],"state_bytes":s["state_bytes_estimate"],
                "stream_latency_s":s.get("stream_latency_s")})
        except (KeyError,ValueError,OSError):continue
    keys=["relative_mse","uncovered_fraction","state_bytes","stream_latency_s"]
    return [{"comparison_manifest":json.loads(k),"runs":len(v),"objectives":keys,
             "pareto_front":nondominated(v,keys)} for k,v in groups.items()]
