"""Offline comparator runner. No misleading prequential or held-out prediction claims."""
import numpy as np
from pathlib import Path
from sklearn import metrics
from .experiments import prepare,feature_fn
from .clustering import offline
from .utils import fingerprint,atomic_json,seed_all

def run_offline(cfg,algorithm,params):
    seed_all(cfg["seed"],cfg["model"]["id"]!="identity")
    from .omega_campaign import prepared
    def extract():
        x,y,_,_,splits=prepare(cfg); transform,model_hash=feature_fn(cfg)
        if cfg.get("views"):raise ValueError("Offline vector comparator requires vector pipeline")
        ids=splits["stream"]
        return y,ids,np.stack([transform(x[i]) for i in ids]),model_hash
    y,ids,z,model_hash=prepared("offline-vector",cfg,extract)
    labels=np.asarray(offline(algorithm,z,**params))
    valid=labels>=0; yy=y[ids][valid]; pp=labels[valid]
    out={"task":"offline_transductive_clustering","algorithm":algorithm,"parameters":params,
         "n":len(ids),"coverage":float(valid.mean()),"components":len(set(pp.tolist())),
         "official_test_evaluated":False,"prequential":False,"heldout_classification":False}
    if valid.any():
        out.update(ari=float(metrics.adjusted_rand_score(yy,pp)),nmi=float(metrics.normalized_mutual_info_score(yy,pp)),
                   ami=float(metrics.adjusted_mutual_info_score(yy,pp)),
                   purity=float(metrics.cluster.contingency_matrix(yy,pp).max(0).sum()/len(yy)))
    root=Path(cfg.get("output","runs"))/"offline"/fingerprint([cfg,algorithm,params])[:16]
    if (root/"summary_offline.json").exists():raise FileExistsError("Run exists")
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/"config.json",{"base":cfg,"algorithm":algorithm,"params":params,"model_hash":model_hash})
    atomic_json(root/"summary_offline.json",out)
    np.save(root/"assignments.npy",labels,allow_pickle=False)
    return root,out
