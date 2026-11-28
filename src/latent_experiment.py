"""Separate overlapping-feature evaluation, without exclusive-partition metrics."""
from pathlib import Path
import numpy as np
from .experiments import prepare,feature_fn
from .latent_features import indian_buffet
from .utils import fingerprint,atomic_json
def run_latent(cfg,params):
    if cfg.get("views"):raise ValueError("Latent-feature control needs vector pipeline")
    x,_,_,_,splits=prepare(cfg);transform,model_hash=feature_fn(cfg)
    ids=splits["stream"];cap=params.get("max_samples",256)
    if len(ids)>cap:raise ValueError("Configure a bounded offline stream split")
    features=np.stack([transform(x[i]) for i in ids])
    r=indian_buffet(features,**params);z=r.pop("features");w=r.pop("weights")
    out={**r,"task":"offline_overlapping_latent_features","n":len(z),"occupied_features":z.shape[1],
         "mean_features_per_observation":float(z.sum(1).mean()),"uncovered_fraction":float(np.mean(z.sum(1)==0)),
         "model_hash":model_hash,"official_test_evaluated":False,"semantic_partition":False}
    root=Path(cfg.get("output","runs"))/"latent_features"/fingerprint([cfg,params])[:16]
    if (root/"summary_latent.json").exists():raise FileExistsError("Run exists")
    root.mkdir(parents=True,exist_ok=True)
    np.save(root/"features.npy",z,allow_pickle=False);np.save(root/"weights.npy",w,allow_pickle=False)
    atomic_json(root/"config.json",{"base":cfg,"params":params})
    atomic_json(root/"summary_latent.json",out);return root,out
