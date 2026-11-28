"""Offline overlapping subspace catalog evaluation without semantic labels."""
from pathlib import Path
import numpy as np
from .experiments import prepare,feature_fn
from .manifold_controls import subclu
from .grid_subspace import clique
from .utils import atomic_json,fingerprint

def run_subspace(cfg,params,algorithm="subclu"):
    if algorithm not in ("subclu","clique"):raise ValueError("Unknown subspace catalog method")
    if cfg.get("views"):raise ValueError("Vector subspace control required")
    x,_,_,_,splits=prepare(cfg);transform,model_hash=feature_fn(cfg)
    ids=splits["stream"]
    if len(ids)>params.get("max_rows",2000):raise ValueError("Subspace stream exceeds cap")
    z=np.stack([transform(x[i]) for i in ids]);catalog=(subclu if algorithm=="subclu" else clique)(z,**params)
    coverage=np.zeros(len(z),int)
    for entry in catalog:
        for cluster in entry["clusters"]:coverage[cluster]+=1
    out={"task":"offline_overlapping_subspace_catalog","algorithm":algorithm,"n":len(z),"subspaces":len(catalog),
         "clusters":sum(len(v["clusters"]) for v in catalog),"covered_fraction":float(np.mean(coverage>0)),
         "mean_memberships":float(coverage.mean()),"official_test_evaluated":False,
         "semantic_partition":False,"model_hash":model_hash}
    root=Path(cfg.get("output","runs"))/"subspace_catalog"/fingerprint([cfg,params,algorithm])[:16]
    if (root/"summary_subspace.json").exists():raise FileExistsError("Run exists")
    atomic_json(root/"config.json",{"base":cfg,"params":params,"algorithm":algorithm})
    atomic_json(root/"catalog.json",catalog);atomic_json(root/"summary_subspace.json",out)
    return root,out
