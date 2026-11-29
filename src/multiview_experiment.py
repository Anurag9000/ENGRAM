"""Offline aligned-vector multiview runner. True labels only score final partition."""
from pathlib import Path
import numpy as np
from sklearn import metrics
from .experiments import prepare,feature_fn
from .views import output_kind
from .multiview_controls import ALGORITHMS
from .utils import atomic_json,fingerprint,seed_all

def run_multiview(cfg,algorithm,params):
    if algorithm not in ALGORITHMS or not cfg.get("views"):raise ValueError("Unknown multiview control or missing views")
    if any(output_kind(v["expression"],cfg["model"]["id"])!="vector" for v in cfg["views"]):raise ValueError("Aligned vector views only")
    seed_all(cfg["seed"],cfg["model"]["id"]!="identity")
    from .omega_campaign import prepared
    cap=params.get("max_rows",512 if algorithm=="coregularized_spectral" else 2048)
    def extract():
        x,y,_,_,splits=prepare(cfg);ids=splits["stream"]
        if len(ids)>cap:raise ValueError("Configured offline sample cap")
        transform,identity=feature_fn(cfg);rows=[transform(x[i]) for i in ids]
        return y,ids,[np.stack(v) for v in zip(*rows)],identity
    y,ids,a,identity=prepared("offline-multiview",cfg,extract)
    if len(ids)>cap:raise ValueError("Configured offline sample cap")
    labels=ALGORITHMS[algorithm](a,**params)
    out={"task":"offline_multiview_transductive","algorithm":algorithm,"n":len(ids),"components":len(set(labels)),
         "ari":float(metrics.adjusted_rand_score(y[ids],labels)),"nmi":float(metrics.normalized_mutual_info_score(y[ids],labels)),
         "ami":float(metrics.adjusted_mutual_info_score(y[ids],labels)),"model_hash":identity,"official_test_evaluated":False,
         "prequential":False,"note":"Vector views, method-specific geometry, not the online configured distances"}
    root=Path(cfg.get("output","runs"))/"multiview_offline"/fingerprint([cfg,algorithm,params])[:16]
    if (root/"summary_multiview.json").exists():raise FileExistsError("Run exists")
    atomic_json(root/"config.json",{"base":cfg,"algorithm":algorithm,"params":params})
    np.save(root/"assignments.npy",labels,allow_pickle=False);atomic_json(root/"summary_multiview.json",out)
    return root,out
