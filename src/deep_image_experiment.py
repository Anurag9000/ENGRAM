"""Central image-domain transductive comparator runner."""
from pathlib import Path
import numpy as np
from sklearn import metrics
from .deep_image import train_images,METHODS
from .data import load_images
from .utils import array_hash,atomic_json,fingerprint,environment

def synthetic_images(n=24,size=8,seed=42):
    if n<4 or size<4:raise ValueError("Invalid synthetic image data")
    rng=np.random.default_rng(seed);y=np.arange(n)%2
    x=rng.uniform(0,.12,size=(n,size,size,3)).astype(np.float32)
    x[y==0,:,size//3:2*size//3,0]+=.75
    x[y==1,size//3:2*size//3,:,1]+=.75
    return x.clip(0,1),y

def run_deep_image(spec,method,allow_download=False):
    import torch
    if method not in METHODS:raise ValueError("Unknown image method")
    p=spec["data"];seed=spec.get("seed",42)
    if p["dataset"]=="synthetic_images":x,y=synthetic_images(p.get("n",24),p.get("size",8),seed)
    elif p["dataset"] in ("cifar10","cifar100"):
        x,y,_,_=load_images(p["dataset"],p.get("root","data"),allow_download)
    else:raise ValueError("Unsupported image dataset")
    n=p["stream_n"]
    if not 1<=n<=len(x):raise ValueError("Invalid image stream size")
    ids=np.random.default_rng(p.get("partition_seed",seed)).permutation(len(x))[:n]
    params=dict(spec["params"]);params.setdefault("seed",seed);params.setdefault("device",spec.get("device","cpu"))
    root=Path(spec.get("output","runs"))/"deep_image"/fingerprint([spec,method])[:16]
    if (root/"status.json").exists():raise FileExistsError("Run exists")
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/"config.json",{"spec":spec,"method":method,"resolved_params":params})
    atomic_json(root/"manifest.json",{"image_hash":array_hash(x[ids]),"split_hash":array_hash(ids),
                "environment":environment(),"transductive":True})
    atomic_json(root/"status.json",{"state":"running"})
    try:
        result=train_images(x[ids],method,**params);labels=result["assignments"]
        # Labels are read only after model training and assignments are final.
        truth=y[ids];counts=metrics.cluster.contingency_matrix(truth,labels)
        out={"task":"offline_image_transductive_clustering","algorithm":method,"n":int(n),
             "components":int(len(np.unique(labels))),"ari":float(metrics.adjusted_rand_score(truth,labels)),
             "nmi":float(metrics.normalized_mutual_info_score(truth,labels)),
             "ami":float(metrics.adjusted_mutual_info_score(truth,labels)),
             "purity":float(counts.max(0).sum()/len(truth)),"coverage":1.,
             "prequential":False,"heldout_classification":False,"official_test_evaluated":False,
             "optimization_steps":len(result["losses"])}
        np.save(root/"assignments.npy",labels,allow_pickle=False)
        np.save(root/"sample_ids.npy",ids,allow_pickle=False)
        atomic_json(root/"losses.json",result["losses"])
        torch.save(result["state"],root/"model.pt")
        atomic_json(root/"summary_offline.json",out);atomic_json(root/"status.json",{"state":"completed"})
        return root,out
    except Exception as e:
        atomic_json(root/"status.json",{"state":"failed","error":repr(e)})
        raise
