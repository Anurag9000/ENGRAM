"""Reconstructed fixed-K historical comparator, not exact recovery of deleted code."""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics.cluster import contingency_matrix
from .data import synthetic,load_images
from .experiments import feature_fn
from .utils import atomic_json,fingerprint,array_hash,environment
from .evaluation import semantic
from .memory import retain

class FixedEngram:
    def __init__(self,k=10,n_init=20,max_iter=300,seed=42,weight=.15,radius=.80,
                 rate=1e-6,exemplars=5,boundary_tolerance=.20):
        if k<1 or exemplars<1 or not 0<=weight<=1 or not 0<=rate<=1 or radius<=0:
            raise ValueError("Invalid fixed-K parameters")
        self.k=k;self.n_init=n_init;self.max_iter=max_iter;self.seed=seed
        self.weight=weight;self.radius=radius;self.rate=rate;self.exemplars=exemplars
        self.boundary_tolerance=boundary_tolerance
        self.centers=None;self.banks=[];self.counts=None

    def initialize(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or len(x)<self.k: raise ValueError("Insufficient warm-start observations")
        km=KMeans(n_clusters=self.k,n_init=self.n_init,max_iter=self.max_iter,
                  algorithm="lloyd",random_state=self.seed).fit(x)
        self.centers=km.cluster_centers_.copy();self.counts=np.bincount(km.labels_,minlength=self.k)
        self.initial=self.centers.copy(); self.banks=[]
        for i in range(self.k):
            local=x[km.labels_==i]; c=self.centers[i]
            if not len(local): raise ValueError("Empty initialization component")
            anchor=local[np.argmin(np.sum((local-c)**2,axis=1))]
            bank=[anchor.copy()]
            n=min(self.exemplars-1,len(local))
            if n:
                sub=KMeans(n_clusters=n,n_init=10,random_state=self.seed+i).fit(local)
                for j,center in enumerate(sub.cluster_centers_):
                    group=local[sub.labels_==j]
                    if not len(group): continue
                    e=group[np.argmin(np.sum((group-center)**2,axis=1))]
                    if not any(np.array_equal(e,v) for v in bank): bank.append(e.copy())
            self.banks.append(bank[:self.exemplars])

    def score(self,x):
        d=np.sum((self.centers-x)**2,axis=1)
        nearest=np.array([min(np.sum((e-x)**2) for e in bank) for bank in self.banks])
        return (1-self.weight)*d+self.weight*nearest

    def predict(self,x):
        d=self.score(x);i=int(np.argmin(d))
        return i,float(np.sqrt(d[i]))

    def observe(self,x):
        i,r=self.predict(x)
        if r<=self.radius:
            self.centers[i]+=self.rate*(x-self.centers[i])
            self.counts[i]+=1
            # Explicit reconstruction choice: central/farthest coverage.
            if self.rate>0: self.banks[i]=retain(self.banks[i],x,self.centers[i],self.exemplars)
            return "reinforce"
        return "boundary" if r<=self.radius*(1+self.boundary_tolerance) else "novel"

def run_reproduction(spec):
    cfg=spec["features"];data=cfg["data"]; seed=spec.get("partition_seed",42)
    if data["dataset"]=="synthetic": x,y=synthetic(seed,data["n"],data["d"],data["classes"])
    else: x,y,_,_=load_images(data["dataset"],data.get("root","data"),data.get("download",False))
    order=np.random.default_rng(seed).permutation(len(x))
    n=spec["stream_n"]; warm=spec["warmup_n"];cal_n=spec["calibration_n"]
    if not 0<warm<n or n+cal_n>len(x) or cal_n<1: raise ValueError("Invalid historical split")
    stream,cal=order[:n],order[n:n+cal_n]
    transform,model_hash=feature_fn(cfg)
    root=Path(cfg.get("output","runs"))/"reproduction"/fingerprint(spec)[:16]
    if (root/"status.json").exists(): raise FileExistsError("Existing reproduction")
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/"config.json",spec);atomic_json(root/"status.json",{"state":"running"})
    start=time.perf_counter()
    try:
        model=FixedEngram(**spec["fixed"])
        model.initialize(np.stack([transform(x[i]) for i in stream[:warm]]))
        events={"reinforce":0,"boundary":0,"novel":0}
        for idx in stream[warm:]:
            events[model.observe(transform(x[idx]))]+=1
        # Historical evaluator uses stream labels after freezing to align clusters.
        assignments=np.array([model.predict(transform(x[i]))[0] for i in stream])
        classes=np.unique(y[stream]); ids=np.unique(assignments)
        table=contingency_matrix(y[stream],assignments)
        r,c=linear_sum_assignment(-table)
        mapping={int(ids[j]):int(classes[i]) for i,j in zip(r,c)}
        pred=np.array([mapping.get(model.predict(transform(x[i]))[0],-1) for i in cal])
        out={"task":"historical_fixed_k_reconstruction","calibration":semantic(y[cal],pred),
             "official_test_evaluated":False,"components":model.k,"warmup_n":warm,
             "events":events,"max_prototype_displacement":float(np.linalg.norm(model.centers-model.initial,axis=1).max()),
             "runtime_s":time.perf_counter()-start,
             "deviations":["Original checkout unavailable; exact split implementation and exemplar replacement not verified.",
               "Boundary/novel samples counted but no historical deferred buffer or structural-proposal emulation.",
               "Reconstructed fixed-radius comparison; no claim of exact historical replication."]}
        atomic_json(root/"manifest.json",{"data_hash":array_hash(x),"stream_hash":array_hash(stream),
           "calibration_hash":array_hash(cal),"model_hash":model_hash,"environment":environment()})
        atomic_json(root/"summary_reproduction.json",out)
        atomic_json(root/"status.json",{"state":"completed"})
        return root,out
    except Exception as e:
        atomic_json(root/"status.json",{"state":"failed","error":repr(e)});raise
