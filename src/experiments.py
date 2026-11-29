"""Causal run lifecycle and evaluator separation."""
import json,csv,time,inspect
from pathlib import Path
import numpy as np
from .data import synthetic,partition,load_images,apply_shift
from .streams import order_indices
from .core50 import load_core50,session_partition
from .engrams import Engram
from .indexed_engrams import IndexedEngram
from .view_engrams import ViewEngram
from .online_controls import OnlineControl
from .bayesian_full import FullDP
from .stream_density import DensityStream
from .stream_grid import GridStream
from .shared_density import SharedDensity
from .recency_mixture import RecencyMixture
from .robust_dp import RobustDP
from .coreset_stream import MergeReduce
from .adaptive_encoder import AdaptiveEncoder
from .streaming_pca_engram import StreamingPCAEngram
from .competitive import Competitive
from .competitive_maps import CompetitiveMap
from .online_spectral import OnlineSpectral
from .macro_stream import MacroStream
from .native_stream import NativeStream
from .deletion_dp import DeletionDP
from .adaptive_density import AdaptiveDensity
from .growing_som import GrowingSOM
from .d_stream import DStream
from .streamkmpp import StreamKMPlusPlus
from .online_hierarchy import OnlineHierarchy
from .evolving_graph import EvolvingGraph
from .stream_optics import StreamingOPTICS
from .clustree import ClusTree
from .variational import VariationalDP
from .streaming_vi import StreamingVI
from .temporal_bayes import FranchiseHMM
from .bayesian_views import BayesianViews
from .adaptive_view_selection import AdaptiveViewEngram
from .views import ViewExtractor,validate_views,output_kind
from .registry import resolve
from .utils import atomic_json,fingerprint,array_hash,seed_all,environment
from .calibration import fit_mapping,predict_labels
from .evaluation import clustering,semantic,probe_intrinsic,calibration_diagnostics
from .continual_metrics import CheckpointEvaluator
from .stream_evaluation import evaluate_stream
from .selection import reconstruction_score
from .resource_metrics import resource_snapshot
from .provenance import code_identity,capture_rng,restore_rng,check_identity
from .generative_models import MODES as GENERATIVE,architecture as generative_architecture
from .ssl_models import MODES as SSL,architecture as ssl_architecture
from .structured_models import MODES as STRUCTURED,architecture as structured_architecture

DEFAULT={"name":"smoke","seed":42,"device":"cpu",
    "data":{"dataset":"synthetic","n":600,"d":8,"classes":5,"partition_seed":11,
            "stream_n":400,"development_n":100,"calibration_n":100},
    "stream":{"kind":"emergence_overlap","checkpoint_every":100},
    "model":{"id":"identity"},
    "transforms":[{"id":"transform.identity","params":{}}],
    "cluster":{"mode":"dp_means","penalty":.4,"exemplars":0},
    "eval":{"soft":False},"output":"runs"}

def validate(cfg):
    required={"name","seed","data","stream","model","transforms","cluster"}
    allowed=required|{"device","eval","output","views","cache"}
    if required-set(cfg) or set(cfg)-allowed: raise ValueError("Missing or unknown top-level fields")
    if cfg["data"]["dataset"] not in ("synthetic","cifar10","cifar100","core50"): raise ValueError("Dataset")
    if cfg["stream"]["kind"] not in ("iid","class_blocks","recurrence","emergence_overlap","gradual","rare_bursts","session_order","prior_shift","support_disappearance","event_complete"): raise ValueError("Stream kind")
    if cfg["stream"]["kind"]=="event_complete" and (cfg["data"]["dataset"]!="synthetic" or cfg["data"]["classes"]!=3):raise ValueError("Event-complete needs synthetic data with three semantic classes")
    if cfg["stream"]["kind"]=="session_order" and cfg["data"]["dataset"]!="core50":raise ValueError("Session order requires native session metadata")
    if cfg["stream"]["checkpoint_every"]<1: raise ValueError("Checkpoint interval")
    if cfg.get("cache",{}).get("enabled",False) and cfg["model"]["id"]=="dinov2_vitb14_reg" and not cfg["model"].get("revision"):
        raise ValueError("Pinned model revision required for caching")
    if cfg["model"]["id"] not in ("identity","dinov2_vitb14_reg","resnet_ssl","vit_ssl")+GENERATIVE+SSL+STRUCTURED: raise ValueError("Model")
    if cfg["model"]["id"]=="dinov2_vitb14_reg":
        import re
        if re.fullmatch(r"[0-9a-fA-F]{40}",str(cfg["model"].get("revision",""))) is None:
            raise ValueError("Full immutable model revision required")
    if cfg.get("cache",{}).get("batch_size",1)<1:raise ValueError("Positive extraction batch size")
    if cfg.get("views") and cfg.get("cache",{}).get("batch_size",1)!=1:raise ValueError("Multi-view probes currently require batch_size=1")
    if cfg["model"]["id"] in ("resnet_ssl","vit_ssl")+GENERATIVE+SSL+STRUCTURED:
        import re
        m=cfg["model"]
        if not m.get("checkpoint") or not m.get("provenance") or re.fullmatch(r"[0-9a-f]{64}",str(m.get("sha256",""))) is None:
            raise ValueError("Local encoder needs checkpoint, SHA256 and provenance")
    if cfg["data"]["dataset"]!="synthetic" and cfg["model"]["id"]=="identity":
        raise ValueError("Images need a supported encoder")
    if cfg["model"]["id"] in GENERATIVE+SSL+STRUCTURED:
        _,d,_,_=(generative_architecture if cfg["model"]["id"] in GENERATIVE else ssl_architecture if cfg["model"]["id"] in SSL else structured_architecture)(cfg["model"])
        expected=cfg["data"]["d"] if cfg["data"]["dataset"]=="synthetic" else 3072
        if d!=expected:raise ValueError("Generative model input dimension mismatch")
    if cfg["data"]["dataset"]=="synthetic" and cfg["model"]["id"] not in ("identity",)+GENERATIVE+SSL+STRUCTURED: raise ValueError("Synthetic vectors need vector-compatible encoder")
    for step in cfg["transforms"]:
        m=resolve(step["id"],"transform")
        if m.inputs!=("vector",) or m.output!="vector": raise ValueError("Runner currently supports vector chains")
        inspect.signature(m.function).bind(np.ones(2),**step.get("params",{}))
    if cfg["cluster"]["mode"]=="bayesian_multiview_dp":
        if cfg["transforms"]:raise ValueError("Use view expressions")
        validate_views(cfg["views"],cfg["model"]["id"])
        if any(output_kind(v["expression"],cfg["model"]["id"])!="vector" for v in cfg["views"]):raise ValueError("Gaussian views require vectors")
        BayesianViews(cfg["views"],**cfg["cluster"])
    elif cfg["cluster"]["mode"]=="view_medoid":
        if cfg["transforms"]: raise ValueError("Use view expressions instead of vector transforms")
        validate_views(cfg["views"],cfg["model"]["id"])
        ViewEngram(cfg["views"],**cfg["cluster"])
    elif cfg["cluster"]["mode"]=="adaptive_view_selection":
        if cfg["transforms"] or cfg.get("cache",{}).get("enabled",False):raise ValueError("Adaptive acquisition requires uncached view expressions")
        validate_views(cfg["views"],cfg["model"]["id"])
        AdaptiveViewEngram(cfg["views"],**cfg["cluster"])
    else:
        if cfg.get("views"): raise ValueError("Views require view_medoid")
        if cfg["cluster"]["mode"] in OnlineControl.MODES: OnlineControl(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in FullDP.MODES: FullDP(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in DensityStream.MODES: DensityStream(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in Competitive.MODES: Competitive(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in VariationalDP.MODES: VariationalDP(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in StreamingVI.MODES: StreamingVI(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in FranchiseHMM.MODES: FranchiseHMM(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in GridStream.MODES: GridStream(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in RecencyMixture.MODES: RecencyMixture(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in SharedDensity.MODES: SharedDensity(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in IndexedEngram.MODES: IndexedEngram(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in RobustDP.MODES: RobustDP(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in MergeReduce.MODES: MergeReduce(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in AdaptiveEncoder.MODES: AdaptiveEncoder(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in StreamingPCAEngram.MODES: StreamingPCAEngram(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in CompetitiveMap.MODES: CompetitiveMap(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in OnlineSpectral.MODES: OnlineSpectral(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in MacroStream.MODES: MacroStream(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in NativeStream.MODES: NativeStream(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in DeletionDP.MODES: DeletionDP(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in AdaptiveDensity.MODES: AdaptiveDensity(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in GrowingSOM.MODES: GrowingSOM(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in DStream.MODES: DStream(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in StreamKMPlusPlus.MODES: StreamKMPlusPlus(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in OnlineHierarchy.MODES: OnlineHierarchy(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in EvolvingGraph.MODES: EvolvingGraph(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in StreamingOPTICS.MODES: StreamingOPTICS(**cfg["cluster"])
        elif cfg["cluster"]["mode"] in ClusTree.MODES: ClusTree(**cfg["cluster"])
        else: Engram(**cfg["cluster"])
    return cfg

def make_learner(cfg):
    if cfg["cluster"]["mode"]=="bayesian_multiview_dp":return BayesianViews(cfg["views"],**cfg["cluster"])
    if cfg["cluster"]["mode"] in FranchiseHMM.MODES:return FranchiseHMM(**cfg["cluster"])
    if cfg["cluster"]["mode"]=="view_medoid": return ViewEngram(cfg["views"],**cfg["cluster"])
    if cfg["cluster"]["mode"]=="adaptive_view_selection":return AdaptiveViewEngram(cfg["views"],**cfg["cluster"])
    if cfg["cluster"]["mode"] in OnlineControl.MODES: return OnlineControl(**cfg["cluster"])
    if cfg["cluster"]["mode"] in FullDP.MODES: return FullDP(**cfg["cluster"])
    if cfg["cluster"]["mode"] in DensityStream.MODES: return DensityStream(**cfg["cluster"])
    if cfg["cluster"]["mode"] in Competitive.MODES: return Competitive(**cfg["cluster"])
    if cfg["cluster"]["mode"] in VariationalDP.MODES:return VariationalDP(**cfg["cluster"])
    if cfg["cluster"]["mode"] in StreamingVI.MODES:return StreamingVI(**cfg["cluster"])
    if cfg["cluster"]["mode"] in GridStream.MODES:return GridStream(**cfg["cluster"])
    if cfg["cluster"]["mode"] in RecencyMixture.MODES:return RecencyMixture(**cfg["cluster"])
    if cfg["cluster"]["mode"] in SharedDensity.MODES:return SharedDensity(**cfg["cluster"])
    if cfg["cluster"]["mode"] in IndexedEngram.MODES:return IndexedEngram(**cfg["cluster"])
    if cfg["cluster"]["mode"] in RobustDP.MODES:return RobustDP(**cfg["cluster"])
    if cfg["cluster"]["mode"] in MergeReduce.MODES:return MergeReduce(**cfg["cluster"])
    if cfg["cluster"]["mode"] in AdaptiveEncoder.MODES:return AdaptiveEncoder(**cfg["cluster"])
    if cfg["cluster"]["mode"] in StreamingPCAEngram.MODES:return StreamingPCAEngram(**cfg["cluster"])
    if cfg["cluster"]["mode"] in CompetitiveMap.MODES:return CompetitiveMap(**cfg["cluster"])
    if cfg["cluster"]["mode"] in OnlineSpectral.MODES:return OnlineSpectral(**cfg["cluster"])
    if cfg["cluster"]["mode"] in MacroStream.MODES:return MacroStream(**cfg["cluster"])
    if cfg["cluster"]["mode"] in NativeStream.MODES:return NativeStream(**cfg["cluster"])
    if cfg["cluster"]["mode"] in DeletionDP.MODES:return DeletionDP(**cfg["cluster"])
    if cfg["cluster"]["mode"] in AdaptiveDensity.MODES:return AdaptiveDensity(**cfg["cluster"])
    if cfg["cluster"]["mode"] in GrowingSOM.MODES:return GrowingSOM(**cfg["cluster"])
    if cfg["cluster"]["mode"] in DStream.MODES:return DStream(**cfg["cluster"])
    if cfg["cluster"]["mode"] in StreamKMPlusPlus.MODES:return StreamKMPlusPlus(**cfg["cluster"])
    if cfg["cluster"]["mode"] in OnlineHierarchy.MODES:return OnlineHierarchy(**cfg["cluster"])
    if cfg["cluster"]["mode"] in EvolvingGraph.MODES:return EvolvingGraph(**cfg["cluster"])
    if cfg["cluster"]["mode"] in StreamingOPTICS.MODES:return StreamingOPTICS(**cfg["cluster"])
    if cfg["cluster"]["mode"] in ClusTree.MODES:return ClusTree(**cfg["cluster"])
    return Engram(**cfg["cluster"])

def restore_learner(state):
    mode=state["params"]["mode"]
    if mode=="bayesian_multiview_dp":return BayesianViews.restore(state)
    if mode in FranchiseHMM.MODES:return FranchiseHMM.restore(state)
    if mode=="view_medoid": return ViewEngram.restore(state)
    if mode=="adaptive_view_selection":return AdaptiveViewEngram.restore(state)
    if mode in OnlineControl.MODES: return OnlineControl.restore(state)
    if mode in FullDP.MODES: return FullDP.restore(state)
    if mode in DensityStream.MODES: return DensityStream.restore(state)
    if mode in Competitive.MODES:return Competitive.restore(state)
    if mode in VariationalDP.MODES:return VariationalDP.restore(state)
    if mode in StreamingVI.MODES:return StreamingVI.restore(state)
    if mode in GridStream.MODES:return GridStream.restore(state)
    if mode in RecencyMixture.MODES:return RecencyMixture.restore(state)
    if mode in SharedDensity.MODES:return SharedDensity.restore(state)
    if mode in IndexedEngram.MODES:return IndexedEngram.restore(state)
    if mode in RobustDP.MODES:return RobustDP.restore(state)
    if mode in MergeReduce.MODES:return MergeReduce.restore(state)
    if mode in AdaptiveEncoder.MODES:return AdaptiveEncoder.restore(state)
    if mode in StreamingPCAEngram.MODES:return StreamingPCAEngram.restore(state)
    if mode in CompetitiveMap.MODES:return CompetitiveMap.restore(state)
    if mode in OnlineSpectral.MODES:return OnlineSpectral.restore(state)
    if mode in MacroStream.MODES:return MacroStream.restore(state)
    if mode in NativeStream.MODES:return NativeStream.restore(state)
    if mode in DeletionDP.MODES:return DeletionDP.restore(state)
    if mode in AdaptiveDensity.MODES:return AdaptiveDensity.restore(state)
    if mode in GrowingSOM.MODES:return GrowingSOM.restore(state)
    if mode in DStream.MODES:return DStream.restore(state)
    if mode in StreamKMPlusPlus.MODES:return StreamKMPlusPlus.restore(state)
    if mode in OnlineHierarchy.MODES:return OnlineHierarchy.restore(state)
    if mode in EvolvingGraph.MODES:return EvolvingGraph.restore(state)
    if mode in StreamingOPTICS.MODES:return StreamingOPTICS.restore(state)
    if mode in ClusTree.MODES:return ClusTree.restore(state)
    return Engram.restore(state)

def prepare(cfg):
    validate(cfg); p=cfg["data"]; name=p["dataset"]
    if cfg["stream"]["kind"]=="event_complete":
        from .event_complete import generate
        x,y,splits,_=generate(cfg["seed"],p["n"],p["d"],p["stream_n"],p["development_n"],p["calibration_n"])
        return x,y,None,None,splits
    if name=="synthetic":
        x,y=synthetic(cfg["seed"],p["n"],p["d"],p["classes"])
        tx,ty=None,None
    elif name=="core50":
        x,y,sessions=load_core50(p["root"],stride=p.get("stride",5),label_level=p.get("label_level","object"));tx=ty=None
    else:
        x,y,tx,ty=load_images(name,p.get("root","data"),p.get("download",False))
    if name=="core50":
        splits=session_partition(sessions,p["stream_n"],p["development_n"],p["calibration_n"],p["partition_seed"],p.get("development_session",9),p.get("calibration_session",11))
    else:splits=partition(len(x),p["stream_n"],p["development_n"],p["calibration_n"],p["partition_seed"])
    if cfg["stream"]["kind"]!="session_order":splits["stream"]=order_indices(splits["stream"],y,cfg["stream"]["kind"],cfg["seed"])
    shift=cfg["stream"].get("shift",{})
    x=apply_shift(x,splits["stream"],shift.get("kind","none"),cfg["seed"],shift.get("strength",.5))
    return x,y,tx,ty,splits

def feature_fn(cfg):
    if cfg["model"]["id"]=="identity":
        def extract(x): return np.asarray(x,float)
        identity="identity"
        encoder=None
    else:
        from .models import DINO
        m=cfg["model"]
        if m["id"]=="dinov2_vitb14_reg":
            encoder=DINO(m.get("repo","facebookresearch/dinov2"),m["revision"],cfg.get("device","cpu"),m.get("allow_download",False))
        elif m["id"] in STRUCTURED:
            from .structured_models import StructuredEncoder
            encoder=StructuredEncoder(m,cfg.get("device","cpu"))
        elif m["id"] in SSL:
            from .ssl_models import SSLEncoder
            encoder=SSLEncoder(m,cfg.get("device","cpu"))
        elif m["id"] in GENERATIVE:
            from .generative_models import GenerativeEncoder
            encoder=GenerativeEncoder(m,cfg.get("device","cpu"))
        else:
            from .encoder_adapters import LocalEncoder
            encoder=LocalEncoder(m,cfg.get("device","cpu"))
        def extract(x): return encoder.extract(np.asarray(x)[None])[0]
        identity=encoder.weight_hash
    bank=None
    if encoder is not None and cfg.get("cache",{}).get("source_bank",False) and cfg["cluster"]["mode"]!="adaptive_view_selection":
        from .observation_bank import ObservationBank
        bank=ObservationBank(cfg["cache"].get("source_bank_root","cache/observation_bank"),cfg["model"],identity,cfg.get("device","cpu"))
        if cfg["model"]["id"]=="dinov2_vitb14_reg":encoder.observation_bank=bank
    if cfg.get("views"):
        extractor=ViewExtractor(encoder,cfg["views"],model_kind=cfg["model"]["id"],source_bank=bank)
        if cfg["cluster"]["mode"]=="adaptive_view_selection":
            def fn(x):return extractor.extract(x)
            fn.subset=extractor.extract_subset
            fn.observations=extractor.extract_observations
            return fn,identity
        fn=cached_feature_fn(cfg,extractor.extract,identity,True)
        if bank is not None or not cfg.get("cache",{}).get("enabled",False):
            # Bound methods cannot receive attributes; wrap the uncached callable.
            def fn(x):return extractor.extract(x)
            fn.observations=extractor.extract_observations
        if bank is not None:fn.observation_bank=bank
        return fn,identity
    def apply(z):
        for step in cfg["transforms"]:
            z=resolve(step["id"],"transform").function(z,**step.get("params",{}))
        return np.asarray(z,dtype=float)
    def transform(x):return apply(bank.probe(encoder,x,{"source":"embedding"})[0] if bank is not None else extract(x))
    if bank is not None:
        transform.observation_bank=bank
        return transform,identity
    def batch_transform(xs):
        raw=encoder.extract(np.asarray(xs)) if encoder is not None else xs
        return [apply(z) for z in raw]
    return cached_feature_fn(cfg,transform,identity,False,batch_transform),identity

def cached_feature_fn(cfg,fn,identity,multi,batch_fn=None):
    if not cfg.get("cache",{}).get("enabled",False): return fn
    import hashlib,os
    code_root=Path(__file__).parent
    h=hashlib.sha256()
    for p in sorted(code_root.glob("*.py")):
        h.update(p.name.encode());h.update(p.read_bytes())
    batch_size=int(cfg["cache"].get("batch_size",1))
    if batch_size<1 or (batch_size>1 and batch_fn is None):raise ValueError("Unsupported cache batch size")
    env=environment()
    model_config={k:v for k,v in cfg["model"].items() if k!="allow_download"}
    key=fingerprint({"model":model_config,"weights":identity,"transforms":cfg["transforms"],
                     "views":cfg.get("views"),"code":h.hexdigest(),"batch_size":batch_size,
                     "device":cfg.get("device","cpu"),"packages":env["packages"]})
    root=Path(cfg["cache"].get("root","cache"))/key
    root.mkdir(parents=True,exist_ok=True)
    def path_for(x):return root/(array_hash(x)+".npz")
    def load(path):
        with np.load(path,allow_pickle=False) as f:
            parts=tuple(f[k] for k in sorted(f.files,key=lambda k:int(k[4:])))
        return parts if multi else parts[0]
    def save(path,value):
        parts=value if multi else (value,)
        if not all(np.isfinite(p).all() for p in parts):raise ValueError("Nonfinite cached feature")
        tmp=path.with_name(path.name+".%d.tmp"%os.getpid())
        with tmp.open("wb") as stream:np.savez(stream,*parts)
        os.replace(tmp,path)
    def compute(xs):
        if batch_size==1:return [fn(x) for x in xs]
        # Same configured forward batch shape for every cache fill. Independent
        # frozen samples only; padding repeats the final element, not new data.
        padded=list(xs)+[xs[-1]]*(batch_size-len(xs))
        return batch_fn(padded)[:len(xs)]
    def get(x):
        path=path_for(x)
        if path.exists():return load(path)
        value=compute([x])[0]
        save(path,value);return value
    def warm(xs):
        pending=[];paths=[];seen=set();count=0
        def flush():
            if not pending:return
            for path,value in zip(paths,compute(pending)):save(path,value)
            pending.clear();paths.clear();seen.clear()
        for x in xs:
            path=path_for(x)
            if path.exists() or path in seen:continue
            pending.append(x);paths.append(path);seen.add(path);count+=1
            if len(pending)>=batch_size:flush()
        flush()
        return count
    get.warm=warm;get.cache_dir=root
    return get

def manifest(cfg,x,splits,model_hash):
    return {"config_hash":fingerprint(cfg),"data_hash":array_hash(x),
            "split_hashes":{k:array_hash(v) for k,v in splits.items()},
            "model_hash":model_hash,"environment":environment(),"code_hash":code_identity(),
            "device":cfg.get("device","cpu"),"schema_version":2,
            "protocol":"label-blind sample-level predict-before-update"}

def run(cfg,resume=None,stop_after=None):
    validate(cfg)
    seed_all(cfg["seed"],cfg["model"]["id"]!="identity")
    x,y,_,_,splits=prepare(cfg)
    transform,model_hash=feature_fn(cfg)
    mf=manifest(cfg,x,splits,model_hash)
    total=len(splits["stream"])
    end=total if stop_after is None else stop_after
    if not isinstance(end,int) or not 1<=end<=total:raise ValueError("stop_after must be an integer prefix length")
    root=Path(resume) if resume else Path(cfg.get("output","runs"))/cfg["name"]/fingerprint(cfg)[:16]
    root.mkdir(parents=True,exist_ok=True)
    if resume:
        if (root/"final_lock.json").exists(): raise ValueError("Locked final run cannot resume")
        old=json.loads((root/"manifest.json").read_text())
        check_identity(old,mf)
        ck=json.loads((root/"checkpoint.json").read_text())
        learner=restore_learner(ck["learner"])
        start=ck["cursor"]
        if learner.time!=start: raise ValueError("Cursor mismatch")
        events=ck["events"]
        if start>end or len(events)!=start:raise ValueError("Invalid resume prefix or event cursor")
    else:
        if (root/"status.json").exists(): raise FileExistsError("Run exists; resume or change name")
        learner=make_learner(cfg); start=0; events=[]
        atomic_json(root/"config.json",cfg); atomic_json(root/"manifest.json",mf)
    probes=None
    if cfg.get("eval",{}).get("checkpoint_probes",False):
        ci,di=splits["calibration"],splits["development"]
        probes=CheckpointEvaluator([transform(x[i]) for i in ci],y[ci],
                                   [transform(x[i]) for i in di],y[di],cfg["eval"].get("soft",False))
        if resume and ck.get("probe_state"): probes.restore(ck["probe_state"])
    seen=set(map(int,y[splits["stream"][:start]])) if probes is not None else set()
    if resume:restore_rng(ck["rng"],cfg["model"]["id"]!="identity")
    atomic_json(root/"status.json",{"state":"running"})
    began=time.perf_counter()
    before_resources=resource_snapshot(cfg.get("device","cpu"),reset_gpu=True)
    def checkpoint(cursor):
        atomic_json(root/"checkpoint.json",{"cursor":cursor,"learner":learner.snapshot(),"events":events,
            "probe_state":probes.snapshot() if probes is not None else None,
            "rng":capture_rng(cfg["model"]["id"]!="identity")})
    try:
        for t,idx in enumerate(splits["stream"][start:end],start):
            ts=time.perf_counter()
            typed=None
            if hasattr(transform,"observations"):
                ids=learner.selected_indices() if isinstance(learner,AdaptiveViewEngram) else None
                typed=transform.observations(x[idx],ids,(int(idx),),(t,t))
                z=tuple(o.value if o is not None else None for o in typed)
            else:z=transform(x[idx])
            learner_start=time.perf_counter()
            prediction=learner.predict(z)
            event=learner.observe(z,prediction)
            learner_elapsed=time.perf_counter()-learner_start
            events.append({"t":t,"sample_id":int(idx),"prediction":prediction["id"],"new":prediction["new"],
                "score":prediction["score"],"event":event["kind"],"assigned":event["id"],
                "components":len(learner.components),"state_bytes_estimate":learner.nbytes(),
                "structural_detail":json.dumps({k:v for k,v in event.items() if k not in ("kind","id")},allow_nan=False),
                "latency_s":time.perf_counter()-ts,"learner_latency_s":learner_elapsed,"extraction_latency_s":learner_start-ts})
            if cfg.get("eval",{}).get("view_provenance",False):
                events[-1]["view_provenance"]=json.dumps([o.provenance() if o is not None else None for o in typed],allow_nan=False) if typed is not None else None
            if probes is not None: seen.add(int(y[idx]))
            if (t+1)%cfg["stream"]["checkpoint_every"]==0 or t+1==len(splits["stream"]):
                if probes is not None:
                    state_hash=fingerprint(learner.snapshot())
                    probes.evaluate(learner,seen,t+1)
                    assert state_hash==fingerprint(learner.snapshot())
                checkpoint(t+1)
        checkpoint(end)
        if probes is not None: atomic_json(root/"checkpoint_metrics.json",probes.history)
        with (root/"events.jsonl").open("w") as f:
            for event in events: f.write(json.dumps(event,allow_nan=False)+"\n")
        with (root/"prequential.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(events[0])); writer.writeheader(); writer.writerows(events)
        with (root/"resources.csv").open("w",newline="") as f:
            keys=["t","components","state_bytes_estimate","latency_s","learner_latency_s","extraction_latency_s"]
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
            writer.writerows({k:e[k] for k in keys} for e in events)
        if end<total:
            # Intermediate rungs never expose semantic evaluation or create a
            # final calibration mapping. Only the unlabeled common target.
            cal=splits["calibration"];dev=splits["development"]
            cx=[transform(x[i]) for i in cal];dx=[transform(x[i]) for i in dev]
            before=fingerprint(learner.snapshot())
            summary={"mode":learner.params["mode"],"cursor":end,"stream_total":total,
                     "components":len(learner.components),"state_bytes_estimate":learner.nbytes(),
                     "stream_latency_s":float(sum(event["latency_s"] for event in events)),
                     "official_test_evaluated":False,
                     "label_free_selection":reconstruction_score(learner,cx,x[cal],dx,x[dev])}
            assert before==fingerprint(learner.snapshot())
            atomic_json(root/"prefix_summary.json",summary)
            atomic_json(root/"status.json",{"state":"paused","cursor":end})
            return root,summary
        # Evaluator only. Calibration does not mutate learner.
        cal=splits["calibration"]; dev=splits["development"]
        cx=[transform(x[i]) for i in cal]; dx=[transform(x[i]) for i in dev]
        before=fingerprint(learner.snapshot())
        readout=fit_mapping(learner,cx,y[cal],soft=cfg.get("eval",{}).get("soft",False))
        pred=predict_labels(learner,dx,readout,cfg.get("eval",{}).get("soft",False))
        summary={"mode":learner.params["mode"],"components":len(learner.components),
            "state_bytes_estimate":learner.nbytes(),"rejected":learner.rejected,
            "development":{"semantic":semantic(y[dev],pred),"clustering":clustering(learner,dx,y[dev])},
            "stream_latency_s":float(sum(event["latency_s"] for event in events)),
            "learner_latency_s":float(sum(event["learner_latency_s"] for event in events)),
            "extraction_latency_s":float(sum(event["extraction_latency_s"] for event in events)),
            "runtime_this_invocation_s":time.perf_counter()-began,
            "official_test_evaluated":False,
            "process_resources_before":before_resources,"process_resources_after":resource_snapshot(cfg.get("device","cpu"))}
        if hasattr(transform,"observation_bank"):
            summary["observation_bank"]=transform.observation_bank.metrics()
        if probes is not None and probes.history:
            summary["retention_evaluator_only"]={k:probes.history[-1].get(k) for k in ("refit_forgetting","refit_bwt","fixed_initial_readout")}
        if cfg["stream"]["kind"]=="event_complete":
            from .event_complete import generate,evaluate
            p=cfg["data"];_,_,_,truth=generate(cfg["seed"],p["n"],p["d"],p["stream_n"],p["development_n"],p["calibration_n"])
            summary["event_complete_evaluator_only"]=evaluate(events,truth)
            atomic_json(root/"event_truth_evaluator_only.json",truth)
        if cfg.get("eval",{}).get("stream_discovery",False):
            final_ids=[getattr(c,"id",c) for c in learner.components]
            summary["stream_discovery_evaluator_only"]=evaluate_stream(events,y,final_ids,cfg["eval"].get("recurrence_gap",50))
        if cfg.get("eval",{}).get("extended_metrics",False):
            summary["development"]["intrinsic"]=probe_intrinsic(learner,dx,seed=cfg["seed"])
            summary["development"]["calibration_diagnostics"]=calibration_diagnostics(learner,dx,y[dev],readout,cfg["eval"].get("soft",False))
        if isinstance(learner,AdaptiveViewEngram):
            summary["acquisition"]={"view_ids":[v["id"] for v in learner.params["views"]],
                "stream_counts":learner.acquired.tolist(),"quality":learner.quality.tolist(),
                "declared_total_cost":float(learner.acquired@learner.costs),
                "note":"Training acquisitions only; evaluator extracts all views independently."}
        if isinstance(learner,IndexedEngram):
            details=[json.loads(event["structural_detail"]) for event in events]
            queried=[v for v in details if "retrieved" in v];audits=[v["audit_match"] for v in details if "audit_match" in v]
            summary["index_diagnostics"]={"queries":len(queried),"mean_retrieved":float(np.mean([v["retrieved"] for v in queried])) if queried else None,
                "fallback_fraction":float(np.mean([v["fallback"] for v in queried])) if queried else None,
                "audits":len(audits),"audit_assignment_agreement":float(np.mean(audits)) if audits else None}
        if cfg.get("eval",{}).get("label_free_selection",False):
            summary["label_free_selection"]=reconstruction_score(learner,cx,x[cal],dx,x[dev])
        assert before==fingerprint(learner.snapshot())
        atomic_json(root/"calibration"/"mapping.json",readout)
        atomic_json(root/"calibration"/"manifest.json",{"checkpoint_hash":fingerprint(learner.snapshot()),"calibration_hash":array_hash(cal),"beta":0.})
        atomic_json(root/"summary.json",summary)
        atomic_json(root/"status.json",{"state":"completed"})
        return root,summary
    except Exception as error:
        atomic_json(root/"status.json",{"state":"failed","error":repr(error)})
        raise
