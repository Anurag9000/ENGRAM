"""Typed per-sample statistical view definitions and causal extraction.

The sample dimension is never treated as a token dimension. DINO extraction
handles one image at a time for state-dependent or gradient-based views.
"""
from dataclasses import dataclass
import inspect
import numpy as np
from .registry import resolve
from .utils import vector,unit
from .representations import histogram,shrink_covariance
from .statistics import covariance,gram
from .extended_statistics import describe
from .interactions import cross_covariance

@dataclass(frozen=True)
class Observation:
    value: np.ndarray
    kind: str
    axes: tuple
    alignment: str = ""

def finite(value):
    a=np.asarray(value,dtype=np.float64)
    if not a.size or not np.isfinite(a).all(): raise ValueError("Empty/nonfinite view")
    return a

def compatible(actual,required):
    return actual==required or (required=="matrix" and actual in ("psd","spd")) or (required=="psd" and actual=="spd")

def output_kind(spec,model):
    if "source" in spec:
        source=spec["source"]
        from .generative_models import SOURCES as GENERATIVE_SOURCES
        from .ssl_models import SOURCES as SSL_SOURCES
        from .structured_models import SOURCES as STRUCTURED_SOURCES
        if model in STRUCTURED_SOURCES:
            if source=="raw_vector":return "vector"
            if source in STRUCTURED_SOURCES[model]:return STRUCTURED_SOURCES[model][source]
            raise ValueError("Unsupported structured model source "+source)
        if model in SSL_SOURCES:
            if source in SSL_SOURCES[model] or source=="raw_vector":return "vector"
            raise ValueError("Unsupported SSL model source "+source)
        if model in GENERATIVE_SOURCES:
            if source in GENERATIVE_SOURCES[model] or source=="raw_vector":return "vector"
            raise ValueError("Unsupported generative model source "+source)
        from .parameter_geometry import PARAMETER_SOURCES
        if source in PARAMETER_SOURCES:
            if model not in ("dinov2_vitb14_reg","resnet_ssl","vit_ssl"):raise ValueError("Parameter geometry needs neural encoder")
            if not spec.get("parameters"):raise ValueError("Explicit parameter selection required")
            if source=="parameter_feature_fisher" and spec.get("categorical_feature") is not True:raise ValueError("Declare synthetic categorical feature model")
            return "psd" if source in ("parameter_ntk","parameter_ggn","parameter_feature_fisher") else "vector"
        from .neural_probes_extra import FORWARD_SOURCES,DERIVATIVE_SOURCES
        if source in FORWARD_SOURCES:
            if model not in ("dinov2_vitb14_reg","resnet_ssl","vit_ssl") or not spec.get("module"):raise ValueError("Explicit neural module required")
            return "empirical_set"
        if source in DERIVATIVE_SOURCES:
            if model!="dinov2_vitb14_reg":raise ValueError("DINO token adapter required")
            return "matrix" if source=="attention_gradient" else "empirical_set"
        if source in ("raw_histogram","raw_texture","raw_wavelet","raw_edge"):
            if model in ("identity","window"):raise ValueError("Image source requires image encoder")
            return "empirical_set" if source=="raw_edge" else "vector"
        if source=="window":
            if model!="window": raise ValueError("Window source only for regime runner")
            return "empirical_set"
        if model in ("resnet_ssl","vit_ssl"):
            supported=("embedding","raw_vector","raw_pixels","activation","preactivation","firing_mask","topk_activation","activation_gradient","preactivation_gradient","gradient_times_activation","consistency_loss","auxiliary_loss","input_gradient","parameter_gradient","gradient_times_weight","layer_gradient_flow")
            if source in ("cnn_channel_gram","cnn_spatial_gram") and model=="resnet_ssl":return "psd"
            if source not in supported:raise ValueError("Unsupported local encoder source "+source)
        if source not in ("embedding","raw_vector","raw_pixels","activation","preactivation","patch_tokens",
            "cls_token","register_tokens","parameter_gradient","input_gradient","consistency_loss","auxiliary_loss","attention","qkv",
            "activation_gradient","preactivation_gradient","gradient_times_activation","hessian_trace","hessian_spectrum",
            "jacobian_frobenius","integrated_gradients","perturbation_response","firing_mask","topk_activation","gradient_times_weight","layer_gradient_flow","qkv_gradient"):
            raise ValueError("Unknown view source "+source)
        if model=="identity" and source not in ("embedding","raw_vector"):
            raise ValueError("Source requires image encoder")
        return {"embedding":"vector","raw_vector":"vector","raw_pixels":"empirical_set",
                "activation":"empirical_set","preactivation":"empirical_set","patch_tokens":"empirical_set",
                "cls_token":"vector","register_tokens":"empirical_set","parameter_gradient":"vector",
                "input_gradient":"vector","consistency_loss":"vector","auxiliary_loss":"vector","attention":"matrix","qkv":"empirical_set",
                "activation_gradient":"empirical_set","preactivation_gradient":"empirical_set","gradient_times_activation":"empirical_set",
                "hessian_trace":"vector","hessian_spectrum":"vector","jacobian_frobenius":"vector",
                "integrated_gradients":"vector","perturbation_response":"vector","firing_mask":"empirical_set","topk_activation":"empirical_set",
                "gradient_times_weight":"vector","layer_gradient_flow":"vector","qkv_gradient":"empirical_set"}[source]
    if "input" in spec:
        kind=output_kind(spec["input"],model)
        op=spec.get("op")
        allowed={"flatten":({"vector","matrix","psd","spd","empirical_set","scalar_sample","tensor"},"vector"),
          "mean":({"empirical_set","matrix"},"vector"),
          "quantiles":({"empirical_set","matrix"},"vector"),
          "summary":({"vector","matrix","empirical_set","scalar_sample"},"vector"),
          "scalar_sample":({"vector","empirical_set","matrix"},"scalar_sample"),
          "covariance":({"empirical_set"},"psd"),
          "shrink_covariance":({"empirical_set"},"spd"),
          "gram":({"empirical_set"},"psd"),
          "histogram":({"vector","scalar_sample"},"probability"),
          "subspace":({"empirical_set"},"subspace"),
          "row_projection":({"empirical_set"},"empirical_set"),
          "sequence":({"vector","scalar_sample"},"sequence"),
          "persistence":({"empirical_set"},"persistence"),
          "column":({"empirical_set"},"scalar_sample"),
          "discretize":({"empirical_set"},"discrete_matrix"),
          "positive":({"vector"},"vector"),
          "tensor_reshape":({"vector","matrix","empirical_set"},"tensor")}
        if op in allowed:
            if kind not in allowed[op][0]: raise ValueError("Incompatible "+op+" with "+kind)
            return allowed[op][1]
        m=resolve(op)
        if m.function is None or len(m.inputs)!=1 or not compatible(kind,m.inputs[0]):
            raise ValueError("Incompatible unary operator "+str(op))
        if m.output not in ("scalar","vector","matrix","psd","spd","probability","empirical_set","discrete_matrix","scalar_sample","sequence","subspace","persistence","tensor","manifold"):
            raise ValueError("View operator must produce numerical array")
        return "vector" if m.output=="scalar" else m.output
    if "inputs" in spec:
        kinds=[output_kind(s,model) for s in spec["inputs"]]
        op=spec.get("op")
        if op in ("concat","difference","product","ratio") and kinds and all(k=="vector" for k in kinds):
            if op!="concat" and len(kinds)!=2: raise ValueError("Pair operation needs two inputs")
            return "vector"
        if op in ("joint_tokens","cross_covariance") and len(kinds)>=2 and all(k=="empirical_set" for k in kinds):
            if op=="cross_covariance" and len(kinds)!=2: raise ValueError("Pair required")
            return "empirical_set" if op=="joint_tokens" else "matrix"
        if op=="outer" and kinds==["vector","vector"]: return "matrix"
        m=resolve(op,"interaction")
        if m.function is None or not (len(kinds)==len(m.inputs) or op=="interaction.dhsic" and len(kinds)>=2):
            raise ValueError("Invalid interaction arity")
        expected=m.inputs if op!="interaction.dhsic" else ("paired_matrix",)*len(kinds)
        if not all(compatible(k,r) or k=="empirical_set" and r=="paired_matrix" for k,r in zip(kinds,expected)):
            raise ValueError("Incompatible interaction types")
        if m.output not in ("scalar","vector","matrix","psd","spd"):
            raise ValueError("Unsupported interaction output")
        return "vector" if m.output=="scalar" else m.output
    raise ValueError("View expression needs source/input/inputs")

def validate_views(views,model):
    if not isinstance(views,list) or not views: raise ValueError("Nonempty views required")
    names=set()
    for view in views:
        if view["id"] in names: raise ValueError("Duplicate view")
        names.add(view["id"])
        kind=output_kind(view["expression"],model)
        m=resolve(view["distance"],"distance")
        if m.function is None or len(m.inputs)!=2 or not all(compatible(kind,k) for k in m.inputs):
            raise ValueError("Distance "+m.id+" incompatible with "+kind)
        if not np.isfinite(view.get("scale",1.)) or view.get("scale",1.)<=0:
            raise ValueError("Positive fixed scale required")
        if not np.isfinite(view.get("weight",1.)) or view.get("weight",1.)<0:
            raise ValueError("Nonnegative fixed weight required")
        inspect.signature(m.function).bind(None,None,**view.get("params",{}))
    if not any(v.get("weight",1.)>0 for v in views): raise ValueError("All weights zero")
    return views

class ViewExtractor:
    def __init__(self,encoder,views,model_kind=None):
        self.encoder=encoder
        self.model_kind=model_kind or ("identity" if encoder is None else "dinov2_vitb14_reg")
        self.views=validate_views(views,self.model_kind)

    def extract(self,x):
        cache={}
        return tuple(self.eval(v["expression"],x,cache).value for v in self.views)

    def extract_subset(self,x,indices):
        ids=set(indices)
        if not ids or any(not isinstance(i,int) or not 0<=i<len(self.views) for i in ids):raise ValueError("Invalid selected view indices")
        cache={}
        return tuple(self.eval(v["expression"],x,cache).value if i in ids else None for i,v in enumerate(self.views))

    def source(self,s,x,cache):
        import json
        key=json.dumps(s,sort_keys=True)
        if key in cache: return cache[key]
        kind=output_kind(s,self.model_kind)
        source=s["source"]; align=""
        if source=="window":
            value=np.asarray(x,float); align="window_samples"
            if value.ndim!=2: raise ValueError("Window must be samples by features")
        elif self.encoder is None or source=="raw_vector":
            value=np.asarray(x,float).ravel()
            if self.encoder is not None and np.asarray(x).dtype==np.uint8: value=value/255.
        elif source in ("raw_histogram","raw_texture","raw_wavelet","raw_edge"):
            from .raw_observables import raw_image
            value=raw_image(x,source,**s.get("params",{}));align="image_pixels" if source=="raw_edge" else ""
        elif source=="raw_pixels":
            value=np.asarray(x,float).reshape(-1,3)/255.; align="image_pixels"
        else:
            value,align=self.encoder.probe(x,s)
        a=finite(value)
        axes=("feature",) if a.ndim==1 else ("row","feature")
        out=Observation(a,kind,axes,align)
        cache[key]=out
        return out

    def eval(self,s,x,cache):
        if "source" in s: return self.source(s,x,cache)
        op=s["op"]; p=s.get("params",{})
        if "inputs" in s:
            items=[self.eval(i,x,cache) for i in s["inputs"]]; a=[i.value for i in items]
            if op=="concat": out=np.concatenate(a)
            elif op in ("difference","product","ratio"):
                if a[0].shape!=a[1].shape: raise ValueError("Shape mismatch")
                if op=="difference": out=a[0]-a[1]
                elif op=="product": out=a[0]*a[1]
                else:
                    eps=p.get("eps",1e-8)
                    if eps<=0 or np.any(np.abs(a[1])<eps): raise ValueError("Unstable ratio")
                    out=a[0]/a[1]
            elif op=="outer": out=np.outer(*a)
            elif op in ("joint_tokens","cross_covariance"):
                if not items[0].alignment or any(i.alignment!=items[0].alignment for i in items) or any(len(q)!=len(a[0]) for q in a):
                    raise ValueError("Aligned token/spatial rows required")
                out=np.concatenate(a,axis=1) if op=="joint_tokens" else cross_covariance(*a)
            else:
                m=resolve(op,"interaction")
                if op!="matrix.commutator" and (not items[0].alignment or any(i.alignment!=items[0].alignment for i in items) or any(len(q)!=len(a[0]) for q in a)):
                    raise ValueError("Aligned sample/token rows required")
                out=m.function(*a,**p)
            out=np.atleast_1d(out)
            kind=output_kind(s,self.model_kind)
            return Observation(finite(out),kind,("feature",) if out.ndim==1 else ("row","feature"),
                               items[0].alignment if op=="joint_tokens" else "")
        item=self.eval(s["input"],x,cache); a=item.value; align=""
        if op=="flatten": out=a.ravel()
        elif op=="mean": out=a.mean(axis=0)
        elif op=="quantiles": out=np.quantile(a,p.get("q",[.1,.5,.9]),axis=0).ravel()
        elif op=="summary":
            out=np.array([float(describe(a,name,axis=None)) for name in p.get("stats",["mean","std","rms","median"])])
        elif op=="scalar_sample": out=a.ravel()
        # Flattening discards row alignment unless there is exactly one column.
        elif op=="covariance": out=covariance(a)
        elif op=="shrink_covariance": out=shrink_covariance(a,**p)
        elif op=="gram": out=gram(a)
        elif op=="histogram": out=histogram(a,**p)
        elif op=="subspace":
            rank=p.get("rank",2); centered=a-a.mean(0)
            if rank<1 or np.linalg.matrix_rank(centered)<rank: raise ValueError("Insufficient rank")
            out=np.linalg.svd(centered,full_matrices=False)[2][:rank].T
        elif op=="row_projection":
            d=p["dimension"]; seed=p.get("seed",0)
            if d<1: raise ValueError("Positive dimension")
            mat=np.random.default_rng(seed).normal(size=(a.shape[1],d))/np.sqrt(d)
            out=a@mat; align=item.alignment
        elif op=="sequence": out=a.ravel()
        elif op=="column":
            out=a[:,p["index"]];align=item.alignment
        elif op=="discretize":
            edges=vector(p["edges"])
            if np.any(np.diff(edges)<=0):raise ValueError("Sorted bin edges required")
            out=np.digitize(a,edges);align=item.alignment
        elif op=="tensor_reshape":
            shape=tuple(p["shape"])
            if len(shape)<2 or any(n<1 for n in shape) or np.prod(shape)!=a.size or a.size>p.get("max_elements",262144):raise ValueError("Invalid explicit tensor shape")
            out=a.reshape(shape)
        elif op=="positive":
            eps=p.get("eps",1e-8)
            if eps<=0:raise ValueError("Positive epsilon")
            out=np.abs(a)+eps
        elif op=="persistence":
            from ripser import ripser
            out=ripser(a,maxdim=p.get("maxdim",1))["dgms"][p.get("dimension",1)]
            out=out[np.isfinite(out).all(1)]
            if not len(out): raise ValueError("No finite persistence intervals")
        else:
            m=resolve(op)
            out=m.function(a,**p)
        kind=output_kind(s,self.model_kind)
        value=finite(np.atleast_1d(out))
        axes=tuple("axis_"+str(i) for i in range(value.ndim)) if kind=="tensor" else ("feature",) if value.ndim==1 else ("row","feature")
        return Observation(value,kind,axes,align)
