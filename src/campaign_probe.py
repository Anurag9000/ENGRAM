"""Domain-aware finite registry fixture execution, not method validation.

Only ordinary numerical callables whose declared argument types and required
parameters are supplied are attempted. Unknown contracts remain explicit.
"""
import inspect,time
import numpy as np
from .registry import resolve,availability
from .utils import atomic_json

def fixtures():
    rng=np.random.default_rng(931)
    a=rng.uniform(.1,1.,(12,4));b=rng.uniform(.1,1.,(12,4))
    v=np.array([.1,.2,.3,.4]);w=np.array([.4,.3,.2,.1])
    A=a.T@a+np.eye(4);B=b.T@b+np.eye(4)
    return {"vector":(v,w),"scalar":(.4,.6),"scalar_sample":(a[:,0],b[:,0]),
            "scalar_samples":([a[:,0],a[:,1]],[b[:,0],b[:,1]]),
            "probability":(v,w),"empirical_set":(a,b),"paired_matrix":(a,b),
            "matrix":(A,B),"psd":(A,B),"spd":(A,B),"sequence":(a[:,0],b[:,0]),
            "subspace":(np.linalg.qr(A[:,:2])[0],np.linalg.qr(B[:,:2])[0]),
            "discrete_matrix":((a*3).astype(int),(b*3).astype(int)),
            "persistence":(np.array([[0.,1.],[.2,.8]]),np.array([[0.,1.1],[.3,.9]])),
            "tensor":(a.reshape(3,4,4),b.reshape(3,4,4)),
            "pvalues":(np.array([.01,.2,.4]),),"weights":(np.ones(4)/4,),
            "scores":(v,),"view_distances":(v,),"component_view_scores":(a,),
            "log_densities":(np.log(v),),"log_weights":(np.log(w),),
            "aligned_vector_views":([a,b],),"aligned_partitions":([np.arange(12)%3,np.arange(12)%4],),
            "empirical_sets":([a,b],),"categorical_stream":(np.arange(12)%3,),
            "scalar_stream":(a[:,0],),"vector_stream":(a,),
            "partition":(np.arange(12)%3,),"gradient_rows":(a,),"point_index":(1,2),
            "shared_cloud":(a,),"direction":(v,w),
            "alarm_count":(1,),"path_count":(10,),"failure_probability":(.05,)}

def argument_fixture(id):
    m=resolve(id)
    if m.family not in ("statistic","representation","interaction","distance","kernel","fusion","transform","test"):
        raise ValueError("Separate experiment/model/stateful protocol required")
    if m.mode not in ("stateless","standalone") or m.function is None or inspect.isclass(m.function):
        raise ValueError("No stateless numerical callable contract")
    f=fixtures();counts={};args=[]
    for kind in m.inputs:
        if kind not in f:raise ValueError("No explicit fixture for input kind "+kind)
        n=counts.get(kind,0);counts[kind]=n+1;args.append(f[kind][n%len(f[kind])])
    kw={}
    # Explicit finite required parameters, not guesses from a signature name.
    if id in ("transform.random_projection","transform.countsketch"):kw={"dimension":3,"seed":42}
    if id=="stat.entropy":kw={}
    inspect.signature(m.function).bind(*args,**kw)
    return m,args,kw

def probe_plan(id):
    try:argument_fixture(id);return None
    except (ValueError,TypeError,KeyError) as e:return str(e)

def describe(value):
    if isinstance(value,dict):return {str(k):describe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [describe(v) for v in value]
    if value is None or isinstance(value,(str,bool)):return value
    if hasattr(value,"detach"):value=value.detach().cpu().numpy()
    a=np.asarray(value)
    if a.dtype.kind not in "biufc":raise TypeError("Non-numeric or stateful fixture output")
    if not np.isfinite(a).all():raise FloatingPointError("Nonfinite numerical output")
    if a.size<=32 and a.dtype.kind!="c":return a.tolist()
    return {"shape":list(a.shape),"dtype":str(a.dtype),"size":int(a.size),
            "abs_min":float(np.abs(a).min()) if a.size else None,"abs_max":float(np.abs(a).max()) if a.size else None}

def run_probe(id,output):
    began=time.perf_counter();result={"method":id,"note":"Finite typed fixture execution, not fidelity or mathematical correctness proof"}
    try:
        if availability(id)=="missing_dependency":
            result.update(status="unavailable",reason="Registered optional dependency absent")
        else:
            m,args,kw=argument_fixture(id)
            result.update(status="completed",output=describe(m.function(*args,**kw)))
    except (ValueError,TypeError,KeyError,NotImplementedError) as e:
        result.update(status="rejected",reason=repr(e))
    except (ImportError,ModuleNotFoundError) as e:result.update(status="unavailable",reason=repr(e))
    except Exception as e:result.update(status="failed",reason=repr(e))
    result["seconds"]=time.perf_counter()-began;atomic_json(output,result);return result
