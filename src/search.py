"""Finite lazy grid and compatible view-subset enumeration."""
from copy import deepcopy
from itertools import product,islice,combinations,combinations_with_replacement,permutations
import inspect
from collections import Counter
from .utils import fingerprint
from .views import output_kind,compatible
from .registry import resolve

def grid(base,axes,max_trials):
    if max_trials<1: raise ValueError("max_trials must be positive")
    if not all(isinstance(v,list) and v for v in axes.values()):
        raise ValueError("Grid axes must be nonempty lists")
    keys=list(axes); seen=set()
    for values in islice(product(*(axes[k] for k in keys)),max_trials):
        cfg=deepcopy(base)
        for key,value in zip(keys,values):
            obj=cfg;parts=key.split(".")
            for part in parts[:-1]:
                if part not in obj or not isinstance(obj[part],dict):
                    raise ValueError("Invalid grid path "+key)
                obj=obj[part]
            obj[parts[-1]]=value
        h=fingerprint(cfg)
        if h not in seen: seen.add(h); yield cfg

def view_catalog(space,model):
    """Explicit finite expression list x distance list; rejects incompatible types."""
    result=[]; invalid=[]
    for i,expr in enumerate(space["expressions"]):
        try: kind=output_kind(expr,model)
        except (ValueError,KeyError) as e:
            invalid.append({"expression":i,"reason":str(e)});continue
        for choice in space["distances"]:
            d=choice if isinstance(choice,dict) else {"id":choice}
            try:
                method=resolve(d["id"],"distance")
                if method.function is None or len(method.inputs)!=2 or not all(compatible(kind,k) for k in method.inputs):
                    raise ValueError("Incompatible representation")
                inspect.signature(method.function).bind(None,None,**d.get("params",{}))
                result.append({"id":"v_"+fingerprint([expr,d])[:10],"expression":expr,"distance":d["id"],
                    "params":d.get("params",{}),"scale":d.get("scale",1.),"weight":d.get("weight",1.)})
            except (ValueError,KeyError,TypeError) as e:
                invalid.append({"expression":i,"distance":d["id"],"reason":str(e)})
    seen=set();unique=[]
    for v in result:
        if v["id"] not in seen: seen.add(v["id"]);unique.append(v)
    return unique,invalid

def view_grid(base,space,max_trials):
    catalog,invalid=view_catalog(space,base["model"]["id"])
    orders=space.get("orders",[1,2])
    if max_trials<1 or any(k<1 for k in orders): raise ValueError("Invalid search cap/order")
    def generate():
        for k in orders:
            for subset in combinations(catalog,k):
                if space.get("unique_expression",True) and len({fingerprint(v["expression"]) for v in subset})<k:
                    continue
                c=deepcopy(base); c["views"]=list(subset); c["transforms"]=[]
                yield c
    return islice(generate(),max_trials),{"compatible_views":len(catalog),"rejected":invalid}

def expression_space(sources,unary,binary,max_depth=1,max_expressions=1000,higher=None,
                     model=None,max_attempts=100000,return_report=False):
    """Finite recursive grammar with optional early type filtering.

    Ordered operators enumerate permutations; symmetric operators enumerate
    combinations. Repeated arguments require repeat=true. Only explicitly
    declared symmetric operations are canonicalized; unknown identities are
    not assumed. Shape/alignment conditions still require observed data.
    """
    if max_depth<0 or max_expressions<1 or max_attempts<1:raise ValueError("Invalid expression limits")
    pool=[];seen=set();stats=Counter();reasons=Counter()
    def add(x):
        if len(pool)>=max_expressions or stats["attempted"]>=max_attempts:return False
        stats["attempted"]+=1
        h=fingerprint(x)
        if h in seen:
            stats["deduplicated"]+=1;return True
        seen.add(h)
        if model is not None:
            try:output_kind(x,model)
            except (ValueError,KeyError,TypeError) as e:
                stats["rejected"]+=1;reasons[str(e)]+=1;return True
        pool.append(x);stats["accepted"]+=1
        return True
    def finish():
        report={"counts":dict(stats),"rejection_reasons":dict(reasons),"max_attempts":max_attempts,
                "max_expressions":max_expressions,"type_filter_model":model,
                "stopped_at_cap":len(pool)>=max_expressions or stats["attempted"]>=max_attempts}
        return (pool,report) if return_report else pool
    for source in sources:
        if not add(deepcopy(source)):return finish()
    higher=higher or []
    for _ in range(max_depth):
        prior=list(pool);start=len(pool)
        for x in prior:
            for op in unary:
                if not add({"op":op["id"],"input":x,"params":op.get("params",{})}):return finish()
        for op,arity in [(v,2) for v in binary]+[(v,v.get("arity",3)) for v in higher]:
            if arity<2 or arity>8:raise ValueError("Supported interaction arity 2–8")
            directional=op.get("directional",True)
            repeat=op.get("repeat",False)
            if directional:
                groups=product(prior,repeat=arity) if repeat else permutations(prior,arity)
            else:
                groups=combinations_with_replacement(prior,arity) if repeat else combinations(prior,arity)
            for group in groups:
                inputs=list(group)
                if not directional:inputs.sort(key=fingerprint)
                if not add({"op":op["id"],"inputs":inputs,"params":op.get("params",{})}):return finish()
        if len(pool)==start:break
    return finish()
