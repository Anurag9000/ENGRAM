"""Finite lazy grid and compatible view-subset enumeration."""
from copy import deepcopy
from itertools import product,islice,combinations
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
                if len(method.inputs)!=2 or not all(compatible(kind,k) for k in method.inputs):
                    raise ValueError("Incompatible representation")
                result.append({"id":"v_"+fingerprint([expr,d])[:10],"expression":expr,"distance":d["id"],
                    "params":d.get("params",{}),"scale":d.get("scale",1.),"weight":d.get("weight",1.)})
            except (ValueError,KeyError) as e:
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

def expression_space(sources,unary,binary,max_depth=1,max_expressions=1000,higher=None):
    """Bounded typed expression generation; validity is checked by view_catalog.

    Each operator has id and optional params. No arbitrary code evaluation.
    Pairing-sensitive operators still require runtime aligned observations.
    """
    if max_depth<0 or max_expressions<1: raise ValueError("Invalid expression limits")
    pool=[];seen=set()
    def add(x):
        h=fingerprint(x)
        if h not in seen and len(pool)<max_expressions:
            seen.add(h);pool.append(x);return True
        return False
    for s in sources: add(s)
    higher=higher or []
    for _ in range(max_depth):
        prior=list(pool)
        for x in prior:
            for op in unary:
                add({"op":op["id"],"input":x,"params":op.get("params",{})})
                if len(pool)>=max_expressions:return pool
        for a,b in combinations(prior,2):
            for op in binary:
                add({"op":op["id"],"inputs":[a,b],"params":op.get("params",{})})
                if op.get("directional",False):
                    add({"op":op["id"],"inputs":[b,a],"params":op.get("params",{})})
                if len(pool)>=max_expressions:return pool
        for op in higher:
            arity=op.get("arity",3)
            if arity<3:raise ValueError("Higher-order operator arity >=3")
            for group in combinations(prior,arity):
                add({"op":op["id"],"inputs":list(group),"params":op.get("params",{})})
                if len(pool)>=max_expressions:return pool
    return pool
