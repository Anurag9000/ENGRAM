"""Persistent finite campaign planner and local executor.

Only explicitly declared finite axes are enumerated. Rejected, unavailable,
deduplicated and unscanned configurations are not counted as executable jobs.
No test evaluation is supported by this runner. Jobs use isolated attempt
directories; completed jobs are immutable. Interrupted/failed jobs can retry
in a fresh attempt rather than silently overwriting output.
"""
from collections import Counter
from copy import deepcopy
from itertools import product,islice
from pathlib import Path
import json,math,os,subprocess,sys
from .utils import fingerprint,atomic_json
from .design import assign,estimate
from .registry import METHODS,availability,resolve
from .provenance import code_identity

COMMANDS={"train","offline","deep-image","regime","detect","particles","latent","subspace","multiview-offline","reproduce","train-auxiliary"}

def read(p):return json.loads(Path(p).read_text())

def method_ids(value):
    ids=set()
    def visit(v):
        if isinstance(v,str) and v in METHODS:ids.add(v)
        elif isinstance(v,dict):
            for k,q in v.items():
                if k=="mode" and isinstance(q,str) and "cluster."+q in METHODS:ids.add("cluster."+q)
                elif k=="id" and isinstance(q,str) and "model."+q in METHODS:ids.add("model."+q)
                visit(q)
        elif isinstance(v,list):
            for q in v:visit(q)
    visit(value);return ids

def inspect_job(command,cfg,algorithm=None,params=None):
    from .experiments import validate
    if command not in COMMANDS:raise ValueError("Unsupported campaign command")
    if command=="train":validate(cfg)
    elif command in ("offline","latent","subspace","multiview-offline"):validate(cfg)
    elif command=="deep-image":
        from .deep_image import METHODS as names
        if algorithm not in names:raise ValueError("Unknown image algorithm")
        if cfg.get("data",{}).get("dataset") not in ("synthetic_images","cifar10","cifar100"):raise ValueError("Unsupported image data")
    elif command in ("regime","particles"):validate(cfg["base"])
    elif not isinstance(cfg,dict):raise ValueError("Expected configuration object")
    if params and command not in ("offline","latent","subspace","multiview-offline"):raise ValueError("Command does not accept --params")
    if algorithm and command not in ("offline","deep-image","subspace","multiview-offline"):raise ValueError("Command does not accept --algorithm")
    ids=method_ids(cfg)
    if algorithm:
        name=("offline." if command!="deep-image" else "cluster.")+algorithm
        if command=="multiview-offline":name="cluster."+algorithm
        if name not in METHODS and "cluster."+algorithm in METHODS:name="cluster."+algorithm
        if name in METHODS:resolve(name);ids.add(name)
        elif command in ("offline","deep-image","multiview-offline","subspace"):raise ValueError("Unknown registry algorithm "+algorithm)
    missing=sorted(i for i in ids if availability(i)=="missing_dependency")
    return sorted(ids),missing,estimate(cfg) if command in ("train","offline","latent","subspace","multiview-offline") else None

def plan(spec,output):
    root=Path(output)
    if (root/"ledger.json").exists():raise FileExistsError("Campaign already exists")
    limit=spec.get("max_attempts",10000)
    if not isinstance(limit,int) or limit<1 or not spec.get("stages"):raise ValueError("Explicit stages and positive finite cap required")
    root.mkdir(parents=True,exist_ok=True)
    rows=[];seen=set();attempted=0;nominal=0;stage_names=set()
    for stage in spec["stages"]:
        name=stage["name"];command=stage.get("command","train")
        if name in stage_names:raise ValueError("Duplicate stage name")
        stage_names.add(name)
        base=read(stage["base"]) if isinstance(stage["base"],str) else deepcopy(stage["base"])
        axes=stage.get("axes",{})
        if any(not isinstance(v,list) or not v for v in axes.values()):raise ValueError("Nonempty finite axes required")
        algos=stage.get("algorithms",[None]);parameters=stage.get("parameters",[{}])
        if not isinstance(algos,list) or not algos or not isinstance(parameters,list) or not parameters:raise ValueError("Nonempty algorithm/parameter lists")
        count=math.prod(map(len,axes.values()))*len(algos)*len(parameters);nominal+=count
        values=product(*axes.values(),algos,parameters)
        for raw in islice(values,max(0,limit-attempted)):
            attempted+=1;v=dict(zip(axes,raw[:len(axes)]));algo,params=raw[-2:]
            row={"ordinal":attempted,"stage":name,"command":command,"values":v,"algorithm":algo,"params":params}
            try:
                cfg=assign(base,v)
                if command in ("regime","particles") and isinstance(cfg.get("base"),str):cfg["base"]=read(cfg["base"])
                key_cfg=deepcopy(cfg);key_cfg.pop("output",None);key_cfg.pop("name",None)
                key=fingerprint([command,key_cfg,algo,params]);row["job_id"]=key
                if key in seen:row["status"]="deduplicated"
                else:
                    seen.add(key)
                    ids,missing,cost=inspect_job(command,cfg,algo,params)
                    row.update(method_ids=ids,missing_dependencies=missing,resource_estimate=cost)
                    row["status"]="unavailable" if missing else "queued"
                    atomic_json(root/"configs"/(key+".json"),cfg)
            except (ValueError,KeyError,TypeError,ImportError,MemoryError) as e:
                row.update(status="rejected",reason=str(e))
            rows.append(row)
    ledger={"schema_version":1,"spec_hash":fingerprint(spec),"code_hash":code_identity(),"nominal":nominal,"scanned":attempted,
            "unscanned":nominal-attempted,"counts":dict(Counter(r["status"] for r in rows)),"jobs":rows,
            "note":"Exact only for declared finite axes and syntactic deduplication; no mathematical-equivalence or runtime-feasibility guarantee."}
    atomic_json(root/"spec.json",spec);atomic_json(root/"ledger.json",ledger)
    return {k:v for k,v in ledger.items() if k!="jobs"}

def execute(output,max_jobs=None,retry=False):
    root=Path(output);p=root/"ledger.json";ledger=read(p)
    if fingerprint(read(root/"spec.json"))!=ledger["spec_hash"]:raise ValueError("Campaign specification changed")
    if ledger["code_hash"]!=code_identity():raise ValueError("Campaign code changed; create a new ledger")
    if max_jobs is not None and (not isinstance(max_jobs,int) or max_jobs<1):raise ValueError("Invalid job limit")
    def save():
        ledger["counts"]=dict(Counter(r["status"] for r in ledger["jobs"]))
        atomic_json(p,ledger)
    count=0
    for row in ledger["jobs"]:
        if row["status"]!="queued" and not(retry and row["status"] in ("failed","running")):continue
        if max_jobs is not None and count>=max_jobs:break
        key=row["job_id"];cfg=read(root/"configs"/(key+".json"));command=row["command"]
        check=deepcopy(cfg);check.pop("name",None);check.pop("output",None)
        if fingerprint([command,check,row["algorithm"],row["params"]])!=key:raise ValueError("Resolved job config changed")
        n=len(row.get("attempts",[]))+1
        attempt=root/"attempts"/key/str(n);attempt.mkdir(parents=True,exist_ok=False)
        cfg["output"]=str((attempt/"runs").resolve())
        if command=="reproduce":cfg["features"]["output"]=cfg["output"]
        if command=="regime":
            # The regime runner resolves a nested base config file.
            base=deepcopy(cfg["base"]);base["output"]=cfg["output"]
            atomic_json(attempt/"base.json",base);cfg["base"]=str((attempt/"base.json").resolve())
        if command=="particles":
            base=deepcopy(cfg["base"]);base["output"]=cfg["output"]
            atomic_json(attempt/"base.json",base);cfg["base"]=str((attempt/"base.json").resolve())
        atomic_json(attempt/"config.json",cfg)
        args=[sys.executable,str(Path(__file__).resolve().parents[1]/"run.py"),command,"--config",str(attempt/"config.json")]
        if row["algorithm"] is not None:args+=["--algorithm",row["algorithm"]]
        if row["params"]:args+=["--params",json.dumps(row["params"])]
        a={"attempt":n,"path":str(attempt),"args":args};row.setdefault("attempts",[]).append(a)
        row["status"]="running";save()
        try:
            with (attempt/"stdout.log").open("w") as out,(attempt/"stderr.log").open("w") as err:
                proc=subprocess.run(args,stdout=out,stderr=err,check=False)
            a["returncode"]=proc.returncode;row["status"]="completed" if proc.returncode==0 else "failed"
        except OSError as e:
            a["error"]=repr(e);row["status"]="failed"
        save();count+=1
    return {"executed_this_invocation":count,"counts":ledger["counts"],"ledger":str(p)}
