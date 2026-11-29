"""One entry point for the master ENGRAM campaign. No automatic final-test access.

The committed JSONL is immutable intent. Runtime state, resolved configs,
attempt logs and output manifests are stored under an ignored run directory.
One writer at a time; interruption is recorded and retries use new attempts.
"""
import argparse,copy,csv,json,os,sys,subprocess,time
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from .utils import atomic_json,fingerprint,environment
from .provenance import code_identity
from .campaign_probe import probe_plan
from .campaign_results import aggregate_results

ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/"campaign"/"MASTER_JOBS.jsonl"
SCOPE=ROOT/"campaign"/"MASTER_SCOPE.json"

def read(p):return json.loads(Path(p).read_text())
def jobs(suite="ultra"):
    path=ROOT/"campaign"/"ULTRA_JOBS.jsonl" if suite in ("ultra","omega") else ROOT/"campaign"/"FOCUSED_JOBS.jsonl" if suite=="focused" else SPEC
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def patches(cfg,changes):
    for key,value in (changes or {}).items():
        path=key.split(".");d=cfg
        for k in path[:-1]:
            if not isinstance(d.get(k),dict):d[k]={}
            d=d[k]
        d[path[-1]]=copy.deepcopy(value)
    return cfg
@lru_cache(maxsize=128)
def base_config(path):return read(ROOT/path)

def resolve_config(row):
    cfg=copy.deepcopy(row["inline_config"]) if "inline_config" in row else copy.deepcopy(base_config(row["config"])) if row["config"] else {}
    for k in ("base",):
        if isinstance(cfg.get(k),str) and row["command"] in ("regime","particles","optimize","calibrate-structure","successive-halving","sweep","ablate"):
            cfg[k]=copy.deepcopy(base_config(cfg[k]))
    cfg=patches(cfg,row["patch"])
    if row.get("evidence_tier") and row["command"] in ("train","offline") and cfg.get("model",{}).get("id")=="dinov2_vitb14_reg":
        if cfg["cluster"]["mode"]!="adaptive_view_selection":cfg.setdefault("cache",{})["source_bank"]=True
    if row.get("evidence_tier") and row["command"]=="detect":cfg["shared_cache"]="cache/detector_paths"
    return cfg
def validate_jobs(rows):
    ids=set()
    for r in rows:
        if r["id"] in ids or not set(r["deps"])<=ids:raise ValueError("Duplicate ID or forward dependency: "+r["id"])
        ids.add(r["id"])
        if r["config"] and not (ROOT/r["config"]).is_file():raise FileNotFoundError(r["config"])
    return rows
def typed_rows():
    """Every registry ID is accounted for; executable single-view defaults only
    where the type contract and callable signature permit. Multi-view subset
    expansion uses the existing finite declared statistics.json grammar.
    """
    from .registry import rows as registry_rows,resolve
    from .search import view_catalog
    from .views import output_kind
    reg=registry_rows();base=read(ROOT/"configs/multiview.json")
    spec=read(ROOT/"configs/statistics.json");space=spec["view_space"]
    distances=[r["id"] for r in reg if r["family"]=="distance"]
    expressions=list(space["expressions"])
    # Generate unary candidates with no undeclared arguments. Shape and
    # domain checks remain runtime checks, not claims of validity.
    for r in reg:
        if r["family"] in ("statistic","representation","transform") and r["mode"]=="stateless":
            expressions.append({"op":r["id"],"input":{"source":"embedding"}})
            expressions.append({"op":r["id"],"input":{"op":"outer","inputs":[{"source":"embedding"},{"source":"embedding"}]}})
    compatible,rejected=view_catalog({"expressions":expressions,"distances":distances},"identity")
    out=[];n=0;seen=set()
    def append(views,seed,stage):
        nonlocal n
        key=fingerprint([views,seed])
        if key in seen:return
        seen.add(key)
        n+=1;id=f"V{n:07d}"
        out.append({"id":id,"stage":stage,"command":"train","config":"configs/multiview.json",
                   "patch":{"seed":seed,"views":views,"transforms":[],"eval.label_free_selection":True},
                   "params":{},"algorithm":"","gate":"none","deps":[],"note":"Typed finite candidate; subject to observed domain checks."})
        out.append({"id":id+"C","stage":stage,"command":"calibrate","config":"","patch":{},"params":{},"algorithm":"",
                    "gate":"none","deps":[id],"note":"Frozen calibration"})
        out.append({"id":id+"E","stage":stage,"command":"evaluate","config":"","patch":{},"params":{},"algorithm":"",
                    "gate":"none","deps":[id,id+"C"],"note":"Frozen development inference"})
    for v in compatible:
        for seed in (42,43,44):append([v],seed,"typed_single_view")
    # Exhaust the finite original declared view catalog for subset sizes 1–4.
    # Explicit unique-expression rule; no all-registry Cartesian explosion.
    from itertools import combinations
    c,invalid=view_catalog(space,"identity");rejected+=invalid
    for order in (1,2,3,4):
        for subset in combinations(c,order):
            if len({fingerprint(v["expression"]) for v in subset})!=order:continue
            for seed in (42,43,44):
                append(list(subset),seed,"typed_multiview")
    # Explicit recursive algebra on four equal-width vector expressions.
    from itertools import permutations,product
    src={"source":"embedding"}
    pool=[src,{"op":"transform.abs","input":src},{"op":"transform.unit","input":src},
          {"op":"transform.countsketch","input":src,"params":{"dimension":8,"seed":42}}]
    expr=[]
    for a,b in permutations(pool,2):
        for op in ("concat","difference","product","ratio","outer"):
            expr.append({"op":op,"inputs":[a,b]})
    for order in (3,4):
        for subset in combinations(pool,order):
            for op in ("concat","product"):
                q=subset[0]
                for v in subset[1:]:q={"op":op,"inputs":[q,v]}
                expr.append(q)
    # A bounded second statistic layer, preserving explicitly declared axes.
    for q in expr[:]:
        expr.append({"op":"summary" if q["op"]!="outer" else "stat.spectral_entropy","input":q})
    algebra,invalid=view_catalog({"expressions":expr,"distances":["dist.l1","dist.l2sq","dist.cosine","dist.frobenius"]},"identity")
    rejected+=invalid
    for v in algebra:
        for seed in (42,43,44):append([v],seed,"typed_recursive_interactions")
    window_rows,window_rejected=window_expansion(reg)
    out+=window_rows;rejected+=window_rejected
    return out,reg,rejected

def window_expansion(reg):
    """Finite aligned-window unary, binary and higher-order grammar.

    Directional order is preserved. We intentionally use a declared four-view
    pool and a limited compatible metric set, not an infinite recursive grid.
    """
    from itertools import product,permutations
    from .views import output_kind,compatible
    from .search import view_catalog
    from .registry import resolve
    import inspect
    w={"source":"window"}
    projected=[w]+[{"op":"row_projection","input":w,"params":{"dimension":4,"seed":seed}} for seed in (42,43,44)]
    columns=[{"op":"column","input":w,"params":{"index":i}} for i in (0,1,2)]
    discrete=[{"op":"discretize","input":v,"params":{"edges":[-.5,0.,.5]}} for v in projected[:3]]
    matrices=[{"op":"shrink_covariance","input":v,"params":{"shrink":.2}} for v in projected[1:]]
    pool=projected+columns+discrete+matrices
    expr=list(pool)+[{"op":"summary","input":w},{"op":"covariance","input":w},
          {"op":"subspace","input":w,"params":{"rank":2}},{"op":"gram","input":w}]
    for r in reg:
        if r["family"] in ("statistic","representation","transform") and r["mode"]=="stateless" and len(r["inputs"])==1:
            for v in (w,columns[0],discrete[0],matrices[0]):
                expr.append({"op":r["id"],"input":v})
        if r["family"]!="interaction" or r["mode"]!="stateless" or r["output"] not in ("scalar","vector","matrix","psd","spd"):continue
        m=resolve(r["id"])
        if m.function is None:continue
        arities=(2,3,4) if r["id"]=="interaction.dhsic" else (len(r["inputs"]),)
        for n in arities:
            if n<2 or n>4:continue
            expected=["paired_matrix"]*n if r["id"]=="interaction.dhsic" else r["inputs"]
            choices=[]
            for kind in expected:
                choices.append([v for v in pool if compatible(output_kind(v,"window"),kind) or
                                (output_kind(v,"window")=="empirical_set" and kind=="paired_matrix")])
            for group in product(*choices):
                if len({fingerprint(v) for v in group})<2:continue
                try:inspect.signature(m.function).bind(*([None]*n))
                except (ValueError,TypeError):continue
                expr.append({"op":r["id"],"inputs":list(group)})
    for a,b in permutations(projected,2):
        expr.extend([{"op":"joint_tokens","inputs":[a,b]},{"op":"cross_covariance","inputs":[a,b]}])
    distances=["dist.l1","dist.l2sq","dist.cosine","dist.frobenius","dist.bures2",
               "dist.log_euclidean","dist.mmd2","dist.energy2","dist.wasserstein1","dist.ks","dist.principal_angles"]
    catalog,invalid=view_catalog({"expressions":expr,"distances":distances},"window")
    result=[]
    for v in catalog:
        for seed in (42,43,44):
            result.append({"id":f"W{len(result)+1:07d}","stage":"typed_window_interactions","command":"regime","config":"configs/regime.json",
                           "patch":{"base.seed":seed,"window_views":[v]},"params":{},"algorithm":"","gate":"none","deps":[],
                           "note":"Aligned trailing-window typed experiment, separate regime task."})
    return result,invalid

def state_path(root,id):return root/"state"/(id+".json")
def state(root,row):
    p=state_path(root,row["id"])
    if p.exists():return read(p)
    if row.get("canonical_job"):
        original=state_path(root,row["canonical_job"])
        if original.exists() and read(original)["status"]=="completed":
            return {**read(original),"attempts":0,"reused_from":row["canonical_job"]}
        return {"status":"deduplicated","reason":"Exact config reuse: "+row["canonical_job"],"attempts":0}
    return {"status":row.get("preflight_status","blocked" if row["command"]=="blocked" else "pending"),"reason":row.get("preflight_reason",""),"attempts":0}
def save(root,row,s):atomic_json(state_path(root,row["id"]),s)
def initialize(root,include_typed=True,suite="ultra"):
    if suite in ("followup","replication"):
        m=read(root/"manifest.json");rows=read(root/"jobs.json")
        if m["suite"]!=suite or m["code_hash"]!=code_identity() or m["jobs_hash"]!=fingerprint(rows) or m["receipt_hash"]!=fingerprint(read(root/"selection_receipt.json")):
            raise ValueError("Follow-up provenance mismatch")
        return validate_jobs(rows)
    if suite not in ("omega","ultra","focused","exhaustive"):raise ValueError("Unknown campaign suite")
    if suite in ("omega","ultra","focused"):include_typed=False
    root.mkdir(parents=True,exist_ok=True)
    p=root/"manifest.json"
    if p.exists():
        m=read(p)
        if m["code_hash"]!=code_identity() or m["spec_hash"]!=fingerprint(jobs(suite)) or m["typed"]!=include_typed or m.get("suite","exhaustive")!=suite:
            raise ValueError("Campaign code/spec/typed setting changed; use a new ledger")
        rows=read(root/"jobs.json")
        if fingerprint(rows)!=m["jobs_hash"]:raise ValueError("Runtime job ledger changed")
        if suite=="omega":
            from .omega_campaign import write_plan
            write_plan(root,rows,read(root/"registry_inventory.json"))
        return rows
    rows=validate_jobs(jobs(suite))
    from .registry import rows as registry_rows
    reg=registry_rows();rejected=[]
    if include_typed:
        extra,reg,rejected=typed_rows();rows+=extra
    # Each registry entry gets an explicit integration record. Numeric fixture
    # jobs are added only when a callable and a typed fixture are available.
    probes=[];inventory=[]
    for i,r in enumerate(reg):
        reason=probe_plan(r["id"])
        probe_id=None
        if reason is None:
            probe_id=f"M{i+1:04d}"
            probes.append({"id":probe_id,"stage":"method_fixture","command":"method-probe","config":"",
                "patch":{"method":r["id"]},"params":{},"algorithm":"","gate":"none","deps":[],
                "note":"Finite numeric fixture; not original-paper fidelity."})
        inventory.append({**r,"fixture_job":probe_id,"fixture_not_scheduled_reason":reason})
    if suite in ("omega","ultra","focused"):
        # Group fixture processes while retaining individual method outcomes.
        probes=[{"id":f"B{i//32+1:03d}","stage":"method_fixture","command":"method-batch","config":"",
                 "patch":{"methods":[p["patch"]["method"] for p in probes[i:i+32]]},"params":{},"algorithm":"","gate":"none","deps":[],
                 "note":"Up to 32 independent numerical fixtures; per-method status retained","hypotheses":["H16"]} for i in range(0,len(probes),32)]
        lookup={m:p["id"] for p in probes for m in p["patch"]["methods"]}
        for r in inventory:r["fixture_job"]=lookup.get(r["id"])
        from .focused_campaign import write_coverage
        write_coverage(root,rows,inventory)
        if suite in ("ultra","omega"):
            from .ultra_campaign import write_deferred
            write_deferred(root,rows)
    pre=[r for r in rows if r["stage"] in ("preflight","prepare_assets","extract_assets")]
    rows=pre+probes+[r for r in rows if r["stage"] not in ("preflight","prepare_assets","extract_assets")]
    reg=inventory
    # Report runs only after training/search rows, even dynamically generated.
    rows=validate_jobs([r for r in rows if r["command"]!="report"]+[r for r in rows if r["command"]=="report"])
    reg=preflight_rows(rows,reg)
    if suite in ("ultra","omega"):
        from .ultra_campaign import canonicalize
        atomic_json(root/"equivalent_jobs.json",canonicalize(rows))
    atomic_json(root/"jobs.json",rows)
    atomic_json(root/"registry_inventory.json",reg)
    with (root/"registry_ledger.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["id","family","mode","availability","fixture_job","reason","linked_job_count","example_job_ids"])
        for r in reg:w.writerow([r["id"],r["family"],r["mode"],r["availability"],r["fixture_job"],r["fixture_not_scheduled_reason"],r["linked_job_count"],";".join(r["example_job_ids"])])
    atomic_json(root/"typed_rejections.json",rejected)
    atomic_json(p,{"schema":1,"code_hash":code_identity(),"spec_hash":fingerprint(jobs(suite)),"jobs_hash":fingerprint(rows),
                   "typed":include_typed,"suite":suite,"environment":environment(),"scope":read(ROOT/"campaign"/"ULTRA_SCOPE.json" if suite in ("ultra","omega") else ROOT/"campaign"/"FOCUSED_SCOPE.json" if suite=="focused" else SCOPE),
                   "note":"Registry inventory is not a job count. Typed candidates may fail data-dependent conditions. Nested searches record their own child ledgers/results."})
    if suite=="omega":
        from .omega_campaign import write_plan
        write_plan(root,rows,reg)
    return rows

def preflight_rows(rows,reg):
    """Check configured signatures/types without loading real data or model weights."""
    from .registry import METHODS,resolve,availability
    from .experiments import validate
    from .views import validate_views
    from .sequential import detector
    from .campaign import method_ids
    from .utils import fingerprint
    import inspect
    links=defaultdict(list);cache={}
    def source_ids(v):
        ids=set()
        if isinstance(v,dict):
            if "source" in v:
                k="obs."+str(v["source"])
                if k in METHODS:ids.add(k)
            for q in v.values():ids.update(source_ids(q))
        elif isinstance(v,list):
            for q in v:ids.update(source_ids(q))
        return ids
    def check_expression(v):
        if not isinstance(v,dict):return
        if "op" in v and v["op"] in METHODS:
            m=resolve(v["op"]);n=len(v.get("inputs",[])) if "inputs" in v else 1
            if m.function is not None:
                try:sig=inspect.signature(m.function)
                except (ValueError,TypeError):sig=None
                if sig is not None:sig.bind(*([None]*n),**v.get("params",{}))
        for k in ("input","inputs"):
            if k in v:
                for q in (v[k] if isinstance(v[k],list) else [v[k]]):check_expression(q)
    for r in rows:
        cmd=r["command"];cfg=resolve_config(r);ids=method_ids(cfg)|source_ids(cfg)
        if r["algorithm"]:
            for key in ("offline."+r["algorithm"],"cluster."+r["algorithm"],"offline."+r["algorithm"]+"_image"):
                if key in METHODS:ids.add(key)
        if cmd=="method-probe":ids.add(r["patch"]["method"])
        if cmd=="method-batch":ids.update(r["patch"]["methods"])
        if cmd=="detect":
            k="temporal."+cfg["detector"]["id"]
            if k in METHODS:ids.add(k)
        if cmd=="auxiliary-fixture":
            k="model."+r["patch"]["model"]
            if k in METHODS:ids.add(k)
        for id in ids:links[id].append(r["id"])
        missing=sorted(k for k in ids if availability(k)=="missing_dependency")
        if missing and cmd!="method-batch":
            r.update(preflight_status="unavailable",preflight_reason="Missing optional dependencies: "+", ".join(missing));continue
        if cmd not in ("train","offline","multiview-offline","latent","subspace","regime","particles","prepare","extract","detect") or r["stage"]=="auxiliary_inference":continue
        key=fingerprint([cmd,cfg,r["algorithm"],r["params"]])
        if key not in cache:
            try:
                if cmd=="detect":detector(cfg["detector"])
                elif cmd in ("regime","particles"):
                    validate(cfg["base"])
                    if cmd=="regime":
                        validate_views(cfg["window_views"],"window")
                        for v in cfg["window_views"]:check_expression(v["expression"])
                else:
                    validate(cfg)
                    for v in cfg.get("views",[]):check_expression(v["expression"])
                cache[key]=None
            except (ImportError,ModuleNotFoundError) as e:cache[key]=("unavailable",repr(e))
            except Exception as e:cache[key]=("rejected",repr(e))
        if cache[key]:r.update(preflight_status=cache[key][0],preflight_reason=cache[key][1])
    return [{**r,"linked_job_count":len(links[r["id"]]),"example_job_ids":links[r["id"]][:10]} for r in reg]

def summarize(root,rows):
    counts=Counter();stages=Counter();registry=read(root/"registry_inventory.json")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"job_ledger.csv.tmp").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["id","stage","command","status","gate","attempts","config","algorithm","dependencies","reason","output","canonical_job","evidence_tier","replication_group"])
        for r in rows:
            s=state(root,r);status=s["status"];counts[status]+=1;stages[(r["stage"],status)]+=1
            w.writerow([r["id"],r["stage"],r["command"],status,r["gate"],s.get("attempts",0),r["config"],r["algorithm"],
                        ";".join(r["deps"]),s.get("reason",r["note"]),s.get("run",""),r.get("canonical_job",""),r.get("evidence_tier",""),r.get("replication_group","")])
    os.replace(root/"job_ledger.csv.tmp",root/"job_ledger.csv")
    result={"total":len(rows),"counts":dict(counts),"by_stage":{a+"."+b:n for (a,b),n in stages.items()},
            "registry_identifiers":len(registry),"registry_ids_with_linked_jobs":sum(r.get("linked_job_count",0)>0 for r in registry),
            "typed_rejections":len(read(root/"typed_rejections.json")),
            "exact_reuse_entries":sum(bool(r.get("canonical_job")) for r in rows),
            "independent_launch_entries":sum(not r.get("canonical_job") and r["command"]!="blocked" for r in rows)}
    atomic_json(root/"progress.json",result);return result

def prepare_command(row,attempt,root,allow_download=False,device=None):
    cmd=row["command"];cfg=resolve_config(row);out=attempt/"runs"
    args=[sys.executable,str(ROOT/"run.py")]
    dep=[state(root,{"id":i,"command":""}) for i in row["deps"]]
    if cmd in ("calibrate","evaluate","lock","test-evaluate"):
        run=dep[0]["run"]
        args += ["evaluate" if cmd=="test-evaluate" else cmd,"--run",run]
        if cmd in ("evaluate","test-evaluate"):args+=["--split","test" if cmd=="test-evaluate" else "development"]
        return args,None
    if cmd=="method-probe":
        return args+["master-method-probe","--id",row["patch"]["method"],"--out",str(attempt/"method_result.json")],None
    if cmd in ("method-batch","diagnostic-suite"):
        p=attempt/"config.json";atomic_json(p,cfg)
        return args+[cmd,"--config",str(p),"--out",str(attempt/"summary_"+cmd+".json")],None
    if cmd in ("test","coverage","audit-protocols"):
        args += [cmd]
        if cmd=="audit-protocols":args+=["--out",str(attempt/"protocol_audit.json"),"--strict"]
        return args,None
    if cmd=="report":
        return args+["report","--group",str(root/"attempts"),"--out",str(attempt/"report")],None
    if cmd=="auxiliary-fixture":
        import numpy as np
        seed=cfg["seed"];model=cfg["model"]
        x=np.random.default_rng(seed+100000).normal(size=(256,8)).astype(np.float32)
        np.save(attempt/"independent_training.npy",x,allow_pickle=False)
        cfg={"model":{"id":model,"input_dim":8,"hidden":16,"latent":4},
             "training_matrix":str(attempt/"independent_training.npy"),
             "provenance":"Independent generated Gaussian matrix; seed="+str(seed+100000),
             "training":{"epochs":3,"batch_size":32,"seed":seed,"device":device or "cpu"},
             "output":str(attempt/"encoder.pt")}
        cmd="train-auxiliary"
    else:
        if row["stage"]=="auxiliary_inference":
            model=read(Path(dep[0]["attempt"])/"encoder.json")["model"];cfg["model"]=model
            # Independent frozen model sources only, never adaptive encoder state.
            if row.get("evidence_tier"):cfg.setdefault("cache",{})["source_bank"]=True
        def set_output(v):
            if isinstance(v,dict):
                if "data" in v and "model" in v:
                    v["output"]=str(out)
                    if device:v["device"]=device
                    if allow_download:
                        v["data"]["download"]=True
                        if v["model"]["id"]=="dinov2_vitb14_reg":v["model"]["allow_download"]=True
                for q in v.values():set_output(q)
            elif isinstance(v,list):
                for q in v:set_output(q)
        set_output(cfg);cfg["output"]=str(out)
        if cmd=="deep-image" and device:cfg["device"]=device
        # Existing CLI resolves nested configs from file paths.
        if isinstance(cfg.get("base"),dict):
            atomic_json(attempt/"base.json",cfg["base"]);cfg["base"]=str(attempt/"base.json")
        if cmd in ("hyperband","promote","parallel"):
            key="configs" if cmd=="parallel" else "rungs"
            expanded=[]
            for v in cfg[key]:
                v=read(ROOT/v) if isinstance(v,str) else v;set_output(v);expanded.append(v)
            cfg[key]=expanded
        if cmd=="plan-campaign":
            # Existing finite sample ledger: record, not recursively execute
            # duplicate jobs already enumerated by this master campaign.
            pass
    p=attempt/"config.json";atomic_json(p,cfg)
    args += [cmd,"--config",str(p)]
    if cmd=="plan-campaign":args+=["--out",str(attempt/"planned")]
    if cmd=="extract":args+=["--split",row["params"]["split"]]
    if row["algorithm"]:args+=["--algorithm",row["algorithm"]]
    if row["params"] and cmd!="extract":args+=["--params",json.dumps(row["params"])]
    if allow_download and cmd in ("train","deep-image","prepare","extract"):args+=["--allow-download"]
    return args,cfg

def execute(root,rows,max_jobs=None,stage=None,allow_real=False,allow_download=False,
            approvals=None,retry=False,device=None,omega=False,selected=None):
    approved=set(read(approvals).get("job_ids",[])) if approvals else set()
    known={r["id"] for r in rows}
    if not approved<=known:raise ValueError("Unknown approval IDs")
    # Single-writer lock. Explicit stale lock recovery is documented.
    fd=os.open(root/"writer.lock",os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    executed=0
    subprocess_jobs=0
    worker=None
    try:
        if omega:
            from .omega_campaign import Worker
            worker=Worker()
        for row in rows:
            if max_jobs is not None and executed>=max_jobs:break
            if stage and row["stage"]!=stage:continue
            if selected is not None and row["id"] not in selected:continue
            s=state(root,row);status=s["status"];id=row["id"];cmd=row["command"]
            if row.get("canonical_job"):continue
            if cmd=="blocked" or status=="completed" and cmd!="report" or status in ("failed","running","unavailable","rejected") and not retry:continue
            if row["gate"]=="real" and not allow_real:continue
            if row["gate"] in ("confirm","final") and (not allow_real or id not in approved):continue
            if row["gate"]=="confirm_synthetic" and id not in approved:continue
            if any(state(root,{"id":i,"command":""})["status"]!="completed" for i in row["deps"]):continue
            if cmd=="report":
                # Regenerate only when the set of completed nonreport jobs changes.
                signature=fingerprint([(r["id"],state(root,r).get("attempts",0)) for r in rows if r["command"]!="report" and state(root,r)["status"]=="completed"])
                if status=="completed" and s.get("input_signature")==signature:continue
            else:signature=None
            previous=s
            attempt=root/"attempts"/id/str(s.get("attempts",0)+1);attempt.mkdir(parents=True,exist_ok=False)
            s={"status":"running","attempts":s.get("attempts",0)+1,"attempt":str(attempt),"started":time.time()};save(root,row,s)
            try:
                args,cfg=prepare_command(row,attempt,root,allow_download,device)
                if cmd=="train" and retry and previous.get("attempt"):
                    candidates=[p.parent for p in Path(previous["attempt"]).joinpath("runs").rglob("checkpoint.json")
                                if (p.parent/"status.json").exists() and read(p.parent/"status.json")["state"]!="completed"]
                    if len(candidates)==1:
                        s["resumed_run"]=str(candidates[0]);args=[sys.executable,str(ROOT/"run.py"),"resume","--run",str(candidates[0])]
                s["args"]=args;save(root,row,s)
                with (attempt/"stdout.log").open("w") as stdout,(attempt/"stderr.log").open("w") as stderr:
                    if worker is not None and worker.eligible(row,cfg,device):
                        s["execution_backend"]="omega_persistent_cpu"
                        worker.run(row,cfg,stdout,stderr)
                        returncode=0
                    else:
                        env={**os.environ,"ENGRAM_OMEGA":"1"} if omega else None
                        subprocess_jobs+=1
                        returncode=subprocess.run(args,cwd=ROOT,stdout=stdout,stderr=stderr,check=False,env=env).returncode
                s["returncode"]=returncode
                if returncode:raise RuntimeError("Child command exited "+str(returncode))
                if cmd=="method-probe":
                    result=read(attempt/"method_result.json")
                    if result["status"]!="completed":
                        s["status"]=result["status"];s["reason"]=result.get("reason","");s["ended"]=time.time();save(root,row,s);executed+=1
                        print(id,row["stage"],s["status"],flush=True);continue
                if cmd=="train":
                    scan=Path(s["resumed_run"]) if "resumed_run" in s else attempt/"runs"
                    dirs=[p.parent for p in scan.rglob("checkpoint.json")
                          if (p.parent/"status.json").exists() and read(p.parent/"status.json")["state"]=="completed"]
                    if len(dirs)!=1:raise ValueError("Expected exactly one completed training checkpoint")
                    s["run"]=str(dirs[0])
                    if not all((dirs[0]/p).is_file() for p in ("summary.json","calibration/mapping.json","calibration/manifest.json")):
                        raise ValueError("Integrated frozen calibration/development artifacts missing")
                elif cmd in ("calibrate","evaluate","lock","test-evaluate"):s["run"]=state(root,{"id":row["deps"][0],"command":""})["run"]
                if cmd=="report":
                    aggregate_results(root,rows,attempt/"report")
                    s["input_signature"]=signature
                s["artifacts"]=[str(p.relative_to(attempt)) for p in sorted(attempt.rglob("*.json"))]
                s["status"]="completed"
            except Exception as e:s["status"]="failed";s["reason"]=repr(e)
            s["ended"]=time.time();save(root,row,s);executed+=1
            print(id,row["stage"],s["status"],flush=True)
        if worker is not None:
            metrics={**worker.metrics(),"subprocess_jobs":subprocess_jobs,"attempted_rows":executed}
            atomic_json(root/"omega_runtime.json",metrics)
            atomic_json(root/"omega_invocations"/(str(time.time_ns())+".json"),metrics)
        return summarize(root,rows)
    finally:(root/"writer.lock").unlink(missing_ok=True)

def main(args):
    root=Path(args.ledger or ("runs/master_omega" if args.suite=="omega" else "runs/master_ultra")).resolve()
    rows=initialize(root,not args.static_only,args.suite)
    selected=None
    if getattr(args,"bundle",None):
        if args.suite!="omega" or args.action!="run" or args.stage:raise ValueError("--bundle requires Omega run and no --stage")
        from .omega_campaign import bundle_selection
        selected=bundle_selection(rows,args.bundle)
    if args.action=="run":
        if args.max_jobs is not None and args.max_jobs<1:raise ValueError("Positive max jobs required")
        result=execute(root,rows,args.max_jobs,args.stage,args.allow_real,args.allow_download,args.approvals,args.retry,args.device,omega=args.suite=="omega",selected=selected)
    elif args.action=="evidence-plan":
        if args.suite!="omega" or not args.selection:raise ValueError("Omega evidence-plan needs --selection reviewed requirements JSON")
        from .omega_evidence import plan
        result=plan(root,rows,read(args.selection))
    elif args.action=="replication-plan":
        from .ultra_campaign import replication_proposal
        result=replication_proposal(root,rows)
    elif args.action=="replicate":
        from .ultra_campaign import replicate
        if not args.selection or not args.followup_ledger:raise ValueError("Provide --selection and --followup-ledger")
        result=replicate(root,rows,args.followup_ledger,args.selection)
    elif args.action=="propose":
        from .focused_promotion import propose
        result=propose(root,rows,root/"promotion_candidates.json")
    elif args.action=="promote":
        from .focused_promotion import followup
        if not args.selection or not args.followup_ledger:raise ValueError("Provide --selection and --followup-ledger")
        result=followup(root,rows,args.followup_ledger,args.selection,args.fidelity)
    elif args.action=="report":
        result=aggregate_results(root,rows,root/"reports",include_final=args.include_final_results)
    else:result=summarize(root,rows)
    if args.suite=="omega":
        from .omega_campaign import bundle_status
        bundle_status(root,rows)
    print(json.dumps(result,indent=2))
    return int(args.action=="run" and result["counts"].get("failed",0)>0)

def parser(p):
    p.add_argument("--ledger")
    p.add_argument("--suite",choices=["omega","ultra","focused","exhaustive","replication","followup"],default="ultra")
    p.add_argument("--action",choices=["plan","run","status","report","propose","promote","replication-plan","replicate","evidence-plan"],default="plan")
    p.add_argument("--selection");p.add_argument("--followup-ledger");p.add_argument("--fidelity",choices=["intermediate","full"],default="full")
    p.add_argument("--include-final-results",action="store_true",help="Explicitly include already completed locked final evaluations in separate report file")
    p.add_argument("--static-only",action="store_true",help="Omit generated typed views; use a separate ledger")
    p.add_argument("--max-jobs",type=int);p.add_argument("--stage")
    p.add_argument("--bundle",action="append",help="Omega runtime bundle ID; repeat to select multiple bundles with dependency closure")
    p.add_argument("--allow-real",action="store_true");p.add_argument("--allow-download",action="store_true")
    p.add_argument("--approvals",help="JSON with explicitly approved confirm/final job IDs")
    p.add_argument("--retry",action="store_true");p.add_argument("--device")
