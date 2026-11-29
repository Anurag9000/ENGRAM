"""Deferred paired-seed replication, with immutable source evidence."""
import json
from collections import defaultdict
from pathlib import Path
from .utils import atomic_json,fingerprint
from .provenance import code_identity
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def deferred():
    return [json.loads(l) for l in (ROOT/"campaign"/"ULTRA_DEFERRED.jsonl").read_text().splitlines() if l.strip()]
def write_deferred(root,rows):
    d=deferred();ids={r["id"] for r in rows}
    if ids&{r["id"] for r in d}:raise ValueError("Overlapping immediate/deferred rows")
    known=ids|{r["id"] for r in d}
    if any(not set(r["deps"])<=known for r in d):raise ValueError("Missing deferred dependency")
    groups={r.get("replication_group") for r in rows}
    if any(r["replication_group"] not in groups for r in d):raise ValueError("Deferred group without initial screen")
    atomic_json(root/"deferred_jobs.json",d)

def replication_proposal(root,rows):
    from .master_campaign import state
    root=Path(root);d=deferred();by=defaultdict(list)
    for r in d:by[r["replication_group"]].append(r["id"])
    result=[]
    for r in rows:
        g=r.get("replication_group")
        if g not in by:continue
        s=state(root,r);evidence={}
        if s["status"]=="completed" and s.get("run"):
            summary=read(Path(s["run"])/"summary.json")
            for key in ("label_free_selection","stream_discovery_evaluator_only","event_complete_evaluator_only","state_bytes_estimate","stream_latency_s"):
                if key in summary:evidence[key]=summary[key]
        result.append({"group":g,"initial_job":r["id"],"stage":r["stage"],"status":s["status"],"hypotheses":r.get("hypotheses",[]),
                       "deferred_ids":by[g],"development_evidence":evidence,
                       "decision":"eligible_for_review" if s["status"]=="completed" else "resolve_initial_feasibility"})
    atomic_json(root/"replication_candidates.json",{"groups":result,"note":"One seed is feasibility only. Select matched controls, promising and theoretically distinct mechanisms, unresolved objectives and weak-view synergy; no automatic pruning or final-test data."})
    return {"groups":len(result),"eligible":sum(r["status"]=="completed" for r in result),"deferred_jobs":len(d)}

def replicate(root,rows,dest,selection):
    from .master_campaign import validate_jobs,preflight_rows,state
    from .registry import rows as registry_rows
    root=Path(root);dest=Path(dest).resolve()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError("Replication destination must be empty")
    chosen=read(selection)["groups"]
    if not isinstance(chosen,list) or not chosen or len(set(chosen))!=len(chosen):raise ValueError("Distinct group IDs required")
    d=deferred();initial={r["id"]:r for r in rows};allrows={**initial,**{r["id"]:r for r in d}}
    initial_groups={r.get("replication_group") for r in rows if state(root,r)["status"]=="completed"}
    valid={r["replication_group"] for r in d}&initial_groups
    if not set(chosen)<=valid:raise ValueError("Groups must have completed initial feasibility")
    # Carry completed initial jobs as evidence, and only launch chosen replicas
    # plus their dependency closure. A separate ledger avoids mutating source.
    want={r["id"] for r in d if r["replication_group"] in chosen}
    want.update(r["id"] for r in rows if r.get("replication_group") in chosen)
    # Carry all completed reference runs so matching controls are available.
    want.update(r["id"] for r in rows if r["command"]!="report" and state(root,r)["status"]=="completed")
    result=[];added=set()
    def visit(id):
        if id in added:return
        r=allrows[id]
        for dep in r["deps"]:visit(dep)
        added.add(id);result.append(dict(r))
    for id in sorted(want):visit(id)
    validate_jobs(result);reg=preflight_rows(result,registry_rows())
    dest.mkdir(parents=True,exist_ok=True);carried=[]
    for r in result:
        if r["id"] in initial and state(root,r)["status"]=="completed":
            s=state(root,r);atomic_json(dest/"state"/(r["id"]+".json"),s);carried.append(r["id"])
    receipt={"source":str(root),"source_jobs_hash":fingerprint(rows),"selected_groups":chosen,"carried_completed":carried,
             "note":"Selected deferred replicas plus dependency closure. Existing completed states reference immutable source artifacts."}
    atomic_json(dest/"jobs.json",result);atomic_json(dest/"registry_inventory.json",reg);atomic_json(dest/"typed_rejections.json",[])
    atomic_json(dest/"selection_receipt.json",receipt)
    atomic_json(dest/"manifest.json",{"schema":2,"suite":"replication","code_hash":code_identity(),"jobs_hash":fingerprint(result),"receipt_hash":fingerprint(receipt)})
    return {"jobs":len(result),"carried":len(carried),"new_jobs":len(result)-len(carried),"ledger":str(dest)}
