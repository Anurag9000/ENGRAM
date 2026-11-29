"""Consolidate completed campaign outputs without mixing evaluation protocols."""
import csv,json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from .utils import atomic_json,fingerprint
from .paired_report import paired_difference

def read(p):return json.loads(Path(p).read_text())
def write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def flatten(x,prefix=""):
    out={}
    if isinstance(x,dict):
        for k,v in x.items():out.update(flatten(v,prefix+"."+k if prefix else k))
    elif x is None or isinstance(x,(int,float,str,bool)):out[prefix]=x
    return out

def aggregate_results(root,rows,out,include_final=False):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    index=[];metrics=[];final=[];groups=defaultdict(dict);selection=[];failures=[]
    for row in rows:
        state=root/"state"/(row["id"]+".json")
        if not state.exists():continue
        s=read(state);cmd=row["command"]
        if s["status"]!="completed":
            failures.append({"id":row["id"],"stage":row["stage"],"status":s["status"],"reason":s.get("reason","")});continue
        if cmd=="report" or row.get("canonical_job"):continue
        attempt=Path(s["attempt"]);run=Path(s["run"]) if s.get("run") else None
        candidates=[]
        if cmd=="train" and run:candidates=[run/"summary.json"]
        elif cmd=="evaluate" and run:candidates=[run/"development_evaluation.json"]
        elif cmd=="calibrate" and run:candidates=[run/"calibration"/"manifest.json"]
        elif cmd=="test-evaluate":
            if include_final and run and (run/"final_test.json").exists():
                final.append({"id":row["id"],"run":str(run),"result":read(run/"final_test.json")})
            continue
        elif cmd=="method-probe":candidates=[attempt/"method_result.json"]
        elif cmd in ("method-batch","diagnostic-suite"):candidates=[attempt/("summary_"+cmd+".json")]
        elif cmd=="regime":candidates=sorted((attempt/"runs").rglob("regime_summary.json"))
        else:
            candidates=sorted((attempt/"runs").rglob("summary*.json"))
            candidates+=sorted((attempt/"runs").rglob("history.json"))
            if cmd=="auxiliary-fixture":candidates+=[attempt/"encoder.json"]
        index.append({"id":row["id"],"stage":row["stage"],"command":cmd,"attempt":str(attempt),
                      "run":str(run) if run else None,"result_files":[str(p) for p in candidates if p.exists()],
                      "seconds":s.get("ended",0)-s.get("started",0)})
        for p in candidates:
            if not p.exists():continue
            d=read(p);flat=flatten(d)
            metrics.append({"job_id":row["id"],"stage":row["stage"],"command":cmd,"source":str(p),**flat})
            if cmd=="train" and run and (run/"manifest.json").exists():
                cfg=read(run/"config.json");mf=read(run/"manifest.json")
                if "label_free_selection" in d:
                    q=d["label_free_selection"]
                    selection.append({"job_id":row["id"],"data_hash":mf["data_hash"],"split_hash":fingerprint(mf["split_hashes"]),
                      "model_hash":mf["model_hash"],"relative_mse":q.get("relative_mse"),"coverage":q.get("coverage"),
                      "state_bytes":d.get("state_bytes_estimate"),"latency":d.get("learner_latency_s",d.get("stream_latency_s")),
                      "extraction_latency":d.get("extraction_latency_s"),"cache_hits":d.get("observation_bank",{}).get("hits")})
                if "development.semantic.accuracy" in flat:
                    # Comparisons require the same data/splits/model within each seed.
                    seed=cfg["seed"];study=fingerprint([cfg["data"],cfg["stream"],cfg["model"],cfg["transforms"],cfg.get("views")])
                    variant=fingerprint(cfg["cluster"]);match=fingerprint([seed,mf["data_hash"],mf["split_hashes"],mf["model_hash"]])
                    groups[(study,variant)].setdefault(match,flat["development.semantic.accuracy"])
    paired=[];by_study=defaultdict(list)
    for (study,variant),values in groups.items():by_study[study].append((variant,values))
    for study,variants in by_study.items():
        # All matched pair contrasts within a declared configuration family.
        for i,(a,aa) in enumerate(variants):
            for b,bb in variants[i+1:]:
                if set(aa)==set(bb) and len(aa)>=2:
                    keys=sorted(aa)
                    paired.append({"study":study,"variant_a":a,"variant_b":b,
                                   **paired_difference([aa[k] for k in keys],[bb[k] for k in keys])})
    atomic_json(out/"result_index.json",index);write(out/"metrics.csv",metrics);write(out/"selection_development.csv",selection)
    atomic_json(out/"paired_development.json",paired);write(out/"failures.csv",failures)
    if include_final:atomic_json(out/"locked_final_results.json",final)
    result={"completed_job_index_rows":len(index),"result_records":len(metrics),"paired_development_contrasts":len(paired),
            "label_free_selection_rows":len(selection),"failure_records":len(failures),
            "locked_final_records":len(final) if include_final else None,
            "note":"Protocol-separated result index. Final results excluded unless explicitly requested; no automatic promotion from final labels."}
    evidence=defaultdict(list)
    for r in rows:
        p=root/"state"/(r["id"]+".json")
        from .master_campaign import state as job_state
        state=job_state(root,r)
        for h in r.get("hypotheses",[]):evidence[h].append({"job":r["id"],"status":state["status"],"stage":r["stage"],"run":state.get("run"),"evidence_tier":r.get("evidence_tier"),"canonical_job":r.get("canonical_job")})
    atomic_json(out/"evidence_ledger.json",{"hypotheses":dict(evidence),"note":"Execution status and evidence pointers only; completion does not prove a scientific hypothesis."})
    atomic_json(out/"campaign_summary.json",result);return result
