"""Evidence-driven follow-up on complete matched seed groups.

Never opens final-test outputs. Screening statistics are label-free common-target
errors, coverage, memory and latency. A human approves the selected candidate
IDs and resulting run IDs; Pareto tradeoffs are retained rather than collapsed
into a single accuracy rank.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np
from .utils import atomic_json,fingerprint
from .selection import nondominated
from .provenance import code_identity
import json

def read(p):return json.loads(Path(p).read_text())

OBJECTIVES=["relative_mse","uncovered","state_bytes","latency"]
TASK_OBJECTIVES={"retention":["forgetting"],"recurrence":["nonreuse"],"discovery":["discovery_uncovered","novelty_miss"],"local_modes":["local_mode_error","local_mode_uncovered"]}

def task_metrics(s):
    # Evaluator-only labels are secondary diagnostics, not default selection.
    out={};r=s.get("retention_evaluator_only",{})
    if r.get("refit_forgetting") is not None:out["forgetting"]=r["refit_forgetting"]
    d=s.get("stream_discovery_evaluator_only",{});r=d.get("recurrence",{}).get("reuse_fraction")
    if r is not None:out["nonreuse"]=1-r
    r=d.get("birth_linked_class_discovery",{}).get("coverage")
    if r is not None:out["discovery_uncovered"]=1-r
    r=d.get("semantic_first_arrival_novelty_proxy",{}).get("recall")
    if r is not None:out["novelty_miss"]=1-r
    phases=s.get("event_complete_evaluator_only",{}).get("phases",[])
    vals=[p["local_mode_ari"] for p in phases if p["local_mode_ari"] is not None]
    if vals:out["local_mode_error"]=1-float(np.mean(vals))
    if phases:out["local_mode_uncovered"]=1-float(np.mean([p["prediction_coverage"] for p in phases]))
    return out
REFERENCE=("dp_means","hybrid","dp_gmm","dp_vmf","online_kmeans","view_medoid")

def candidates(root,rows):
    root=Path(root);groups=defaultdict(dict)
    for r in rows:
        if r["command"]!="train" or r.get("stage")=="auxiliary_inference" or r.get("deps") or r.get("canonical_job"):continue
        p=root/"state"/(r["id"]+".json")
        if not p.exists():continue
        state=read(p)
        if state["status"]!="completed" or not state.get("run"):continue
        run=Path(state["run"]);cfg=read(run/"config.json");s=read(run/"summary.json");mf=read(run/"manifest.json")
        if cfg["model"]["id"] not in ("identity","dinov2_vitb14_reg"):continue
        q=s.get("label_free_selection")
        if not q:continue
        values={"relative_mse":q.get("relative_mse"),"uncovered":1-q["coverage"],"state_bytes":s.get("state_bytes_estimate"),"latency":s.get("learner_latency_s",s.get("stream_latency_s"))}
        if not all(v is not None and np.isfinite(v) for v in values.values()):continue
        variant=deepcopy(cfg);seed=variant.pop("seed");variant.pop("output",None);variant.pop("name",None)
        key=fingerprint(variant)
        match=fingerprint([mf["data_hash"],mf["split_hashes"],q["target"],cfg.get("device","cpu"),"learner_latency" if "learner_latency_s" in s else "legacy_stream_latency"])
        groups[key][seed]={"id":r["id"],"config":cfg,"match":match,"values":values,"hypotheses":r.get("hypotheses",[]),
                           "run":str(run),"summary_hash":fingerprint(s),"task_metrics":task_metrics(s),
                           "extraction_seconds":s.get("extraction_latency_s"),"bank":s.get("observation_bank")}
    result=[]
    for key,seeds in groups.items():
        # Only complete paired triples or five-run confirmatory groups.
        target=next((s for s in ((42,43,44),(51,52,53),(101,102,103,104,105)) if set(s)<=set(seeds)),None)
        if target is None:continue
        ss=[seeds[k] for k in target];cfg=ss[0]["config"];match=fingerprint([(k,s["match"]) for k,s in zip(target,ss)])
        task_keys=set.intersection(*(set(s["task_metrics"]) for s in ss))
        task_means={k:float(np.mean([s["task_metrics"][k] for s in ss])) for k in sorted(task_keys)}
        result.append({"candidate":key,"comparison":match,"mode":cfg["cluster"]["mode"],"dataset":cfg["data"]["dataset"],
                       "stream":cfg["stream"]["kind"],"seed_count":len(target),"screening_ids":[s["id"] for s in ss],
                       "evidence":[{"run":s["run"],"summary_hash":s["summary_hash"]} for s in ss],
                       "hypotheses":sorted({h for s in ss for h in s["hypotheses"]}),"config":cfg,
                       "task_metrics_evaluator_only":task_means,"extraction_seconds_by_seed":[s["extraction_seconds"] for s in ss],
                       "observation_bank_by_seed":[s["bank"] for s in ss],
                       **{k:float(np.mean([s["values"][k] for s in ss])) for k in OBJECTIVES}})
    by=defaultdict(list)
    for r in result:by[r["comparison"]].append(r)
    front=[]
    for group in by.values():
        # No comparing different streams, splits, or targets. A singleton is
        # explicitly not comparative evidence.
        pf={r["candidate"] for r in nondominated(group,OBJECTIVES)}
        for r in group:r["pareto"]=r["candidate"] in pf;r["matched_candidates"]=len(group);r["task_fronts_evaluator_only"]={}
        for task,keys in TASK_OBJECTIVES.items():
            available=[{"candidate":r["candidate"],**r["task_metrics_evaluator_only"]} for r in group if all(k in r["task_metrics_evaluator_only"] for k in keys)]
            if len(available)<2:continue
            best={r["candidate"] for r in nondominated(available,keys)}
            for r in group:
                if any(q["candidate"]==r["candidate"] for q in available):r["task_fronts_evaluator_only"][task]=r["candidate"] in best
        front.extend(group)
    return sorted(front,key=lambda r:(r["comparison"],not r["pareto"],r["relative_mse"],r["candidate"]))

def propose(root,rows,out):
    c=candidates(root,rows)
    result={"code_hash":code_identity(),"objectives":OBJECTIVES,"candidates":c,
            "task_objectives_evaluator_only":TASK_OBJECTIVES,
            "note":"Only complete matched seed groups; select Pareto candidates and required controls together. Primary latency is learner-only where measured. Extraction/cache costs reported separately. Evaluator-only task fronts are secondary label-informed diagnostics; no test labels/results read."}
    atomic_json(out,result);return {"candidate_groups":len(c),"pareto_candidates":sum(r["pareto"] for r in c),"proposal":str(out)}

def followup(root,rows,dest,selection,fidelity="full"):
    from .experiments import validate
    from .master_campaign import preflight_rows,validate_jobs
    from .registry import rows as registry_rows
    root=Path(root);dest=Path(dest).resolve()
    if (dest/"manifest.json").exists():raise FileExistsError("Follow-up ledger already exists")
    sel=read(selection);ids=sel["candidates"]
    if not isinstance(ids,list) or not ids or len(ids)>24 or len(set(ids))!=len(ids):raise ValueError("Select 1–24 distinct candidate hashes")
    allc={r["candidate"]:r for r in candidates(root,rows)}
    if not set(ids)<=set(allc):raise ValueError("Selection must identify currently completed seed groups")
    chosen=[allc[k] for k in ids]
    for c in chosen:
        peers=[r for r in chosen if r["comparison"]==c["comparison"]]
        if len(peers)<2 or not any(p["mode"] in REFERENCE for p in peers):
            raise ValueError("Each selected comparison group needs at least two candidates including a reference control")
    seeds=(51,52,53) if fidelity=="intermediate" else (101,102,103,104,105)
    jobs=[]
    for c in chosen:
        for seed in seeds:
            cfg=deepcopy(c["config"]);cfg["seed"]=seed
            cfg["name"]="followup_"+c["candidate"][:12];cfg.pop("output",None)
            p=cfg["data"];dataset=p["dataset"]
            # Distinct synthetic data by independent seed; real partitions may
            # overlap prior training data, and are not new independent datasets.
            if dataset=="synthetic":
                n=2000 if fidelity=="intermediate" else 6000
                p.update(n=n,stream_n=2*n//3,development_n=(n-2*n//3)//2)
                p["calibration_n"]=n-p["stream_n"]-p["development_n"]
            elif dataset=="core50":
                p.update(stream_n=5000 if fidelity=="intermediate" else 12000,development_n=1000 if fidelity=="intermediate" else 2000,calibration_n=1000 if fidelity=="intermediate" else 2000)
            else:p.update(stream_n=15000 if fidelity=="intermediate" else 40000,development_n=2500 if fidelity=="intermediate" else 5000,calibration_n=2500 if fidelity=="intermediate" else 5000)
            p["partition_seed"]=seed+1000
            cfg["stream"]["checkpoint_every"]=max(100,p["stream_n"]//8)
            cfg.setdefault("eval",{}).update(label_free_selection=True,checkpoint_probes=True,extended_metrics=True)
            validate(cfg)
            id=f"P{len(jobs)+1:05d}";gate="confirm_synthetic" if dataset=="synthetic" else "confirm"
            jobs.append({"id":id,"stage":"followup_"+fidelity,"command":"train","config":"","inline_config":cfg,"patch":{},"params":{},"algorithm":"",
                         "gate":gate,"deps":[],"note":"Independent-seed follow-up; real data can overlap screening data.","hypotheses":sorted(set(c["hypotheses"])|{"H15"}),"candidate":c["candidate"]})
            if fidelity=="full" and dataset!="synthetic":
                lid=id+"L"
                jobs.append({"id":lid,"stage":"final","command":"lock","config":"","patch":{},"params":{},"algorithm":"","gate":"final","deps":[id],"note":"Explicit lock approval only after selection; historical CIFAR test exposure remains a limitation.","hypotheses":["H15"]})
                jobs.append({"id":id+"T","stage":"final","command":"test-evaluate","config":"","patch":{},"params":{},"algorithm":"","gate":"final","deps":[id,lid],"note":"Separately approved locked inference; previously inspected CIFAR test is exploratory, not a fresh holdout.","hypotheses":["H15"]})
    validate_jobs(jobs);reg=preflight_rows(jobs,registry_rows())
    dest.mkdir(parents=True,exist_ok=True)
    atomic_json(dest/"jobs.json",jobs);atomic_json(dest/"registry_inventory.json",reg);atomic_json(dest/"typed_rejections.json",[])
    receipt={"source":str(root),"source_jobs_hash":fingerprint(rows),"selection":sel,"selected_evidence":chosen,
             "fidelity":fidelity,"seeds":list(seeds),"note":"No automatic final-test approval. Follow-up groups retain common data/stream, but real data may overlap screening."}
    atomic_json(dest/"selection_receipt.json",receipt)
    atomic_json(dest/"manifest.json",{"schema":2,"suite":"followup","code_hash":code_identity(),"jobs_hash":fingerprint(jobs),"receipt_hash":fingerprint(receipt)})
    return {"jobs":len(jobs),"training_runs":len(chosen)*len(seeds),"ledger":str(dest),"note":"Explicit approval file required to launch follow-up and final jobs."}
