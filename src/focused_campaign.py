"""Hypothesis traceability and batched numerical method execution."""
from collections import Counter
from pathlib import Path
import json
from .utils import atomic_json
from .campaign_probe import run_probe

def write_coverage(root,rows,inventory):
    path=Path(__file__).resolve().parents[1]/"campaign"/"HYPOTHESES.json"
    hypotheses=json.loads(path.read_text())
    known={r["id"] for r in hypotheses};links={k:[] for k in known}
    for r in rows:
        for h in r.get("hypotheses",[]):
            if h not in known:raise ValueError("Unknown hypothesis "+h)
            if r["command"]!="blocked":links[h].append(r["id"])
    if any(not ids for ids in links.values()):raise ValueError("Uncovered research hypothesis")
    atomic_json(Path(root)/"hypothesis_ledger.json",[{**h,"job_ids":links[h["id"]]} for h in hypotheses])
    atomic_json(Path(root)/"method_coverage.json",{"registry_ids":len(inventory),"fixture_supported":sum(r["fixture_job"] is not None for r in inventory),
        "unmapped_fixture_ids":[r["id"] for r in inventory if r["fixture_job"] is None],
        "note":"Unmapped fixtures require specialized tests; no method removed. Scientific coverage is distinct from numeric verification."})

def method_batch(cfg,out):
    p=Path(out);records=[]
    for id in cfg["methods"]:
        records.append(run_probe(id,p.parent/"methods"/(id+".json")))
    result={"methods":len(records),"counts":dict(Counter(r["status"] for r in records)),"results":records}
    atomic_json(p,result);return result
