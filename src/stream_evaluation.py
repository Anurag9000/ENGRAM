"""Evaluator-only stream discovery and lineage metrics.

Births are not semantic class IDs. A semantic first-discovery proxy is
reported separately from redundancy and identity reuse. No metric is fed
back to the learner. Prequential novelty is compared to class-first arrival
only as a declared semantic proxy, not a general mode-discovery truth.
"""
from collections import defaultdict
import json
import numpy as np

def ratio(a,b):return float(a/b) if b else None

def evaluate_stream(events,truth,final_ids,recurrence_gap=50):
    if not isinstance(recurrence_gap,int) or recurrence_gap<1:raise ValueError("Positive recurrence gap")
    if not events:raise ValueError("Empty stream")
    truth=np.asarray(truth);first={};last={};first_birth={};known=defaultdict(set)
    descendants={};birth_ids=set();births=0;recurrences=0;reused=0;tp=0;fp=0;fn=0
    merges=splits=retirements=reactivations=lost_support=0
    for t,e in enumerate(events):
        if e["t"]!=t:raise ValueError("Noncontiguous event trace")
        y=int(truth[e["sample_id"]]);novel=y not in first
        if novel:first[y]=t
        alarm=bool(e["new"]);tp+=int(novel and alarm);fp+=int(not novel and alarm);fn+=int(novel and not alarm)
        if y in last and t-last[y]>=recurrence_gap:
            recurrences+=1
            if e["prediction"] is not None and any(e["prediction"] in descendants.get(k,{k}) for k in known[y]):
                reused+=1
        last[y]=t
        d=e.get("structural_detail",{})
        if isinstance(d,str):d=json.loads(d)
        # Births may be remapped by structural events at this same time.
        if e["event"]=="birth":
            births+=1;first_birth.setdefault(y,t)
            k=e["assigned"]
            if k is not None:birth_ids.add(k);descendants.setdefault(k,{k})
        if e["event"]=="reactivate":reactivations+=1
        transformations=[]
        if d.get("merge"):
            m=d["merge"];merges+=1;transformations.append(([m["retired"]],[m["survivor"]]))
        if d.get("split"):
            s=d["split"];splits+=1;lost_support+=int(s.get("unrepresented_parent_support",0))
            transformations.append((s["parents"],s["children"]))
        if d.get("retire"):
            r=d["retire"];retirements+=1;lost_support+=int(r.get("lost_support",0))
            transformations.append((r["parents"],[]))
        for parents,children in transformations:
            parents=set(parents);children=set(children)
            for k,ds in descendants.items():
                if ds&parents:descendants[k]=(ds-parents)|children
            for k in parents:
                if k not in descendants:descendants[k]=children.copy()
        if e["assigned"] is not None:
            k=e["assigned"];known[y].add(k);descendants.setdefault(k,{k})
    final=set(final_ids)
    delays=[first_birth[c]-t for c,t in first.items() if c in first_birth]
    survived=sum(bool(descendants.get(k,{k})&final) for k in birth_ids)
    return {"semantic_first_arrival_novelty_proxy":{"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
                "true_positive":tp,"false_positive":fp,"false_negative":fn},
            "birth_linked_class_discovery":{"classes_seen":len(first),"classes_with_birth":len(first_birth),
                "coverage":ratio(len(first_birth),len(first)),"mean_delay":float(np.mean(delays)) if delays else None,
                "per_class_delay":{str(c):first_birth[c]-t if c in first_birth else None for c,t in first.items()},
                "births":births,"additional_births_after_first_class_birth":births-len(first_birth)},
            "recurrence":{"gap":recurrence_gap,"events":recurrences,"preupdate_lineage_reuse":reused,
                "reuse_fraction":ratio(reused,recurrences),"reactivations":reactivations},
            "lineage":{"birth_assigned_ids":len(birth_ids),"surviving_lineages":survived,
                "survival_fraction":ratio(survived,len(birth_ids)),"merges":merges,"splits":splits,"retirements":retirements,
                "reported_unrepresented_or_retired_support":lost_support},
            "note":"Semantic class-first proxies, not truth for local mode births. Lineage covers explicit view-Engram merge/split/retire events only; other learner events may lack lineage."}
