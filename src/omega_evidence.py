"""Costed, dependency-closed evidence planning. Never launches or drops jobs."""
import math
from pathlib import Path
from .utils import atomic_json,fingerprint
from .omega_campaign import dependency_closure

HYPOTHESES={"H%02d"%i for i in range(1,17)}

def solve(rows,spec,completed=(),unavailable=()):
    """Minimize additional supplied cost for reviewed sufficient alternatives.

    Every alternative is a set of jointly required original scientific IDs,
    e.g. a treatment plus all matched control/replicate IDs. Distinct
    requirements may share evidence. The reviewer, not hypothesis tags,
    determines sufficiency. No implicit equivalence, significance or stopping.
    """
    by={r["id"]:r for r in rows}
    if len(by)!=len(rows):raise ValueError("Duplicate science ID")
    completed=set(completed)
    unavailable=set(unavailable)|{i for i,r in by.items() if r["command"]=="blocked" or r["gate"]=="final"}
    costs=spec.get("costs",{})
    requirements=spec.get("requirements",[])
    if not isinstance(requirements,list) or not requirements:raise ValueError("Review requirements must be explicit")
    ids=[q["id"] for q in requirements]
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate evidence requirement")
    covered={q["hypothesis"] for q in requirements}
    if covered!=HYPOTHESES:raise ValueError("Explicit evidence requirements needed for all sixteen hypotheses")
    if not isinstance(spec.get("review_note"),str) or not spec["review_note"].strip():raise ValueError("Document evidence sufficiency, controls and replication decisions in review_note")
    def closure(jobs):
        return frozenset(dependency_closure(rows,jobs))
    def cost(jobs):
        total=0.
        # A canonical alias costs no new execution; its source is in closure.
        for i in jobs-completed:
            if by[i].get("canonical_job"):continue
            v=costs.get(i)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:
                raise ValueError("Explicit positive cost needed for "+i)
            total+=v
        return total
    mandatory=closure(spec.get("mandatory",[]))
    if mandatory&unavailable:raise ValueError("Mandatory evidence unavailable: "+str(sorted(mandatory&unavailable)))
    cost(mandatory)
    groups=[]
    for q in requirements:
        choices=q.get("alternatives",[])
        if not isinstance(choices,list) or not choices:raise ValueError("Missing alternatives for "+q["id"])
        valid=[]
        for choice in choices:
            if not isinstance(choice,list) or not choice or len(set(choice))!=len(choice):raise ValueError("Alternative must contain distinct evidence IDs")
            c=closure(choice)
            if c&unavailable:continue
            cost(c)
            if c not in valid:valid.append(c)
        if not valid:raise ValueError("Unresolved evidence requirement: "+q["id"])
        groups.append((q["id"],valid))
    groups.sort(key=lambda g:(len(g[1]),g[0]))
    # Start with a deterministic feasible upper bound. A bounded branch and
    # bound search improves it; an exhausted node budget is never called optimal.
    best=mandatory
    for _,choices in groups:
        if not any(c<=best for c in choices):
            best=best|min(choices,key=lambda c:(cost(best|c),sorted(c)))
    best_cost=cost(best)
    max_nodes=spec.get("max_nodes",10000)
    if not isinstance(max_nodes,int) or not 1<=max_nodes<=1000000:raise ValueError("Invalid max_nodes")
    nodes=0
    truncated=False
    def search(current):
        nonlocal best,best_cost,nodes,truncated
        if nodes>=max_nodes:
            truncated=True
            return
        nodes+=1
        c=cost(current)
        if c>=best_cost:return
        remaining=[(i,a) for i,a in groups if not any(x<=current for x in a)]
        if not remaining:
            best,best_cost=current,c
            return
        _,choices=remaining[0]
        for alternative in sorted(choices,key=lambda a:(cost(current|a),sorted(a))):
            search(current|alternative)
            if truncated:return
    search(mandatory)
    return {"selected_ids":sorted(best),"additional_ids":sorted(best-completed),
            "additional_cost":best_cost,"nodes":nodes,"optimal_within_reviewed_spec":not truncated,
            "requirements":[{"id":i,"satisfied_by":sorted(min((a for a in aa if a<=best),key=lambda a:(len(a),sorted(a))))} for i,aa in groups],
            "unselected_ids":sorted(set(by)-best),
            "note":"Proposal only. No research family or ledger row deleted. Optimality is limited to reviewed alternatives and supplied costs, not scientific sufficiency."}

def plan(root,rows,spec):
    from .master_campaign import state
    from .ultra_campaign import deferred
    root=Path(root)
    allrows=rows+deferred()
    statuses={r["id"]:state(root,r)["status"] for r in allrows}
    completed={i for i,s in statuses.items() if s=="completed"}
    unavailable={i for i,s in statuses.items() if s in ("blocked","unavailable","rejected")}
    result=solve(allrows,spec,completed,unavailable)
    result.update(spec_hash=fingerprint(spec),scientific_ledger_hash=fingerprint(allrows),review_note=spec["review_note"])
    out=root/"omega_evidence_plan.json"
    atomic_json(out,result)
    return {"proposal":str(out),"selected":len(result["selected_ids"]),
        "additional":len(result["additional_ids"]),"cost":result["additional_cost"],
        "optimal_within_reviewed_spec":result["optimal_within_reviewed_spec"]}
