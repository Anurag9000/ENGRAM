"""Central ENGRAM entry point. See METHODS.md for implemented versus planned scope."""
import argparse,json,sys,unittest
from pathlib import Path
from src.registry import rows,coverage
from src.experiments import DEFAULT,validate,prepare,run
from src.search import grid,view_grid,expression_space
from src.results import report
from src.research_report import detailed_report
from src.utils import array_hash
from src.operations import extract_cache,calibrate,evaluate,lock
from src.regimes import run_regime
from src.reproduction import run_reproduction
from src.offline_experiment import run_offline
from src.detector_experiment import run_detector
from src.particle_experiment import run_particles
from src.selection import rank_runs
from src.design import design,assign,promote,estimate
from src.paired_report import compare_runs
from src.optimization import optimize
from src.scheduling import hyperband,parallel
from src.structural_calibration import calibrate_structure
from src.latent_experiment import run_latent
from src.subspace_experiment import run_subspace
from src.multiview_experiment import run_multiview
from src.generative_models import train_checkpoint
from src.continuation_search import successive_halving
from src.deep_image_experiment import run_deep_image
from src.campaign import plan as plan_campaign,execute as execute_campaign
from src.protocol_audit import audit_directory
from src import master_campaign
from src.focused_campaign import method_batch
from src.diagnostic_suite import run_diagnostics
from src.campaign_probe import run_probe

def config(path):
    return json.loads(Path(path).read_text()) if path else DEFAULT.copy()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("list"); p.add_argument("--family")
    p.add_argument("--status")
    sub.add_parser("coverage")
    for cmd in ("validate","prepare","train","extract"):
        p=sub.add_parser(cmd); p.add_argument("--config"); p.add_argument("--seed",type=int)
        p.add_argument("--device"); p.add_argument("--out"); p.add_argument("--dry-run",action="store_true"); p.add_argument("--allow-download",action="store_true")
        if cmd=="extract": p.add_argument("--split",default="stream",choices=["stream","development","calibration"])
    p=sub.add_parser("calibrate"); p.add_argument("--run",required=True); p.add_argument("--beta",type=float,default=0.)
    p=sub.add_parser("evaluate"); p.add_argument("--run",required=True); p.add_argument("--split",default="development",choices=["development","calibration","test"])
    p=sub.add_parser("lock"); p.add_argument("--run",required=True)
    p=sub.add_parser("ablate"); p.add_argument("--config",required=True); p.add_argument("--dry-run",action="store_true")
    p=sub.add_parser("sweep"); p.add_argument("--config",required=True); p.add_argument("--dry-run",action="store_true"); p.add_argument("--skip-completed",action="store_true")
    p=sub.add_parser("resume"); p.add_argument("--run",required=True)
    p=sub.add_parser("reproduce"); p.add_argument("--config",required=True)
    p=sub.add_parser("offline"); p.add_argument("--config",required=True); p.add_argument("--algorithm",required=True); p.add_argument("--params",default="{}")
    p=sub.add_parser("train-auxiliary");p.add_argument("--config",required=True)
    p=sub.add_parser("deep-image");p.add_argument("--config",required=True);p.add_argument("--algorithm",required=True,choices=["deepcluster","swav","iic","scan","vade"]);p.add_argument("--allow-download",action="store_true")
    p=sub.add_parser("multiview-offline");p.add_argument("--config",required=True);p.add_argument("--algorithm",required=True);p.add_argument("--params",default="{}")
    p=sub.add_parser("subspace");p.add_argument("--config",required=True);p.add_argument("--params",default="{}");p.add_argument("--algorithm",default="subclu",choices=["subclu","clique"])
    p=sub.add_parser("latent");p.add_argument("--config",required=True);p.add_argument("--params",default="{}")
    p=sub.add_parser("particles"); p.add_argument("--config",required=True)
    p=sub.add_parser("detect"); p.add_argument("--config",required=True)
    p=sub.add_parser("regime"); p.add_argument("--config",required=True)
    p=sub.add_parser("optimize");p.add_argument("--config",required=True);p.add_argument("--dry-run",action="store_true")
    for cmd in ("hyperband","parallel","calibrate-structure","successive-halving"):
        p=sub.add_parser(cmd);p.add_argument("--config",required=True);p.add_argument("--dry-run",action="store_true")
    p=sub.add_parser("promote");p.add_argument("--config",required=True);p.add_argument("--dry-run",action="store_true")
    p=sub.add_parser("compare");p.add_argument("--config",required=True)
    p=sub.add_parser("rank");p.add_argument("--group",default="runs")
    p=sub.add_parser("report"); p.add_argument("--group",default="runs");p.add_argument("--out")
    p=sub.add_parser("plan-campaign");p.add_argument("--config",required=True);p.add_argument("--out",required=True)
    p=sub.add_parser("execute-campaign");p.add_argument("--ledger",required=True);p.add_argument("--max-jobs",type=int);p.add_argument("--retry",action="store_true")
    p=sub.add_parser("audit-protocols");p.add_argument("--configs",default="configs");p.add_argument("--out");p.add_argument("--prefix",type=int,default=12);p.add_argument("--suffix",type=int,default=6);p.add_argument("--strict",action="store_true")
    master_campaign.parser(sub.add_parser("master-campaign"))
    p=sub.add_parser("master-method-probe");p.add_argument("--id",required=True);p.add_argument("--out",required=True)
    for cmd in ("method-batch","diagnostic-suite"):
        p=sub.add_parser(cmd);p.add_argument("--config",required=True);p.add_argument("--out",required=True)
    sub.add_parser("test")
    a=parser.parse_args()
    if a.command=="list": print(json.dumps([r for r in rows(a.family) if not a.status or r["status"]==a.status],indent=2))
    elif a.command=="coverage": print(json.dumps(coverage(),indent=2))
    elif a.command=="test":
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
        return 0 if result.wasSuccessful() else 1
    elif a.command=="master-campaign":return master_campaign.main(a)
    elif a.command=="master-method-probe":print(json.dumps(run_probe(a.id,a.out),indent=2))
    elif a.command=="method-batch":print(json.dumps(method_batch(config(a.config),a.out),indent=2))
    elif a.command=="diagnostic-suite":print(json.dumps(run_diagnostics(config(a.config),a.out),indent=2))
    elif a.command=="audit-protocols":
        result=audit_directory(a.configs,a.out,a.prefix,a.suffix);print(json.dumps(result,indent=2))
        if a.strict and result["counts"].get("failed"):return 1
    elif a.command=="plan-campaign": print(json.dumps(plan_campaign(config(a.config),a.out),indent=2))
    elif a.command=="execute-campaign":
        result=execute_campaign(a.ledger,a.max_jobs,a.retry);print(json.dumps(result,indent=2))
        if result["counts"].get("failed"):return 1
    elif a.command=="reproduce": print(run_reproduction(config(a.config)))
    elif a.command=="offline": print(run_offline(config(a.config),a.algorithm,json.loads(a.params)))
    elif a.command=="train-auxiliary": print(json.dumps(train_checkpoint(config(a.config)),indent=2))
    elif a.command=="deep-image": print(run_deep_image(config(a.config),a.algorithm,a.allow_download))
    elif a.command=="multiview-offline": print(run_multiview(config(a.config),a.algorithm,json.loads(a.params)))
    elif a.command=="subspace": print(run_subspace(config(a.config),json.loads(a.params),a.algorithm))
    elif a.command=="latent": print(run_latent(config(a.config),json.loads(a.params)))
    elif a.command=="particles":
        spec=config(a.config);spec["base_config"]=config(spec.pop("base"))
        print(run_particles(spec))
    elif a.command=="detect": print(run_detector(config(a.config)))
    elif a.command=="regime":
        spec=config(a.config);spec["base_config"]=config(spec.pop("base"))
        print(run_regime(spec))
    elif a.command=="calibrate": print(json.dumps(calibrate(a.run,a.beta),indent=2))
    elif a.command=="evaluate": print(json.dumps(evaluate(a.run,a.split),indent=2))
    elif a.command=="lock": print(json.dumps(lock(a.run),indent=2))
    elif a.command=="optimize":
        spec=config(a.config);spec["base_config"]=config(spec.pop("base"))
        print(json.dumps(optimize(spec,a.dry_run),indent=2))
    elif a.command=="calibrate-structure":
        spec=config(a.config);spec["base_config"]=config(spec.pop("base"))
        print(json.dumps(calibrate_structure(spec,a.dry_run),indent=2))
    elif a.command=="successive-halving":
        spec=config(a.config);spec["base_config"]=config(spec.pop("base"))
        print(json.dumps(successive_halving(spec,a.dry_run),indent=2))
    elif a.command=="hyperband":
        spec=config(a.config);spec["rungs"]=[config(p) if isinstance(p,str) else p for p in spec["rungs"]]
        print(json.dumps(hyperband(spec,a.dry_run),indent=2))
    elif a.command=="parallel":
        spec=config(a.config);spec["configs"]=[config(p) if isinstance(p,str) else p for p in spec["configs"]]
        result=parallel(spec,a.dry_run);print(json.dumps(result,indent=2))
        if not a.dry_run and result["completed"]!=len(result["jobs"]):return 1
    elif a.command=="promote":
        spec=config(a.config);spec["rungs"]=[config(p) if isinstance(p,str) else p for p in spec["rungs"]]
        print(json.dumps(promote(spec,a.dry_run),indent=2))
    elif a.command=="compare": print(json.dumps(compare_runs(**config(a.config)),indent=2))
    elif a.command=="rank": print(json.dumps(rank_runs(a.group),indent=2))
    elif a.command=="report": print(json.dumps(detailed_report(a.group,a.out) if a.out else report(a.group),indent=2))
    elif a.command=="resume":
        root,summary=run(config(Path(a.run)/"config.json"),resume=a.run); print(root,summary)
    elif a.command in ("sweep","ablate"):
        spec=config(a.config); base=config(spec["base"])
        if a.command=="ablate" and len(spec["grid"])!=1: raise ValueError("Ablation requires exactly one varied field")
        if "view_space" in spec:
            space=spec["view_space"]
            if "generate" in space:
                generation=dict(space["generate"]);generation.setdefault("model",base["model"]["id"]);generation["return_report"]=True
                expressions,generation_report=expression_space(**generation)
                space={**space,"expressions":expressions}
                print(json.dumps({"expression_generation":generation_report}),file=sys.stderr)
            candidates,view_coverage=view_grid(base,space,spec["max_trials"])
            print(json.dumps({"view_search":view_coverage}),file=sys.stderr)
        else:
            if spec.get("design"):
                candidates=(assign(base,v) for v in design(spec["grid"],spec["max_trials"],spec["design"],spec.get("seed",42)))
            else:candidates=grid(base,spec["grid"],spec["max_trials"])
        failures=0
        for cfg in candidates:
            try:
                validate(cfg)
                if a.dry_run: print(json.dumps({"config":cfg,"resource_estimate":estimate(cfg)},sort_keys=True))
                else:
                    from src.utils import fingerprint
                    path=Path(cfg.get("output","runs"))/cfg["name"]/fingerprint(cfg)[:16]
                    status=path/"status.json"
                    if getattr(a,"skip_completed",False) and status.exists() and json.loads(status.read_text())["state"]=="completed":
                        print("Skipping completed:",path)
                    else: print(run(cfg))
            except Exception as e:
                failures+=1; print("Rejected/failed:",repr(e),file=sys.stderr)
        if failures: return 1
    else:
        cfg=config(a.config)
        for key in ("seed","device","out"):
            v=getattr(a,key,None)
            if v is not None: cfg["output" if key=="out" else key]=v
        if getattr(a,"allow_download",False):
            cfg["data"]["download"]=True
            if cfg["model"]["id"]!="identity":cfg["model"]["allow_download"]=True
        validate(cfg)
        if a.command=="validate" or a.dry_run: print(json.dumps(cfg,indent=2))
        elif a.command=="extract": print(json.dumps(extract_cache(cfg,a.split),indent=2))
        elif a.command=="prepare":
            x,_,_,_,splits=prepare(cfg)
            print(json.dumps({"data_hash":array_hash(x),"splits":{k:{"n":len(v),"hash":array_hash(v)} for k,v in splits.items()}},indent=2))
        else:
            path,summary=run(cfg); print(path); print(json.dumps(summary,indent=2))
    return 0

if __name__=="__main__": sys.exit(main())
