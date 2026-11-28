"""Read-only development reports, grouped by identical data/split/model provenance."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .utils import atomic_json,fingerprint

def read(p):return json.loads(p.read_text())
def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def detailed_report(root,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root);out=Path(output)
    if root.resolve()==out.resolve():raise ValueError("Report output must be separate from raw root")
    out.mkdir(parents=True,exist_ok=True)
    rows=[];events=[];probes=[];occupancy=[];views=[];rejected=[];groups=defaultdict(list)
    for p in sorted(root.rglob("summary.json")):
        folder=p.parent
        try:
            s=read(p)
            if "development" not in s:continue
            if read(folder/"status.json")["state"]!="completed":continue
            m=read(folder/"manifest.json");c=read(folder/"config.json")
            g=fingerprint([m["data_hash"],m["split_hashes"],m["model_hash"],m.get("code_hash")])[:16]
            sem=s["development"]["semantic"];cl=s["development"]["clustering"]
            r={"run":str(folder),"comparison_group":g,"mode":s["mode"],"seed":c["seed"],
               "accuracy":sem["accuracy"],"macro_f1":sem["macro_f1"],"coverage":sem["coverage"],
               "ari":cl.get("ari"),"nmi":cl.get("nmi"),"components":s["components"],
               "bytes":s["state_bytes_estimate"],"latency_s":s["stream_latency_s"]}
            details=[json.loads(l) for l in (folder/"events.jsonl").read_text().splitlines() if l.strip()]
            if not details:raise ValueError("Empty event trace")
            cp=read(folder/"checkpoint_metrics.json") if (folder/"checkpoint_metrics.json").exists() else []
            counts=Counter(str(e["assigned"]) for e in details if e["assigned"] is not None)
            acq=s.get("acquisition",{})
            rows.append(r);groups[g].append(r)
            for e in details:
                events.append({"run":str(folder),"t":e["t"],"event":e["event"],"components":e["components"],
                               "bytes":e["state_bytes_estimate"],"latency_s":e["latency_s"],"new":e["new"]})
            for k,n in counts.items():occupancy.append({"run":str(folder),"historical_assignment_id":k,"count":n})
            for v,n in zip(acq.get("view_ids",[]),acq.get("stream_counts",[])):
                views.append({"run":str(folder),"view":v,"acquisitions":n})
            for q in cp:
                probes.append({"run":str(folder),"t":q["t"],"refit_accuracy":q["refit"]["accuracy"],
                               "fixed_accuracy":q["fixed_initial_readout"]["accuracy"],"forgetting":q["refit_forgetting"],
                               "bwt":q["refit_bwt"]})
            diag=s["development"].get("calibration_diagnostics",{})
            if diag.get("confusion_matrix") is not None:
                fig,ax=plt.subplots();im=ax.imshow(diag["confusion_matrix"]);fig.colorbar(im,ax=ax)
                ax.set(xlabel="Predicted",ylabel="True",title="Development confusion")
                labels=diag["confusion_labels"];ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
                fig.savefig(out/(fingerprint(str(folder))[:12]+"_confusion.png"),dpi=130,bbox_inches="tight");plt.close(fig)
        except (OSError,ValueError,TypeError,KeyError) as e:rejected.append({"path":str(folder),"reason":str(e)})
    for name,data in (("runs",rows),("events",events),("retention",probes),("occupancy",occupancy),("views",views)):
        write_csv(out/(name+".csv"),data)
    def plot(data,field,title,ylabel,file):
        if not data:return
        fig,ax=plt.subplots()
        for run in sorted({r["run"] for r in data}):
            v=[r for r in data if r["run"]==run and r[field] is not None]
            if v:ax.plot([r["t"] for r in v],[r[field] for r in v],label=Path(run).parent.name+"/"+Path(run).name[:6])
        ax.set(xlabel="Stream observation",ylabel=ylabel,title=title)
        if len({r["run"] for r in data})<=10:ax.legend(fontsize=7)
        fig.savefig(out/file,dpi=130,bbox_inches="tight");plt.close(fig)
    plot(events,"components","Component growth","Components","components.png")
    plot(events,"bytes","Persistent state","Estimated bytes","memory.png")
    plot(events,"latency_s","Update latency","Seconds","latency.png")
    plot(probes,"fixed_accuracy","Fixed-readout retention","Accuracy","retention_fixed.png")
    plot(probes,"refit_accuracy","Refitted readout","Accuracy","retention_refit.png")
    plot(probes,"forgetting","Refitted forgetting","Forgetting","forgetting.png")
    summaries=[]
    for group,rr in groups.items():
        for mode in sorted({r["mode"] for r in rr}):
            a=[r for r in rr if r["mode"]==mode];v=np.asarray([r["accuracy"] for r in a])
            summaries.append({"comparison_group":group,"mode":mode,"runs":len(a),"accuracy_mean":float(v.mean()),
                              "accuracy_sd":float(v.std(ddof=1)) if len(v)>1 else None})
        fig,ax=plt.subplots()
        for r in rr:ax.scatter(r["bytes"],r["accuracy"],label=r["mode"])
        ax.set(xlabel="Estimated persistent bytes",ylabel="Development accuracy",title="Matched-provenance resource tradeoff")
        fig.savefig(out/("tradeoff_"+group+".png"),dpi=130,bbox_inches="tight");plt.close(fig)
    write_csv(out/"aggregate.csv",summaries)
    result={"runs":len(rows),"comparison_groups":len(groups),"rejected":rejected,
            "event_counts":dict(Counter(e["event"] for e in events)),
            "note":"Development only. Historical assignment occupancy is not final component occupancy. No test results read."}
    atomic_json(out/"report.json",result);return result
