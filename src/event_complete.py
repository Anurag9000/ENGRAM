"""Synthetic event-complete stream with evaluator-owned class/local-mode truth.

Independent phase RNGs; independent frozen clean readout partitions. All events
are actual changes in the generating distribution, not labels supplied to the learner.
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score
PHASES=("initial","birth","drift","split","absence","return","merge","rare_outliers")
def generate(seed,n,d,stream_n,development_n,calibration_n):
    if d<3 or stream_n<8*8 or n<stream_n+development_n+calibration_n:raise ValueError("Event stream needs d>=3 and at least eight observations per phase")
    rngs=np.random.SeedSequence(seed).spawn(10)
    centers=np.zeros((3,d));centers[0,0]=1;centers[1,1]=1;centers[2,2]=1
    lengths=[len(a) for a in np.array_split(np.arange(stream_n),8)]
    xs=[];ys=[];modes=[];phase_ids=[]
    for j,size in enumerate(lengths):
        rng=np.random.default_rng(rngs[j])
        allowed=[0,1] if j==0 else [0,1,2] if j!=4 else [0,2]
        y=np.resize(allowed,size);rng.shuffle(y)
        if j==7:y=rng.choice([0,1,2],size=size,p=[.48,.48,.04])
        z=centers[y].copy();m=y.copy()
        if j>=2:z[y==0,1]+=.45
        if j==2:z[y==0,1]-=.45*(1-np.arange(size)[y==0]/max(1,size-1))
        if j in (3,4,5):
            branch=rng.choice([-1,1],size=size);a=(y==0)
            z[a,2]+=.35*branch[a];m[a&(branch==1)]=3
        x=z+rng.normal(scale=.06,size=z.shape)
        if j==7:
            out=rng.random(size)<.04;x[out]+=rng.normal(0,.65,size=(int(out.sum()),d))
        xs.append(x);ys.append(y);modes.extend(m.tolist());phase_ids.extend([j]*size)
    # Readout probes from a fixed independent mixture of all semantic classes.
    for k,size in enumerate((development_n,calibration_n+n-stream_n-development_n-calibration_n)):
        rng=np.random.default_rng(rngs[8+k]);y=np.arange(size)%3;rng.shuffle(y)
        z=centers[y].copy();z[y==0,1]+=.45
        xs.append(z+rng.normal(scale=.06,size=z.shape));ys.append(y)
    splits={"stream":np.arange(stream_n),"development":np.arange(stream_n,stream_n+development_n),
            "calibration":np.arange(stream_n+development_n,stream_n+development_n+calibration_n)}
    return np.concatenate(xs),np.concatenate(ys),splits,{"phase":phase_ids,"local_mode":modes,"lengths":lengths}

def evaluate(events,truth):
    phase=np.asarray(truth["phase"]);mode=np.asarray(truth["local_mode"])
    if len(events)!=len(phase):raise ValueError("Event trace size mismatch")
    pred=np.array([e["prediction"] if e["prediction"] is not None else -1 for e in events])
    report=[]
    for i,name in enumerate(PHASES):
        mask=phase==i;records=[e for e,m in zip(events,mask) if m]
        assigned=pred[mask];valid=assigned>=0
        report.append({"phase":name,"samples":int(mask.sum()),"true_local_modes":int(len(np.unique(mode[mask]))),
                       "prediction_coverage":float(valid.mean()),"local_mode_ari":float(adjusted_rand_score(mode[mask][valid],assigned[valid])) if valid.sum()>1 else None,
                       "births":sum(e["event"]=="birth" for e in records),"novelty_alarms":sum(bool(e["new"]) for e in records),
                       "components_end":records[-1]["components"]})
    return {"phases":report,"note":"Local-mode ARI on covered pre-update assignments, per-phase coverage and structural counts; not exact causal attribution or verified lineage match."}
