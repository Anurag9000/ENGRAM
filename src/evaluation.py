"""External metrics. Imported by the runner, never by the learner."""
import numpy as np
from sklearn import metrics

def clustering(model,x,y):
    ids=np.array([a["id"] if a["id"] is not None else -1 for a in
                  (model.predict(v,allow_new=False) for v in x)])
    valid=ids>=0
    out={"coverage":float(valid.mean()),"components":len(model.components)}
    if valid.any():
        yy=np.asarray(y)[valid]; pp=ids[valid]
        out.update(ari=float(metrics.adjusted_rand_score(yy,pp)),
                   nmi=float(metrics.normalized_mutual_info_score(yy,pp)),
                   ami=float(metrics.adjusted_mutual_info_score(yy,pp)),
                   homogeneity=float(metrics.homogeneity_score(yy,pp)),
                   completeness=float(metrics.completeness_score(yy,pp)),
                   v_measure=float(metrics.v_measure_score(yy,pp)))
        table=metrics.cluster.contingency_matrix(yy,pp).astype(float)
        out["purity"]=float(table.max(axis=0).sum()/len(yy))
        rows=table.sum(1);cols=table.sum(0)
        out["b_cubed_precision"]=float(np.sum(table**2/cols[None,:])/len(yy))
        out["b_cubed_recall"]=float(np.sum(table**2/rows[:,None])/len(yy))
        a,b=out["b_cubed_precision"],out["b_cubed_recall"]
        out["b_cubed_f1"]=2*a*b/(a+b) if a+b else 0.
        out["probe_occupied_components"]=len(cols)
        out["probe_singleton_fraction"]=float(np.mean(cols==1))
        mass=cols/cols.sum()
        out["probe_effective_components"]=float(np.exp(-np.sum(mass*np.log(mass))))
        out["per_class_fragmentation"]={str(c):int(np.count_nonzero(row)) for c,row in zip(np.unique(yy),table)}
    return out

def semantic(y,pred):
    y,pred=np.asarray(y),np.asarray(pred)
    labels=np.unique(y)
    recall=metrics.recall_score(y,pred,labels=labels,average=None,zero_division=0)
    return {"accuracy":float(np.mean(y==pred)),"coverage":float(np.mean(pred!=-1)),
            "macro_f1":float(metrics.f1_score(y,pred,labels=labels,average="macro",zero_division=0)),
            "micro_f1":float(metrics.f1_score(y,pred,average="micro",zero_division=0)),
            "balanced_accuracy":float(recall.mean()),"worst_class":float(recall.min()),
            "worst_three_class_mean":float(np.sort(recall)[:3].mean()),
            "selective_accuracy":float(np.mean(y[pred!=-1]==pred[pred!=-1])) if np.any(pred!=-1) else None,
            "per_class_recall":{str(c):float(r) for c,r in zip(labels,recall)}}


def intrinsic(x,labels,max_samples=1000,seed=42):
    """Euclidean metrics on explicitly vector-valued probe rows only."""
    from scipy.spatial.distance import cdist
    x=np.asarray(x,float);y=np.asarray(labels)
    if x.ndim!=2 or y.shape!=(len(x),) or not np.isfinite(x).all() or max_samples<3:raise ValueError("Finite vector probe rows")
    valid=np.flatnonzero(y>=0)
    if len(valid)>max_samples:valid=np.sort(np.random.default_rng(seed).choice(valid,max_samples,replace=False))
    z=x[valid];p=y[valid];k=len(np.unique(p))
    out={"n":len(z),"components":k,"geometry":"euclidean","silhouette":None,"davies_bouldin":None,"calinski_harabasz":None,"dunn":None,"quantization_mse":None}
    if len(z):
        groups=[z[p==i] for i in np.unique(p)]
        out["quantization_mse"]=float(sum(np.sum((g-g.mean(0))**2) for g in groups)/len(z))
        if 1<k<len(z):
            out["silhouette"]=float(metrics.silhouette_score(z,p))
            out["davies_bouldin"]=float(metrics.davies_bouldin_score(z,p))
            out["calinski_harabasz"]=float(metrics.calinski_harabasz_score(z,p))
            d=cdist(z,z);same=p[:,None]==p[None,:];diam=d[same].max()
            if diam>0:out["dunn"]=float(d[~same].min()/diam)
    return out

def probe_intrinsic(model,x,max_samples=1000,seed=42):
    if getattr(model,"params",{}).get("mode") in ("view_medoid","bayesian_multiview_dp","adaptive_view_selection"):return {"status":"not_applicable","reason":"Heterogeneous view geometry"}
    try:a=np.asarray(x,float)
    except (ValueError,TypeError):return {"status":"not_applicable","reason":"Non-vector representation"}
    if a.ndim!=2:return {"status":"not_applicable","reason":"Non-vector representation"}
    ids=[q["id"] if q["id"] is not None else -1 for q in (model.predict(row,allow_new=False) for row in x)]
    return intrinsic(a,ids,max_samples,seed)

def calibration_diagnostics(model,x,y,readout,soft=False,thresholds=(0.,.25,.5,.75,.9,.95,1.)):
    """Frozen readout support and selective risk. Confidence is an uncalibrated
    score; no probability-calibration or semantic threshold tuning claim."""
    from collections import defaultdict
    y=np.asarray(y);conf=[];pred=[]
    if len(x)!=len(y):raise ValueError("Mismatched probe rows")
    for row in x:
        a=model.predict(row,allow_new=False);m=readout["mapping"]
        if soft and a.get("probabilities"):
            q=defaultdict(float)
            for k,w in a["probabilities"].items():
                for c,v in m.get(str(k),{}).items():q[c]+=w*v
        else:q=m.get(str(a["id"]),{})
        if q and max(q.values())>0:
            k=max(q,key=q.get);pred.append(int(k));conf.append(q[k])
        else:pred.append(-1);conf.append(0.)
    pred=np.asarray(pred);conf=np.asarray(conf)
    labels=sorted(set(map(int,y))|set(map(int,pred)))
    curve=[]
    for t in thresholds:
        if not 0<=t<=1:raise ValueError("Confidence thresholds in [0,1]")
        valid=(pred!=-1)&(conf>=t)
        curve.append({"threshold":t,"coverage":float(valid.mean()),"risk":float(np.mean(pred[valid]!=y[valid])) if valid.any() else None})
    support=list(readout["support"].values())
    return {"mapped_components":len(support),"total_components":len(model.components),
            "support_min":min(support) if support else None,"support_median":float(np.median(support)) if support else None,
            "support_mean":float(np.mean(support)) if support else None,
            "confusion_labels":labels,"confusion_matrix":metrics.confusion_matrix(y,pred,labels=labels).tolist(),
            "selective_curve":curve,"confidence_note":"Readout score, not calibrated confidence"}
