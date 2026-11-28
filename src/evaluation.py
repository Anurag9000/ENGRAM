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
            "balanced_accuracy":float(recall.mean()),"worst_class":float(recall.min()),
            "worst_three_class_mean":float(np.sort(recall)[:3].mean()),
            "selective_accuracy":float(np.mean(y[pred!=-1]==pred[pred!=-1])) if np.any(pred!=-1) else None,
            "per_class_recall":{str(c):float(r) for c,r in zip(labels,recall)}}
