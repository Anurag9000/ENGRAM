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
        out["purity"]=float(metrics.cluster.contingency_matrix(yy,pp).max(axis=0).sum()/len(yy))
    return out

def semantic(y,pred):
    y,pred=np.asarray(y),np.asarray(pred)
    labels=np.unique(y)
    recall=metrics.recall_score(y,pred,labels=labels,average=None,zero_division=0)
    return {"accuracy":float(np.mean(y==pred)),"coverage":float(np.mean(pred!=-1)),
            "macro_f1":float(metrics.f1_score(y,pred,labels=labels,average="macro",zero_division=0)),
            "balanced_accuracy":float(recall.mean()),"worst_class":float(recall.min()),
            "per_class_recall":{str(c):float(r) for c,r in zip(labels,recall)}}
