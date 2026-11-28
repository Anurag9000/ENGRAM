"""Evaluator-only many-to-one semantic readout; does not mutate learner."""
from collections import Counter,defaultdict
import numpy as np

def fit_mapping(model,x,y,beta=0.):
    if len(x)!=len(y) or beta<0: raise ValueError("Invalid calibration data")
    classes=sorted(set(map(int,y)))
    counts=defaultdict(Counter)
    for row,label in zip(x,y):
        a=model.predict(row,allow_new=False)
        if a["id"] is not None: counts[a["id"]][int(label)]+=1
    mapping={}
    for k,c in counts.items():
        total=sum(c.values())+beta*len(classes)
        mapping[str(k)]={str(l):(c[l]+beta)/total for l in classes}
    return {"classes":classes,"mapping":mapping,"support":{str(k):sum(c.values()) for k,c in counts.items()}}

def predict_labels(model,x,readout,soft=False):
    result=[]
    for row in x:
        a=model.predict(row,allow_new=False)
        mapping=readout["mapping"]
        if soft and a["probabilities"]:
            scores=defaultdict(float)
            for k,p in a["probabilities"].items():
                for c,v in mapping.get(k,{}).items(): scores[c]+=p*v
        else: scores=mapping.get(str(a["id"]),{})
        result.append(int(max(scores,key=scores.get)) if scores and max(scores.values())>0 else -1)
    return np.array(result,dtype=int)
