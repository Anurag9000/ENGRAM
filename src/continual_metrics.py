"""Evaluator-only checkpoint probes; no feedback to the learner."""
import numpy as np
from .calibration import fit_mapping,predict_labels
from .evaluation import semantic

class CheckpointEvaluator:
    def __init__(self,cal_x,cal_y,dev_x,dev_y,soft=False):
        self.cal_x=cal_x;self.cal_y=np.asarray(cal_y)
        self.dev_x=dev_x;self.dev_y=np.asarray(dev_y)
        self.soft=soft;self.history=[];self.fixed_mapping=None;self.fixed_classes=set()
    def evaluate(self,model,seen_classes,t):
        seen=set(map(int,seen_classes))
        cal=np.flatnonzero(np.isin(self.cal_y,list(seen)))
        dev=np.flatnonzero(np.isin(self.dev_y,list(seen)))
        if not len(cal) or not len(dev): return None
        readout=fit_mapping(model,[self.cal_x[i] for i in cal],self.cal_y[cal],soft=self.soft)
        pred=predict_labels(model,[self.dev_x[i] for i in dev],readout,self.soft)
        refit=semantic(self.dev_y[dev],pred)
        if self.fixed_mapping is None:
            self.fixed_mapping=readout;self.fixed_classes=set(self.dev_y[dev].tolist())
        fixed=np.flatnonzero(np.isin(self.dev_y,list(self.fixed_classes)))
        fixed_result=semantic(self.dev_y[fixed],predict_labels(model,[self.dev_x[i] for i in fixed],self.fixed_mapping,self.soft))
        rec=refit["per_class_recall"];forget={};bwt={}
        for c,val in rec.items():
            history=[r["refit"]["per_class_recall"][c] for r in self.history if c in r["refit"]["per_class_recall"]]
            forget[c]=max([val]+history)-val
            if history: bwt[c]=val-history[0]
        out={"t":t,"seen_classes_evaluator_only":sorted(seen),"refit":refit,
             "fixed_initial_readout":fixed_result,"refit_forgetting":float(np.mean(list(forget.values()))),
             "refit_bwt":float(np.mean(list(bwt.values()))) if bwt else None}
        self.history.append(out);return out
    def snapshot(self):
        return {"history":self.history,"fixed_mapping":self.fixed_mapping,"fixed_classes":sorted(self.fixed_classes)}
    def restore(self,state):
        self.history=state["history"];self.fixed_mapping=state["fixed_mapping"];self.fixed_classes=set(state["fixed_classes"])
