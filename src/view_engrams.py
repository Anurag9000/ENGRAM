"""Bounded representative-based multi-view clustering with delayed birth.

Supports non-Euclidean views without averaging incompatible objects. Fixed view
scales are explicit configuration choices, not learned/calibrated likelihoods.
"""
from dataclasses import dataclass,field
import numpy as np
from .registry import resolve
from .views import finite,validate_views

@dataclass
class Representative:
    id:int
    examples:list=field(default_factory=list)
    medoid:int=0
    n:int=0
    last_seen:int=0

    def nbytes(self):
        return 128+sum(v.nbytes for example in self.examples for v in example)

class ViewEngram:
    def __init__(self,views,penalty=.5,exemplar_weight=.15,exemplars=5,
                 max_state_bytes=268435456,max_components=None,birth_support=1,
                 candidate_ttl=1000,max_candidates=32,dormant_after=1000,
                 merge_every=0,merge_threshold=0.,frozen_after=None,mode="view_medoid"):
        if not views or penalty<0 or not 0<=exemplar_weight<=1 or exemplars<1 or birth_support<1:
            raise ValueError("Invalid view model")
        if max_state_bytes<128 or max_candidates<1 or candidate_ttl<1 or dormant_after<1 or merge_every<0 or merge_threshold<0:
            raise ValueError("Invalid state budget/policy")
        if max_components is not None and max_components<1: raise ValueError("Invalid component cap")
        self.params=dict(views=views,penalty=penalty,exemplar_weight=exemplar_weight,exemplars=exemplars,
            max_state_bytes=max_state_bytes,max_components=max_components,birth_support=birth_support,
            candidate_ttl=candidate_ttl,max_candidates=max_candidates,dormant_after=dormant_after,
            merge_every=merge_every,merge_threshold=merge_threshold,frozen_after=frozen_after,mode=mode)
        self.components=[]; self.candidates=[];self.time=0;self.next_id=0;self.next_candidate=-1;self.rejected=0
        self.aliases={}
        self.methods=[resolve(v["distance"],"distance").function for v in views]

    def prepare(self,x):
        if len(x)!=len(self.methods): raise ValueError("View count changed")
        return tuple(finite(a) for a in x)

    def distance(self,a,b):
        w=[];d=[]
        for x,y,v,fn in zip(a,b,self.params["views"],self.methods):
            weight=v.get("weight",1.)
            if not weight: continue
            score=float(fn(x,y,**v.get("params",{})))
            if np.isnan(score) or score< -1e-8: raise ValueError("Invalid discrepancy")
            w.append(weight);d.append(max(0,score)/v.get("scale",1.))
        if not w: raise ValueError("No weighted views")
        return float(np.dot(d,w)/sum(w))

    def score(self,x,c):
        w=self.params["exemplar_weight"]
        scores=[self.distance(x,e) for e in c.examples]
        if w==0: return scores[c.medoid]
        if w==1: return min(scores)
        return (1-w)*scores[c.medoid]+w*min(scores)

    def nbytes(self):
        return 128+sum(c.nbytes() for c in self.components+self.candidates)+32*len(self.aliases)

    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components: return {"id":None,"new":True,"score":None,"probabilities":None}
        scores=[self.score(x,c) for c in self.components]
        best=int(np.argmin(scores)); val=scores[best]
        isnew=allow_new and val>self.params["penalty"]
        return {"id":None if isnew else self.components[best].id,"new":bool(isnew),
                "score":float(val) if np.isfinite(val) else None,"probabilities":None}

    def choose(self,examples):
        # Directed cost sums: each row is observation, each column is candidate representative.
        n=len(examples)
        matrix=np.array([[self.distance(a,b) for b in examples] for a in examples])
        medoid=int(np.argmin(matrix.sum(0)))
        keep=[medoid]
        while len(keep)<min(n,self.params["exemplars"]):
            scores=matrix[:,keep].min(1);scores[keep]=-np.inf
            keep.append(int(np.argmax(scores)))
        return [examples[i] for i in keep]

    def update(self,c,x):
        proposed=self.choose(c.examples+[tuple(v.copy() for v in x)])
        change=sum(v.nbytes for e in proposed for v in e)-sum(v.nbytes for e in c.examples for v in e)
        if self.nbytes()+change<=self.params["max_state_bytes"]:
            c.examples=proposed;c.medoid=0
        c.n+=1;c.last_seen=self.time

    def allocate(self,x):
        if self.nbytes()+128+sum(v.nbytes for v in x)>self.params["max_state_bytes"]:
            return None
        c=Representative(self.next_candidate,[tuple(v.copy() for v in x)],0,1,self.time)
        self.next_candidate-=1;self.candidates.append(c)
        return c

    def promote(self,c):
        cap=self.params["max_components"]
        if cap is not None and len(self.components)>=cap: return False
        self.candidates.remove(c);c.id=self.next_id;self.next_id+=1;self.components.append(c)
        return True

    def _merge(self):
        threshold=self.params["merge_threshold"]
        if not self.params["merge_every"] or self.time%self.params["merge_every"]: return None
        best=None
        for i,a in enumerate(self.components):
            for b in self.components[i+1:]:
                da=self.distance(a.examples[a.medoid],b.examples[b.medoid])
                db=self.distance(b.examples[b.medoid],a.examples[a.medoid])
                score=max(da,db)
                if score<=threshold and (best is None or score<best[0]):
                    best=(score,a,b)
        if best is None: return None
        score,a,b=best
        proposed=self.choose(a.examples+b.examples)
        # Conservative merge: all retained points must still be represented at the threshold.
        if any(min(self.distance(e,p) for p in proposed)>threshold for e in a.examples+b.examples):
            return None
        projected=self.nbytes()-a.nbytes()-b.nbytes()+128+sum(v.nbytes for e in proposed for v in e)+32
        if projected>self.params["max_state_bytes"]: return None
        a.examples=proposed;a.medoid=0;a.n+=b.n;a.last_seen=max(a.last_seen,b.last_seen)
        self.components.remove(b);self.aliases[str(b.id)]=a.id
        return {"survivor":a.id,"retired":b.id,"score":score}

    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1
        if self.params["frozen_after"] is not None and self.time>self.params["frozen_after"]:
            return {"kind":"frozen","id":a["id"]}
        expired=[c for c in self.candidates if self.time-c.last_seen>=self.params["candidate_ttl"]]
        self.candidates=[c for c in self.candidates if c not in expired]
        if not a["new"]:
            c=next(c for c in self.components if c.id==a["id"])
            kind="reactivate" if self.time-c.last_seen>=self.params["dormant_after"] else "reinforce"
            self.update(c,x);event={"kind":kind,"id":c.id}
        else:
            scores=[self.score(x,c) for c in self.candidates]
            if scores and min(scores)<=self.params["penalty"]:
                c=self.candidates[int(np.argmin(scores))];self.update(c,x)
            else:
                if len(self.candidates)>=self.params["max_candidates"]:
                    c=None
                else: c=self.allocate(x)
            if c is None:
                self.rejected+=1;event={"kind":"capacity_reject","id":None}
            elif c.n>=self.params["birth_support"] and self.promote(c):
                event={"kind":"birth","id":c.id}
            else: event={"kind":"candidate","id":None}
        event["expired_candidates"]=[c.id for c in expired]
        merged=self._merge()
        if merged:
            event["merge"]=merged
            if event["id"]==merged["retired"]: event["id"]=merged["survivor"]
        assert self.nbytes()<=self.params["max_state_bytes"]
        return event

    def snapshot(self):
        def save(c):
            return {"id":c.id,"examples":[[v.tolist() for v in e] for e in c.examples],
                    "medoid":c.medoid,"n":c.n,"last_seen":c.last_seen}
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"next_candidate":self.next_candidate,
                "rejected":self.rejected,"components":[save(c) for c in self.components],
                "candidates":[save(c) for c in self.candidates],"aliases":self.aliases}

    @classmethod
    def restore(cls,state):
        model=cls(**state["params"])
        def load(c):
            return Representative(c["id"],[tuple(np.asarray(v,float) for v in e) for e in c["examples"]],
                                  c["medoid"],c["n"],c["last_seen"])
        for name in ("time","next_id","next_candidate","rejected","aliases"): setattr(model,name,state[name])
        model.components=[load(c) for c in state["components"]]
        model.candidates=[load(c) for c in state["candidates"]]
        if model.nbytes()>model.params["max_state_bytes"]: raise ValueError("Checkpoint over budget")
        return model
