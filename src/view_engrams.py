"""Bounded representative-based multi-view clustering with delayed birth.

Supports non-Euclidean views without averaging incompatible objects. Fixed view
scales are explicit configuration choices, not learned/calibrated likelihoods.
"""
from dataclasses import dataclass,field
import numpy as np
from .registry import resolve
from .views import finite,validate_views
from .fusion_rules import aggregate,rank_aggregation,consensus,pareto_front
from .structural_evidence import merge_holdout,split_holdout

@dataclass
class Representative:
    id:int
    examples:list=field(default_factory=list)
    medoid:int=0
    n:int=0
    last_seen:int=0
    residuals:list=field(default_factory=list)
    birth_time:int=0
    reliability:list=field(default_factory=list)

    def nbytes(self):
        return 128+8*(len(self.residuals)+len(self.reliability))+sum(v.nbytes for example in self.examples for v in example)

class ViewEngram:
    def __init__(self,views,penalty=.5,exemplar_weight=.15,exemplars=5,
                 max_state_bytes=268435456,max_components=None,birth_support=1,
                 candidate_ttl=1000,max_candidates=32,dormant_after=1000,
                 merge_every=0,merge_threshold=0.,frozen_after=None,mode="view_medoid",
                 residual_capacity=64,radius_quantile=None,radius_multiplier=1.5,
                 radius_min_support=16,split_every=0,split_min_support=3,split_gain=.5,
                 memory_policy="central_diverse",memory_seed=42,
                 fusion_mode="fixed",fusion_rate=.02,fusion_temperature=1.,fusion_min_weight=.1,
                 adaptive_bank=False,bank_growth=1.,archive_after=None,birth_cusum=None,birth_reference=0.,birth_tolerance=0.,
                 structural_evidence="representative",structural_min_support=4,merge_mmd_max=.05,merge_bandwidth=1.,
                 merge_loss_tolerance=.01,approximate_split=False,retire_on_pressure=False):
        if not views or penalty<0 or not 0<=exemplar_weight<=1 or exemplars<1 or birth_support<1:
            raise ValueError("Invalid view model")
        if max_state_bytes<128 or max_candidates<1 or candidate_ttl<1 or dormant_after<1 or merge_every<0 or merge_threshold<0:
            raise ValueError("Invalid state budget/policy")
        if max_components is not None and max_components<1: raise ValueError("Invalid component cap")
        if residual_capacity<0 or radius_min_support<1 or radius_multiplier<=0:
            raise ValueError("Invalid adaptive radius")
        if radius_quantile is not None and not 0<radius_quantile<1:
            raise ValueError("Radius quantile in (0,1)")
        if split_every<0 or split_min_support<2 or not 0<=split_gain<=1:
            raise ValueError("Invalid split policy")
        if memory_policy not in ("central_diverse","reservoir"):
            raise ValueError("Unknown memory policy")
        if fusion_mode not in ("fixed","adaptive_margin","bounded_distance","local_margin","median","maximum","rank","consensus","pareto") or not 0<fusion_rate<=1 or fusion_temperature<=0 or not 0<=fusion_min_weight<=1:
            raise ValueError("Invalid fusion policy")
        if bank_growth<=0 or (archive_after is not None and archive_after<1) or (birth_cusum is not None and birth_cusum<=0) or birth_tolerance<0:
            raise ValueError("Invalid structural policy")
        if structural_evidence not in ("representative","heldout_vector") or structural_min_support<4 or not np.isfinite([merge_mmd_max,merge_bandwidth,merge_loss_tolerance]).all() or min(merge_mmd_max,merge_loss_tolerance)<0 or merge_bandwidth<=0:raise ValueError("Invalid structural evidence")
        if approximate_split and structural_evidence!="heldout_vector":raise ValueError("Approximate rebuild requires heldout evidence")
        self.params=dict(views=views,penalty=penalty,exemplar_weight=exemplar_weight,exemplars=exemplars,
            max_state_bytes=max_state_bytes,max_components=max_components,birth_support=birth_support,
            candidate_ttl=candidate_ttl,max_candidates=max_candidates,dormant_after=dormant_after,
            merge_every=merge_every,merge_threshold=merge_threshold,frozen_after=frozen_after,mode=mode,
            residual_capacity=residual_capacity,radius_quantile=radius_quantile,radius_multiplier=radius_multiplier,
            radius_min_support=radius_min_support,split_every=split_every,split_min_support=split_min_support,
            split_gain=split_gain,memory_policy=memory_policy,memory_seed=memory_seed,
            fusion_mode=fusion_mode,fusion_rate=fusion_rate,fusion_temperature=fusion_temperature,fusion_min_weight=fusion_min_weight,
            adaptive_bank=adaptive_bank,bank_growth=bank_growth,archive_after=archive_after,birth_cusum=birth_cusum,
            birth_reference=birth_reference,birth_tolerance=birth_tolerance,structural_evidence=structural_evidence,
            structural_min_support=structural_min_support,merge_mmd_max=merge_mmd_max,merge_bandwidth=merge_bandwidth,
            merge_loss_tolerance=merge_loss_tolerance,approximate_split=approximate_split,retire_on_pressure=retire_on_pressure)
        self.components=[]; self.candidates=[];self.time=0;self.next_id=0;self.next_candidate=-1;self.rejected=0
        self.aliases={};self.lineage=[]
        self.view_reliability=np.zeros(len(views),dtype=float)
        self.fusion_updates=0
        self.birth_evidence=0.
        self.methods=[resolve(v["distance"],"distance").function for v in views]
        if self.nbytes()>max_state_bytes:raise ValueError("Initial view state exceeds budget")

    def prepare(self,x):
        if len(x)!=len(self.methods): raise ValueError("View count changed")
        return tuple(finite(a) for a in x)

    def weights(self,c=None):
        p=self.params
        base=np.array([v.get("weight",1.) for v in p["views"]],float)
        if base.sum()<=0:raise ValueError("No weighted views")
        base=base/base.sum()
        if p["fusion_mode"] not in ("adaptive_margin","local_margin"):return base
        reliability=np.asarray(c.reliability) if p["fusion_mode"]=="local_margin" and c is not None and c.reliability else self.view_reliability
        logits=reliability/p["fusion_temperature"]
        q=base*np.exp(logits-logits.max());q=q/q.sum()
        return p["fusion_min_weight"]*base+(1-p["fusion_min_weight"])*q

    def view_distances(self,a,b):
        out=[]
        for x,y,v,fn in zip(a,b,self.params["views"],self.methods):
            if not v.get("weight",1.):out.append(0.);continue
            score=float(fn(x,y,**v.get("params",{})))
            if np.isnan(score) or score< -1e-8:raise ValueError("Invalid discrepancy")
            out.append(max(0,score)/v.get("scale",1.))
        return np.array(out)

    def distance(self,a,b,c=None):
        d=self.view_distances(a,b);w=self.weights(c)
        return aggregate(d,w,self.params["fusion_mode"])

    def update_reliability(self,x,c):
        p=self.params
        if p["fusion_mode"] not in ("adaptive_margin","local_margin") or len(self.components)<2:return
        assigned=self.view_distances(x,c.examples[c.medoid])
        alternatives=np.stack([self.view_distances(x,q.examples[q.medoid]) for q in self.components if q.id!=c.id])
        closest=alternatives.min(0)
        valid=np.isfinite(assigned)&np.isfinite(closest)
        margin=np.zeros_like(assigned)
        margin[valid]=(closest[valid]-assigned[valid])/(closest[valid]+assigned[valid]+1e-12)
        r=p["fusion_rate"]
        if p["fusion_mode"]=="local_margin":
            if not c.reliability and self.nbytes()+8*len(self.methods)>p["max_state_bytes"]:return
            q=np.asarray(c.reliability if c.reliability else [0.]*len(self.methods),float)
            q[valid]=(1-r)*q[valid]+r*margin[valid];c.reliability=q.tolist()
        else:self.view_reliability[valid]=(1-r)*self.view_reliability[valid]+r*margin[valid]
        self.fusion_updates+=1

    def score(self,x,c):
        w=self.params["exemplar_weight"]
        scores=[self.distance(x,e,c) for e in c.examples]
        if w==0: return scores[c.medoid]
        if w==1: return min(scores)
        return (1-w)*scores[c.medoid]+w*min(scores)

    def nbytes(self):
        return 128+self.view_reliability.nbytes+sum(c.nbytes() for c in self.components+self.candidates)+32*len(self.aliases)+64*len(self.lineage)

    def radius(self,c):
        p=self.params
        if p["radius_quantile"] is None or len(c.residuals)<p["radius_min_support"]:
            return p["penalty"]
        # Heuristic based on accepted pre-update residuals; not calibrated coverage.
        q=float(np.quantile(c.residuals,p["radius_quantile"]))*p["radius_multiplier"]
        return max(.1*p["penalty"],q)

    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components: return {"id":None,"new":True,"score":None,"probabilities":None}
        scores=[self.score(x,c) for c in self.components]
        mode=self.params["fusion_mode"]
        # With component-specific radii, the lowest raw discrepancy may be
        # inadmissible while another component accepts the same observation.
        eligible=[i for i,c in enumerate(self.components) if np.isfinite(scores[i]) and (not allow_new or scores[i]<=self.radius(c))]
        if not eligible:eligible=[i for i,s in enumerate(scores) if np.isfinite(s)]
        if not eligible:return {"id":None,"new":True,"score":None,"probabilities":None}
        if mode in ("rank","consensus","pareto"):
            w=self.params["exemplar_weight"]
            per=[]
            for i in eligible:
                c=self.components[i];d=np.stack([self.view_distances(x,e) for e in c.examples])
                per.append(d[c.medoid] if w==0 else d.min(0) if w==1 else (1-w)*d[c.medoid]+w*d.min(0))
            ranks=(~pareto_front(per,self.weights())).astype(float) if mode=="pareto" else (rank_aggregation if mode=="rank" else consensus)(per,self.weights())
            j=min(range(len(eligible)),key=lambda j:(ranks[j],scores[eligible[j]],self.components[eligible[j]].id))
            best=eligible[j]
        else:best=min(eligible,key=lambda i:(scores[i],self.components[i].id))
        val=scores[best]
        isnew=allow_new and val>self.radius(self.components[best])
        return {"id":None if isnew else self.components[best].id,"new":bool(isnew),
                "score":float(val) if np.isfinite(val) else None,"probabilities":None}

    def choose(self,examples,cap=None,c=None):
        # Directed cost sums: each row is observation, each column is candidate representative.
        n=len(examples)
        matrix=np.array([[self.distance(a,b,c) for b in examples] for a in examples])
        medoid=int(np.argmin(matrix.sum(0)))
        keep=[medoid]
        while len(keep)<min(n,self.params["exemplars"] if cap is None else cap):
            scores=matrix[:,keep].min(1);scores[keep]=-np.inf
            keep.append(int(np.argmax(scores)))
        return [examples[i] for i in keep]

    def update(self,c,x):
        score=self.score(x,c)
        copied=tuple(v.copy() for v in x)
        cap=self.params["exemplars"]
        if self.params["adaptive_bank"]:cap=min(cap,max(1,int(np.ceil(self.params["bank_growth"]*np.sqrt(c.n+1)))))
        if self.params["memory_policy"]=="reservoir":
            proposed=list(c.examples)
            if len(proposed)<cap: proposed.append(copied)
            else:
                rng=np.random.default_rng(np.random.SeedSequence([self.params["memory_seed"],abs(c.id),c.n]))
                j=int(rng.integers(c.n+1))
                if j<cap: proposed[j]=copied
            # Reorder selected reservoir so its medoid is at index zero.
            proposed=self.choose(proposed,cap,c)
        else:
            proposed=self.choose(c.examples+[copied],cap,c)
        change=sum(v.nbytes for e in proposed for v in e)-sum(v.nbytes for e in c.examples for v in e)
        if self.nbytes()+change<=self.params["max_state_bytes"]:
            c.examples=proposed;c.medoid=0
        if np.isfinite(score) and self.params["residual_capacity"]>0:
            residuals=(c.residuals+[float(score)])[-self.params["residual_capacity"]:]
            if self.nbytes()+8*(len(residuals)-len(c.residuals))<=self.params["max_state_bytes"]:
                c.residuals=residuals
        c.n+=1;c.last_seen=self.time

    def allocate(self,x):
        if self.nbytes()+128+sum(v.nbytes for v in x)>self.params["max_state_bytes"]:
            return None
        c=Representative(self.next_candidate,[tuple(v.copy() for v in x)],0,1,self.time,[],self.time)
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
        p=self.params;evidence=None
        if p["structural_evidence"]=="heldout_vector":
            evidence=merge_holdout(a.examples,b.examples,self.distance,p["structural_min_support"],p["merge_bandwidth"],p["merge_mmd_max"],p["merge_loss_tolerance"])
            if evidence is None:return None
        proposed=self.choose(a.examples+b.examples)
        # Conservative merge: all retained points must still be represented at the threshold.
        if any(min(self.distance(e,p) for p in proposed)>threshold for e in a.examples+b.examples):
            return None
        projected=self.nbytes()-a.nbytes()-b.nbytes()+128+sum(v.nbytes for e in proposed for v in e)+32+64
        if projected>self.params["max_state_bytes"]: return None
        a.examples=proposed;a.medoid=0;a.n+=b.n;a.last_seen=max(a.last_seen,b.last_seen)
        a.residuals=[] # merged residual reference is no longer comparable
        a.reliability=[]
        self.components.remove(b);self.aliases[str(b.id)]=a.id
        self.lineage.append({"kind":"merge","parents":[a.id,b.id],"children":[a.id],"t":self.time})
        return {"survivor":a.id,"retired":b.id,"score":score,"retained_bank_evidence":evidence}

    def _split(self):
        p=self.params
        if not p["split_every"] or self.time%p["split_every"]: return None
        cap=p["max_components"]
        if cap is not None and len(self.components)>=cap:return None
        for c in list(self.components):
            # Exact history partition only if every assigned point was retained.
            n=c.n; minimum=p["split_min_support"]
            approximate=n!=len(c.examples)
            if approximate and not p["approximate_split"]:continue
            if len(c.examples)<2*minimum:continue
            e=c.examples
            d=np.array([[self.distance(a,b) for b in e] for a in e])
            if not np.isfinite(d).all(): continue
            i,j=np.unravel_index(np.argmax(d+d.T),d.shape)
            if i==j:continue
            labels=np.argmin(d[:,[i,j]],axis=1)
            groups=[np.flatnonzero(labels==k) for k in (0,1)]
            if min(map(len,groups))<minimum:continue
            old=float(d.sum(0).min())
            cost=sum(float(d[np.ix_(g,g)].sum(0).min()) for g in groups)
            if old<=0 or (old-cost)/old<p["split_gain"]:continue
            evidence=None
            if p["structural_evidence"]=="heldout_vector":
                result=split_holdout(e,self.distance,minimum)
                if result is None:continue
                groups,evidence=result
                if evidence["holdout_gain"]<p["split_gain"]:continue
            examples=[self.choose([e[k] for k in g]) for g in groups]
            projected=self.nbytes()-c.nbytes()+256+sum(v.nbytes for g in examples for point in g for v in point)+64
            if projected>p["max_state_bytes"]:continue
            children=[]
            for g,bank in zip(groups,examples):
                child=Representative(self.next_id,bank,0,len(g),c.last_seen,[],self.time)
                self.next_id+=1;children.append(child)
            self.components.remove(c);self.components.extend(children)
            event={"kind":"split","parents":[c.id],"children":[ch.id for ch in children],"t":self.time,
                   "relative_representative_gain":float((old-cost)/old),"approximate_rebuild":approximate,
                   "unrepresented_parent_support":n-len(e),"retained_bank_evidence":evidence}
            self.lineage.append({k:v for k,v in event.items() if k not in ("relative_representative_gain","retained_bank_evidence")})
            return event
        return None

    def _retire_dormant(self):
        """Explicit destructive pressure policy; IDs are never recycled."""
        p=self.params
        if not p["retire_on_pressure"]:return None
        eligible=[c for c in self.components if self.time-c.last_seen>=p["dormant_after"] and c.nbytes()>64]
        if not eligible:return None
        c=min(eligible,key=lambda q:(q.n,q.last_seen,q.id))
        self.components.remove(c)
        event={"kind":"retire","parents":[c.id],"children":[],"t":self.time,"lost_support":c.n}
        self.lineage.append(event);return event

    def observe(self,x,assignment=None):
        x=self.prepare(x);a=self.predict(x) if assignment is None else assignment
        self.time+=1
        if self.params["frozen_after"] is not None and self.time>self.params["frozen_after"]:
            return {"kind":"frozen","id":a["id"]}
        if self.params["birth_cusum"] is not None and a["score"] is not None:
            self.birth_evidence=max(0.,self.birth_evidence+a["score"]-self.params["birth_reference"]-self.params["birth_tolerance"])
        expired=[c for c in self.candidates if self.time-c.last_seen>=self.params["candidate_ttl"]]
        self.candidates=[c for c in self.candidates if c not in expired]
        retired=None
        if a["new"]:
            cap=self.params["max_components"]
            need=128+sum(v.nbytes for v in x)
            if (cap is not None and len(self.components)>=cap) or self.nbytes()+need>self.params["max_state_bytes"]:
                retired=self._retire_dormant()
        if not a["new"]:
            c=next(c for c in self.components if c.id==a["id"])
            kind="reactivate" if self.time-c.last_seen>=self.params["dormant_after"] else "reinforce"
            # Learn reliability from the pre-update assigned/alternative representatives.
            # Current prediction is already logged by the runner.
            self.update_reliability(x,c)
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
            elif c.n>=self.params["birth_support"] and (not self.components or self.params["birth_cusum"] is None or self.birth_evidence>=self.params["birth_cusum"]) and self.promote(c):
                event={"kind":"birth","id":c.id};self.birth_evidence=0.
            else: event={"kind":"candidate","id":None}
        event["expired_candidates"]=[c.id for c in expired]
        if retired is not None:event["retire"]=retired
        if self.params["birth_cusum"] is not None:event["birth_evidence"]=self.birth_evidence
        archive=self.params["archive_after"]
        if archive is not None:
            compressed=[]
            for q in self.components:
                if self.time-q.last_seen>=archive and len(q.examples)>1:
                    q.examples=[q.examples[q.medoid]];q.medoid=0;q.residuals=[];compressed.append(q.id)
            event["compressed_dormant"]=compressed
        if self.params["fusion_mode"]=="adaptive_margin":event["view_weights"]=self.weights().tolist()
        elif self.params["fusion_mode"]=="local_margin" and event["id"] is not None:
            event["view_weights"]=self.weights(next(q for q in self.components if q.id==event["id"])).tolist()
        merged=self._merge()
        if merged:
            event["merge"]=merged
            if event["id"]==merged["retired"]: event["id"]=merged["survivor"]
        split=self._split()
        if split:
            event["split"]=split
            if event["id"] in split["parents"]:
                event["id"]=min((c for c in self.components if c.id in split["children"]),key=lambda c:self.score(x,c)).id
        assert self.nbytes()<=self.params["max_state_bytes"]
        return event

    def snapshot(self):
        def save(c):
            return {"id":c.id,"examples":[[v.tolist() for v in e] for e in c.examples],
                    "medoid":c.medoid,"n":c.n,"last_seen":c.last_seen,"residuals":c.residuals,"birth_time":c.birth_time,"reliability":c.reliability}
        return {"params":self.params,"time":self.time,"next_id":self.next_id,"next_candidate":self.next_candidate,
                "rejected":self.rejected,"components":[save(c) for c in self.components],
                "candidates":[save(c) for c in self.candidates],"aliases":self.aliases,"lineage":self.lineage,
                "view_reliability":self.view_reliability.tolist(),"fusion_updates":self.fusion_updates,"birth_evidence":self.birth_evidence}

    @classmethod
    def restore(cls,state):
        model=cls(**state["params"])
        def load(c):
            return Representative(c["id"],[tuple(np.asarray(v,float) for v in e) for e in c["examples"]],
                                  c["medoid"],c["n"],c["last_seen"],c.get("residuals",[]),c.get("birth_time",0),c.get("reliability",[]))
        for name in ("time","next_id","next_candidate","rejected","aliases"): setattr(model,name,state[name])
        model.lineage=state.get("lineage",[])
        model.view_reliability=np.array(state.get("view_reliability",[0.]*len(model.methods)),float)
        model.fusion_updates=state.get("fusion_updates",0)
        model.birth_evidence=state.get("birth_evidence",0.)
        model.components=[load(c) for c in state["components"]]
        model.candidates=[load(c) for c in state["candidates"]]
        if model.nbytes()>model.params["max_state_bytes"]: raise ValueError("Checkpoint over budget")
        return model
