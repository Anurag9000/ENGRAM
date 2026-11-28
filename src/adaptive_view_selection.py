"""Causal budgeted view acquisition and masked representative clustering.

The anchor is always acquired, optional views are chosen from past
pre-update agreement margins and periodically explored. Costs are declared
relative units, not measured GPU time. Missing views provide no evidence;
no synthetic imputation or semantic supervision is used.
"""
from dataclasses import dataclass
import copy
import numpy as np
from .registry import resolve
from .views import finite

@dataclass
class Component:
    id:int
    banks:list
    n:int=0

class AdaptiveViewEngram:
    MODES=("adaptive_view_selection",)
    def __init__(self,views,penalty=.5,exemplars=3,view_costs=None,max_active_views=2,
                 max_view_cost=3.,explore_every=3,quality_rate=.1,cost_penalty=.02,
                 min_utility=0.,max_components=128,max_state_bytes=268435456,
                 mode="adaptive_view_selection"):
        n=len(views)
        if n<1 or mode not in self.MODES:raise ValueError("Adaptive views required")
        costs=np.ones(n) if view_costs is None else np.asarray(view_costs,float)
        weights=np.asarray([v.get("weight",1.) for v in views],float)
        scales=np.asarray([v.get("scale",1.) for v in views],float)
        vals=[penalty,max_view_cost,quality_rate,cost_penalty,min_utility]
        if (costs.shape!=(n,) or not np.isfinite(costs).all() or np.any(costs<=0)
            or not np.isfinite(weights).all() or np.any(weights<0) or weights[0]<=0
            or not np.isfinite(scales).all() or np.any(scales<=0)
            or not np.isfinite(vals).all() or penalty<0 or max_view_cost<costs[0]
            or not 0<quality_rate<=1 or cost_penalty<0
            or int(exemplars)!=exemplars or exemplars<1
            or int(max_active_views)!=max_active_views or max_active_views<1
            or int(explore_every)!=explore_every or explore_every<1
            or int(max_components)!=max_components or max_components<1 or max_state_bytes<256):
            raise ValueError("Invalid adaptive view policy")
        self.params=dict(mode=mode,views=copy.deepcopy(views),penalty=penalty,exemplars=int(exemplars),
                         view_costs=costs.tolist(),max_active_views=int(max_active_views),max_view_cost=max_view_cost,
                         explore_every=int(explore_every),quality_rate=quality_rate,cost_penalty=cost_penalty,
                         min_utility=min_utility,max_components=int(max_components),max_state_bytes=max_state_bytes)
        self.costs=costs;self.weights=weights;self.scales=scales
        self.methods=[resolve(v["distance"],"distance").function for v in views]
        self.quality=np.zeros(n);self.quality_count=np.zeros(n,dtype=np.int64)
        self.acquired=np.zeros(n,dtype=np.int64)
        self.components=[];self.time=0;self.next_id=0;self.rejected=0
        if self.nbytes()>max_state_bytes:raise ValueError("View policy exceeds byte budget")
    def nbytes(self):
        return (256+24*len(self.methods)+sum(128+64*len(c.banks)+
            sum(64+a.nbytes for bank in c.banks for a in bank) for c in self.components))
    def selected_indices(self,explore=True):
        p=self.params;selected=[0];cost=float(self.costs[0])
        choices=[i for i in range(1,len(self.methods)) if self.weights[i]>0 and
                 cost+self.costs[i]<=p["max_view_cost"]]
        def add(i):
            nonlocal cost
            if i not in selected and len(selected)<p["max_active_views"] and cost+self.costs[i]<=p["max_view_cost"]+1e-12:
                selected.append(i);cost+=float(self.costs[i])
        if explore and choices and self.time%p["explore_every"]==0:
            add(choices[(self.time//p["explore_every"])%len(choices)])
        utility=self.quality-p["cost_penalty"]*self.costs
        for i in sorted(choices,key=lambda i:(-utility[i],i)):
            if utility[i]>=p["min_utility"]:add(i)
        return tuple(sorted(selected))
    def _prepare(self,x,ids):
        if len(x)!=len(self.methods):raise ValueError("View count changed")
        if any(x[i] is None for i in ids):raise ValueError("Selected view not acquired")
        return {i:finite(x[i]) for i in ids}
    def _distance(self,i,x,y):
        v=self.params["views"][i]
        d=float(self.methods[i](x,y,**v.get("params",{})))/self.scales[i]
        if not np.isfinite(d) or d< -1e-8:raise ValueError("Invalid view discrepancy")
        return max(0.,d)
    def _per_view(self,c,x):
        return {i:min(self._distance(i,a,b) for b in c.banks[i])
                for i,a in x.items() if c.banks[i]}
    def _score(self,d):
        if 0 not in d:raise ValueError("Component missing anchor")
        return float(sum(self.weights[i]*v for i,v in d.items())/sum(self.weights[i] for i in d))
    def predict(self,x,allow_new=True):
        ids=self.selected_indices(explore=allow_new);x=self._prepare(x,ids)
        if not self.components:return dict(id=None,new=True,score=None,probabilities=None)
        scored=[(self._score(self._per_view(c,x)),c.id) for c in self.components]
        score,j=min(scored);new=bool(allow_new and score>self.params["penalty"])
        return dict(id=None if new else j,new=new,score=score,probabilities=None)
    def _learn_quality(self,x):
        # Independent anchor decision, based only on pre-update banks.
        if len(self.components)<2:return
        distances=[self._per_view(c,x) for c in self.components]
        j=min(range(len(distances)),key=lambda i:(distances[i][0],self.components[i].id))
        for i in x:
            if i not in distances[j]:continue
            others=[d[i] for k,d in enumerate(distances) if k!=j and i in d]
            if not others:continue
            a=distances[j][i];b=min(others)
            margin=(b-a)/(a+b+1e-12)
            r=self.params["quality_rate"]
            self.quality[i]=(1-r)*self.quality[i]+r*margin
            self.quality_count[i]+=1
    def _append(self,c,i,a):
        bank=c.banks[i];extra=64+a.nbytes
        if len(bank)>=self.params["exemplars"]:extra-=64+bank[0].nbytes
        if self.nbytes()+extra>self.params["max_state_bytes"]:return False
        if len(bank)>=self.params["exemplars"]:bank.pop(0)
        bank.append(a.copy());return True
    def observe(self,x,assignment=None):
        ids=self.selected_indices();values=self._prepare(x,ids)
        p=self.params
        decision=self.predict(x) if assignment is None else assignment
        self._learn_quality(values)
        self.acquired[list(ids)]+=1;self.time+=1
        details=dict(selected_views=[p["views"][i]["id"] for i in ids],view_count=len(ids),
                     declared_cost=float(self.costs[list(ids)].sum()),quality=self.quality.tolist())
        if decision["new"]:
            need=128+64*len(self.methods)+64+values[0].nbytes
            if len(self.components)>=p["max_components"] or self.nbytes()+need>p["max_state_bytes"]:
                self.rejected+=1;return dict(kind="capacity_reject",id=None,**details)
            c=Component(self.next_id,[[] for _ in self.methods]);self.next_id+=1
            self.components.append(c);kind="birth"
        else:
            c=next((c for c in self.components if c.id==decision["id"]),None)
            if c is None:raise ValueError("Unknown assignment")
            kind="reinforce"
        skipped=[p["views"][i]["id"] for i,a in values.items() if not self._append(c,i,a)]
        c.n+=1
        assert c.banks[0] and self.nbytes()<=p["max_state_bytes"]
        return dict(kind=kind,id=c.id,skipped_storage=skipped,**details)
    def snapshot(self):
        return dict(params=copy.deepcopy(self.params),time=self.time,next_id=self.next_id,rejected=self.rejected,
                    quality=self.quality.tolist(),quality_count=self.quality_count.tolist(),acquired=self.acquired.tolist(),
                    components=[dict(id=c.id,n=c.n,banks=[[a.tolist() for a in bank] for bank in c.banks]) for c in self.components])
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","next_id","rejected"):setattr(m,k,s[k])
        m.quality=np.asarray(s["quality"],float)
        m.quality_count=np.asarray(s["quality_count"],dtype=np.int64)
        m.acquired=np.asarray(s["acquired"],dtype=np.int64)
        n=len(m.methods)
        if (any(a.shape!=(n,) for a in (m.quality,m.quality_count,m.acquired))
            or not np.isfinite(m.quality).all() or np.any(m.quality_count<0) or np.any(m.acquired<0)):
            raise ValueError("Invalid adaptive policy checkpoint")
        m.components=[Component(c["id"],[[finite(a) for a in b] for b in c["banks"]],c["n"]) for c in s["components"]]
        if (m.nbytes()>m.params["max_state_bytes"] or len(m.components)>m.params["max_components"] or
            any(len(c.banks)!=n or not c.banks[0] or any(len(b)>m.params["exemplars"] for b in c.banks) for c in m.components)):
            raise ValueError("Invalid adaptive banks checkpoint")
        return m
