"""Cold-start causal learner. No semantic labels accepted by this module."""
from dataclasses import dataclass, field
import numpy as np
from scipy.special import logsumexp
from .statistics import Moments
from .utils import vector,unit
from .mixtures import nig_predictive,vmf_predictive,nig_predictive_many
from .memory import select_bank

@dataclass
class Component:
    id: int
    stats: Moments
    examples: list = field(default_factory=list)
    last_seen: int = 0

    def nbytes(self):
        # Explicit numeric state budget, not a claim of exact Python heap size.
        return int(self.stats.mean.nbytes+self.stats.m2.nbytes+
                   sum(e.nbytes for e in self.examples)+128)

class Engram:
    MODES=("dp_means","hybrid","dp_gmm","dp_vmf","pitman_yor","spherical_dp_means")
    def __init__(self, mode="dp_means", penalty=.5, alpha=1., kappa=20.,
                 exemplar_weight=.15, exemplars=5, max_state_bytes=268435456,
                 max_components=None, m0=0., kappa0=1., a0=2., b0=1.,
                 frozen_after=None, discount=.25, allocation="map", seed=42,
                 memory_policy="central_diverse",score_batch_size=1,score_work_bytes=67108864):
        if mode not in self.MODES or penalty<0 or alpha<=0 or kappa<0 or min(kappa0,a0,b0)<=0:
            raise ValueError("Invalid clustering model or prior")
        if not 0<=discount<1 or allocation not in ("map","sample"):
            raise ValueError("Invalid discount/allocation")
        if not 0<=exemplar_weight<=1 or exemplars<0 or max_state_bytes<128:
            raise ValueError("Invalid memory/weight")
        if max_components is not None and max_components<1:
            raise ValueError("Invalid component cap")
        if memory_policy not in ("central_diverse","reservoir","boundary","density","kcenter","central"):raise ValueError("Unknown memory policy")
        if score_batch_size<1 or score_work_bytes<1:raise ValueError("Invalid score work limits")
        self.params=dict(mode=mode,penalty=penalty,alpha=alpha,kappa=kappa,
            exemplar_weight=exemplar_weight,exemplars=exemplars,max_state_bytes=max_state_bytes,
            max_components=max_components,m0=m0,kappa0=kappa0,a0=a0,b0=b0,frozen_after=frozen_after,discount=discount,allocation=allocation,seed=seed,memory_policy=memory_policy,score_batch_size=score_batch_size,score_work_bytes=score_work_bytes)
        self.components=[]
        self.time=0
        self.next_id=0
        self.dimension=None
        self.rejected=0

    def prepare(self,x):
        x=vector(x)
        if self.dimension is not None and len(x)!=self.dimension:
            raise ValueError("Feature dimension changed")
        return unit(x) if self.params["mode"] in ("dp_vmf","spherical_dp_means") else x

    def nbytes(self):
        return 128+sum(c.nbytes() for c in self.components)

    def _score(self,x,c):
        p=self.params
        if p["mode"] in ("dp_gmm","pitman_yor"):
            return nig_predictive(x,c.stats,p["m0"],p["kappa0"],p["a0"],p["b0"])
        if p["mode"]=="dp_vmf":
            return vmf_predictive(x,c.stats,p["kappa"])
        if p["mode"]=="spherical_dp_means":
            norm=np.linalg.norm(c.stats.mean)
            return float(1-np.clip(x@c.stats.mean/norm,-1,1)) if norm>0 else 1.
        d=float(np.sum((x-c.stats.mean)**2))
        if p["mode"]=="hybrid" and c.examples:
            w=p["exemplar_weight"]
            d=(1-w)*d+w*min(float(np.sum((x-e)**2)) for e in c.examples)
        return d

    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        p=self.params
        if not self.components:
            return {"id":None,"new":True,"score":None,"probabilities":None}
        if p["mode"] in ("dp_gmm","pitman_yor") and p["score_batch_size"]>1:
            scores=nig_predictive_many(x,[c.stats for c in self.components],p["m0"],p["kappa0"],p["a0"],p["b0"],p["score_batch_size"],p["score_work_bytes"])
        else:scores=np.array([self._score(x,c) for c in self.components])
        if p["mode"] in ("dp_gmm","dp_vmf","pitman_yor"):
            discount=p["discount"] if p["mode"]=="pitman_yor" else 0.
            logw=scores+np.log([c.stats.n-discount for c in self.components])
            new=self._score(x,Component(-1,Moments.empty(len(x))))+np.log(p["alpha"]+discount*len(self.components))
            allw=np.r_[logw,new] if allow_new else logw
            normal=logsumexp(allw)
            probs=np.exp(allw-normal)
            if allow_new and p["allocation"]=="sample":
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time]))
                best=int(rng.choice(len(probs),p=probs/probs.sum()))
            else: best=int(np.argmax(allw))
            isnew=best==len(self.components)
            return {"id":None if isnew else self.components[best].id,"new":isnew,
                    "score":float(-allw[best]+normal),
                    "probabilities":{str(c.id):float(probs[i]) for i,c in enumerate(self.components)},
                    "p_new":float(probs[-1]) if allow_new else 0.}
        best=int(np.argmin(scores))
        isnew=bool(allow_new and scores[best]>p["penalty"])
        return {"id":None if isnew else self.components[best].id,"new":isnew,
                "score":float(scores[best]),"probabilities":None}

    def observe(self,x,assignment=None):
        x=self.prepare(x)
        p=self.params
        a=self.predict(x) if assignment is None else assignment
        self.time+=1
        if self.dimension is None: self.dimension=len(x)
        if p["frozen_after"] is not None and self.time>p["frozen_after"]:
            return {"kind":"frozen","id":a["id"]}
        if a["new"]:
            if ((p["max_components"] is not None and len(self.components)>=p["max_components"])
                or self.nbytes()+128+2*x.nbytes>p["max_state_bytes"]):
                self.rejected+=1
                return {"kind":"capacity_reject","id":None}
            c=Component(self.next_id,Moments.empty(len(x)))
            self.next_id+=1
            self.components.append(c)
            kind="birth"
        else:
            c=next(c for c in self.components if c.id==a["id"])
            kind="reinforce"
        c.stats.add(x)
        c.last_seen=self.time
        proposed=select_bank(c.examples,x,c.stats.mean,p["exemplars"],p["memory_policy"],p["seed"]+c.id,c.stats.n)
        delta=sum(e.nbytes for e in proposed)-sum(e.nbytes for e in c.examples)
        if self.nbytes()+delta<=p["max_state_bytes"]:
            c.examples=proposed
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":kind,"id":c.id}

    def snapshot(self):
        return {"params":self.params.copy(),"time":self.time,"next_id":self.next_id,
                "dimension":self.dimension,"rejected":self.rejected,
                "components":[{"id":c.id,"n":c.stats.n,"mean":c.stats.mean.tolist(),
                 "m2":c.stats.m2.tolist(),"examples":[e.tolist() for e in c.examples],
                 "last_seen":c.last_seen} for c in self.components]}

    @classmethod
    def restore(cls,state):
        model=cls(**state["params"])
        model.time=state["time"]; model.next_id=state["next_id"]
        model.dimension=state["dimension"]; model.rejected=state["rejected"]
        for c in state["components"]:
            model.components.append(Component(c["id"],
                Moments(c["n"],np.array(c["mean"]),np.array(c["m2"])),
                [np.array(e) for e in c["examples"]],c["last_seen"]))
        if model.nbytes()>model.params["max_state_bytes"]:
            raise ValueError("Checkpoint over budget")
        return model
