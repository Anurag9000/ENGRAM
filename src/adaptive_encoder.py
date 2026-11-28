"""Causal reconstruction-trained encoder with raw exemplar memory.

The input may be a fixed externally pretrained feature vector. The learner
trains a small tanh autoencoder after each prediction and assignment. Raw
exemplars are re-encoded in current coordinates at every prediction, avoiding
stale latent prototypes. No whole-history latent sufficient statistics are
claimed. This is a controlled adaptive branch, not backbone fine-tuning.
"""
from dataclasses import dataclass
import numpy as np
from .utils import vector

@dataclass
class RawBank:
    id:int
    n:int
    examples:np.ndarray
    last_seen:int
    def nbytes(self):return 128+self.examples.nbytes

class AdaptiveEncoder:
    MODES=("adaptive_autoencoder_engram",)
    def __init__(self,mode="adaptive_autoencoder_engram",latent=16,lr=.001,gradient_clip=1.,
                 penalty=.5,exemplar_weight=.15,exemplars=5,seed=42,max_dimension=1024,
                 max_state_bytes=268435456,train_encoder=True,replay=0):
        if mode not in self.MODES or min(latent,exemplars,max_dimension)<1 or lr<=0 or gradient_clip<=0 or penalty<0 or not 0<=exemplar_weight<=1 or replay<0 or max_state_bytes<128:
            raise ValueError("Invalid adaptive encoder")
        self.params=dict(mode=mode,latent=latent,lr=lr,gradient_clip=gradient_clip,penalty=penalty,
            exemplar_weight=exemplar_weight,exemplars=exemplars,seed=seed,max_dimension=max_dimension,
            max_state_bytes=max_state_bytes,train_encoder=train_encoder,replay=replay)
        self.components=[];self.time=0;self.dimension=None;self.rejected=0;self.weights=None
    def nbytes(self):
        return 128+sum(c.nbytes() for c in self.components)+(0 if self.weights is None else sum(w.nbytes for w in self.weights))
    def prepare(self,x):
        x=vector(x)
        if len(x)>self.params["max_dimension"] or self.dimension not in (None,len(x)):
            raise ValueError("Adaptive encoder dimension exceeds cap or changed")
        return x
    def _initial(self,d):
        k=self.params["latent"]
        if 128+8*(2*d*k+d+k)>self.params["max_state_bytes"]:raise MemoryError("Autoencoder exceeds budget")
        rng=np.random.default_rng(self.params["seed"])
        return [rng.normal(0,1/np.sqrt(d),(d,k)),np.zeros(k),rng.normal(0,1/np.sqrt(k),(k,d)),np.zeros(d)]
    def encode(self,x,w=None):
        w=self.weights if w is None else w
        return np.tanh(x@w[0]+w[1])
    def _scores(self,x):
        z=self.encode(x);out=[];w=self.params["exemplar_weight"]
        for c in self.components:
            e=self.encode(c.examples)
            # Medoid in current encoded coordinates, not the old latent basis.
            d=((e[:,None,:]-e[None,:,:])**2).sum(2)
            medoid=int(np.argmin(d.sum(0)))
            q=((e-z)**2).sum(1)
            out.append(float((1-w)*q[medoid]+w*q.min()))
        return out
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if not self.components:return {"id":None,"new":True,"score":None,"probabilities":None}
        scores=self._scores(x);j=int(np.argmin(scores))
        new=bool(allow_new and scores[j]>self.params["penalty"])
        return {"id":None if new else self.components[j].id,"new":new,"score":scores[j],"probabilities":None}
    def _train(self,x,w):
        z=self.encode(x,w);prediction=z@w[2]+w[3];delta=prediction-x
        loss=float(np.mean(delta**2))
        dr=2*delta/np.prod(delta.shape)
        dh=(dr@w[2].T)*(1-z*z)
        grads=[x.T@dh,dh.sum(0),z.T@dr,dr.sum(0)]
        norm=np.sqrt(sum(np.sum(g*g) for g in grads))
        if not np.isfinite(loss) or not np.isfinite(norm):raise FloatingPointError("Nonfinite reconstruction update")
        scale=self.params["lr"]*min(1,self.params["gradient_clip"]/max(norm,1e-300))
        new=[a-scale*g for a,g in zip(w,grads)]
        if not all(np.isfinite(a).all() for a in new):raise FloatingPointError("Nonfinite encoder weights")
        return new,loss
    def observe(self,x,assignment=None):
        x=self.prepare(x);p=self.params
        a=self.predict(x) if assignment is None else assignment
        w=self._initial(len(x)) if self.weights is None else self.weights
        # The replay set consists only of previously retained raw vectors.
        batch=[x]
        if p["replay"] and self.components:
            rng=np.random.default_rng(np.random.SeedSequence([p["seed"],self.time,1]))
            sizes=np.array([len(c.examples) for c in self.components])
            ends=np.cumsum(sizes)
            for i in rng.choice(int(ends[-1]),size=min(p["replay"],int(ends[-1])),replace=False):
                j=int(np.searchsorted(ends,i,side="right"))
                batch.append(self.components[j].examples[i-(ends[j-1] if j else 0)])
        batch=np.stack(batch)
        if p["train_encoder"]:new_weights,loss=self._train(batch,w)
        else:new_weights=w;loss=float(np.mean((self.encode(batch,w)@w[2]+w[3]-batch)**2))
        # Decide memory using the pre-update encoder. Commit weights only after
        # the assignment, with no change to already returned predictions.
        current_bytes=128+sum(v.nbytes for v in w)+sum(c.nbytes() for c in self.components)
        if a["new"]:
            c=RawBank(len(self.components),1,x[None,:].copy(),self.time+1)
            if current_bytes+c.nbytes()>p["max_state_bytes"]:
                self.rejected+=1;event={"kind":"capacity_reject","id":None}
            else:self.components.append(c);event={"kind":"birth","id":c.id}
        else:
            c=self.components[a["id"]];candidate=c.examples
            if len(candidate)<p["exemplars"] and current_bytes+x.nbytes<=p["max_state_bytes"]:
                candidate=np.concatenate([candidate,x[None,:]])
            elif len(candidate):
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],c.id,c.n]))
                j=int(rng.integers(c.n+1))
                if j<len(candidate):
                    candidate=candidate.copy();candidate[j]=x
            c.examples=candidate;c.n+=1;c.last_seen=self.time+1
            event={"kind":"reinforce","id":c.id}
        self.weights=new_weights;self.dimension=len(x);self.time+=1
        assert self.nbytes()<=p["max_state_bytes"]
        event.update(reconstruction_loss=loss,replayed=len(batch)-1,encoder_updated=bool(p["train_encoder"]))
        return event
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
            "weights":None if self.weights is None else [w.tolist() for w in self.weights],
            "components":[{"id":c.id,"n":c.n,"examples":c.examples.tolist(),"last_seen":c.last_seen} for c in self.components]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.weights=None if s["weights"] is None else [np.array(w,float) for w in s["weights"]]
        m.components=[RawBank(c["id"],c["n"],np.array(c["examples"],float),c["last_seen"]) for c in s["components"]]
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint over budget")
        return m
