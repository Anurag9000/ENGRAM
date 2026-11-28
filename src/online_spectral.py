"""Fixed-landmark Nyström online spectral embedding with causal warmup.

The first L observed vectors form the immutable landmark set. A normalized
kernel eigensystem is fitted once, then new samples receive a Nyström
extension. Online K-means in that fixed space is a fixed-K control.
No full evolving-graph eigensystem or online semantic K inference claimed.
"""
import numpy as np
from scipy.spatial.distance import cdist
from .online_controls import OnlineControl
from .utils import vector

class OnlineSpectral:
    MODES=("spectral_online_landmarks",)
    def __init__(self,mode="spectral_online_landmarks",k=5,landmarks=32,rank=5,gamma=1.,eigen_floor=1e-8,
                 max_state_bytes=268435456,max_dimension=4096):
        if mode not in self.MODES or not 1<=k<=landmarks or not 1<=rank<=landmarks or landmarks>512 or gamma<=0 or eigen_floor<=0 or max_dimension<1 or max_state_bytes<128:raise ValueError("Invalid landmark spectral control")
        self.params=dict(mode=mode,k=k,landmarks=landmarks,rank=rank,gamma=gamma,eigen_floor=eigen_floor,max_state_bytes=max_state_bytes,max_dimension=max_dimension)
        self.time=0;self.dimension=None;self.rejected=0;self.bank=[];self.degrees=None;self.basis=None
        self.inner=OnlineControl(mode="online_kmeans",k=k,max_state_bytes=max_state_bytes)
    @property
    def components(self):return self.inner.components
    def nbytes(self):
        return 128+self.inner.nbytes()+sum(x.nbytes for x in self.bank)+(0 if self.basis is None else self.basis.nbytes+self.degrees.nbytes)
    def prepare(self,x):
        x=vector(x);p=self.params
        if len(x)>p["max_dimension"] or self.dimension not in (None,len(x)):raise ValueError("Dimension cap or change")
        # Reserve full landmark, basis and fixed-K inner state in advance.
        limit=256+8*p["landmarks"]*(len(x)+p["rank"]+1)+p["k"]*(128+16*p["rank"])
        if limit>p["max_state_bytes"]:raise MemoryError("Landmark numeric state cap")
        return x
    def _fit(self):
        p=self.params;a=np.stack(self.bank);K=np.exp(-p["gamma"]*cdist(a,a,"sqeuclidean"));d=K.sum(1)
        S=K/np.sqrt(d[:,None]*d[None,:]);v,u=np.linalg.eigh(S);idx=np.argsort(v)[::-1][:p["rank"]]
        good=idx[v[idx]>p["eigen_floor"]]
        if not len(good):raise FloatingPointError("No stable landmark eigenvalues")
        # Pad rank to keep fixed output shape, zeros represent rejected modes.
        basis=np.zeros((len(a),p["rank"]));basis[:,:len(good)]=u[:,good]/v[good]
        for j in range(len(good)):
            i=np.argmax(abs(basis[:,j]));basis[:,j]*=np.sign(basis[i,j])
        self.degrees=d;self.basis=basis
    def embed(self,x):
        if self.basis is None:raise ValueError("Warmup not complete")
        x=np.atleast_2d(x);K=np.exp(-self.params["gamma"]*cdist(x,np.stack(self.bank),"sqeuclidean"))
        d=K.sum(1);z=(K/np.sqrt(np.maximum(d,1e-300)[:,None]*self.degrees[None,:]))@self.basis
        return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-15)
    def predict(self,x,allow_new=True):
        x=self.prepare(x)
        if self.basis is None:return {"id":None,"new":True,"score":None,"probabilities":None}
        return self.inner.predict(self.embed(x)[0],allow_new)
    def observe(self,x,assignment=None):
        x=self.prepare(x);self.dimension=len(x)
        if self.basis is None:
            self.bank.append(x.copy());self.time+=1
            if len(self.bank)==self.params["landmarks"]:
                self._fit()
                # Past-only landmarks initialize cluster prototypes. Their
                # historical prequential abstentions are not rewritten.
                for z in self.embed(np.stack(self.bank)):self.inner.observe(z)
                event={"kind":"landmark_fit","id":None,"landmarks":len(self.bank)}
            else:event={"kind":"landmark_warmup","id":None}
        else:
            event=self.inner.observe(self.embed(x)[0],assignment);self.time+=1
        assert self.nbytes()<=self.params["max_state_bytes"]
        return event
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,
                "bank":[x.tolist() for x in self.bank],"degrees":None if self.degrees is None else self.degrees.tolist(),
                "basis":None if self.basis is None else self.basis.tolist(),"inner":self.inner.snapshot()}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"]);m.time=s["time"];m.dimension=s["dimension"];m.rejected=s["rejected"]
        m.bank=[np.array(x,float) for x in s["bank"]];m.degrees=None if s["degrees"] is None else np.array(s["degrees"],float)
        m.basis=None if s["basis"] is None else np.array(s["basis"],float);m.inner=OnlineControl.restore(s["inner"])
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint cap")
        return m
