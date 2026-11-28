"""Optional native River clusterer adapters with bounded replay checkpoints.

The underlying algorithms are upstream River implementations. Checkpoints
store numeric input history and replay it, not executable pickle payloads.
The resulting finite-horizon adapter is deliberately distinct from the
repository's long-horizon bounded sufficient-statistic controls.
"""
import copy,pickle
from importlib.metadata import version
import numpy as np
from .utils import vector

class NativeStream:
    MODES=("denstream","dbstream","clustream")
    def __init__(self,mode="denstream",native_params=None,max_updates=4096,max_state_bytes=268435456,seed=42):
        if mode not in self.MODES or max_updates<1 or max_state_bytes<1024:raise ValueError("Invalid finite native stream capacity")
        from river import cluster
        params=dict(native_params or {})
        if mode=="clustream":
            if params.get("seed",seed) is None:raise ValueError("Deterministic native seed required")
            params.setdefault("seed",seed)
        cls={"denstream":cluster.DenStream,"dbstream":cluster.DBSTREAM,"clustream":cluster.CluStream}[mode]
        self.params=dict(mode=mode,native_params=params,max_updates=max_updates,max_state_bytes=max_state_bytes,seed=seed)
        self.model=cls(**params);self.version=version("river");self.history=[];self.time=0;self.dimension=None;self.rejected=0;self._ids=[]
        if self.nbytes()>max_state_bytes:raise MemoryError("Native state cap")
    @property
    def components(self):return list(self._ids)
    @staticmethod
    def model_bytes(model):
        # Serialization size is a reproducible proxy, not RAM or allocator
        # peak. Pickle is used only for sizing locally created objects,
        # never read from a checkpoint or external source.
        return len(pickle.dumps(model,protocol=5))
    def nbytes(self):return 128+self.model_bytes(self.model)+sum(64+x.nbytes for x in self.history)+8*len(self._ids)
    def prepare(self,x):
        x=vector(x)
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        return x
    def _dict(self,x):return dict(enumerate(map(float,x)))
    def _query(self,model,x):
        q=copy.deepcopy(model);mode=self.params["mode"]
        if mode=="denstream" and (not q.initialized or not q.p_micro_clusters):return None,[]
        if mode=="clustream" and not q.centers:return None,[]
        if mode=="dbstream" and not q.centers:return None,[]
        j=q.predict_one(self._dict(x))
        ids=sorted(map(int,q.centers))
        return int(j) if j is not None and int(j) in ids else None,ids
    def predict(self,x,allow_new=True):
        x=self.prepare(x);j,_=self._query(self.model,x)
        return {"id":j,"new":j is None,"score":None,"probabilities":None}
    def observe(self,x,assignment=None):
        x=self.prepare(x)
        if self.time>=self.params["max_updates"]:raise MemoryError("Native replay horizon exhausted")
        # Transactional update: refuse over-budget candidate state without
        # changing the existing learner or checkpoint cursor.
        m=copy.deepcopy(self.model);m.learn_one(self._dict(x));j,ids=self._query(m,x)
        size=128+self.model_bytes(m)+sum(64+a.nbytes for a in self.history)+64+x.nbytes+8*len(ids)
        if size>self.params["max_state_bytes"]:raise MemoryError("Native serialized-state/replay cap")
        self.model=m;self.history.append(x.copy());self.time+=1;self.dimension=len(x);self._ids=ids
        return {"kind":"native_update","id":j,"native_components":len(ids),"ids_are_native_snapshot_labels":True}
    def snapshot(self):
        return {"params":self.params,"river_version":self.version,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,"history":[x.tolist() for x in self.history]}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        if m.version!=s["river_version"]:raise ValueError("Native River version mismatch")
        if len(s["history"])!=s["time"]:raise ValueError("Invalid replay cursor")
        for x in s["history"]:m.observe(x)
        if m.dimension!=s["dimension"]:raise ValueError("Replay dimension mismatch")
        m.rejected=s["rejected"];return m
