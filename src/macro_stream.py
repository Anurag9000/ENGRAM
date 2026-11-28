"""Causal micro/macro hierarchy with stable snapshot IDs and bounded state."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .stream_density import DensityStream
from .utils import vector

class MacroStream:
    MODES=("micro_macro","online_hierarchy_cf","optics_buffer")
    def __init__(self,mode="micro_macro",maintenance=20,k=5,epsilon=.5,max_microclusters=128,
                 max_state_bytes=268435456,buffer_size=128,min_samples=5,xi=.05):
        if mode not in self.MODES or min(maintenance,k,max_microclusters,buffer_size,min_samples)<1 or min_samples<2 or epsilon<=0 or not 0<xi<1 or max_state_bytes<512:raise ValueError("Invalid macro stream")
        self.params=dict(mode=mode,maintenance=maintenance,k=k,epsilon=epsilon,max_microclusters=max_microclusters,max_state_bytes=max_state_bytes,buffer_size=buffer_size,min_samples=min_samples,xi=xi)
        self.inner=DensityStream(mode="clustream_micro",max_microclusters=max_microclusters,initial_radius=epsilon,max_state_bytes=max_state_bytes//2)
        self.time=0;self.dimension=None;self.rejected=0;self.bank=[];self.groups={};self.next_group=0
    @property
    def components(self):return sorted(set(self.groups.values()))
    def nbytes(self):
        return 128+self.inner.nbytes()+sum(64+x.nbytes for _,x in self.bank)+48*len(self.groups)
    def prepare(self,x):
        x=vector(x);p=self.params
        if self.dimension not in (None,len(x)):raise ValueError("Dimension changed")
        if p["mode"]=="optics_buffer":
            if 128+self.inner.nbytes()+p["buffer_size"]*(112+x.nbytes)>p["max_state_bytes"]:raise MemoryError("Buffer cap")
        elif 128+p["max_state_bytes"]//2+48*p["max_microclusters"]>p["max_state_bytes"]:raise MemoryError("Macro metadata reserve")
        return x
    def representatives(self):
        if self.params["mode"]=="optics_buffer":return self.bank
        return [(c.id,c.mean) for c in self.inner.components]
    def predict(self,x,allow_new=True):
        x=self.prepare(x);a=self.representatives()
        if not a:return {"id":None,"new":True,"score":None,"probabilities":None}
        d,j=min((float(np.linalg.norm(x-z)),j) for j,z in a)
        new=bool(allow_new and d>self.params["epsilon"])
        return {"id":None if new else self.groups.get(j),"new":new,"score":d,"probabilities":None}
    def maintain(self):
        from sklearn.cluster import KMeans,OPTICS
        from scipy.cluster.hierarchy import linkage,cut_tree
        a=self.representatives();p=self.params
        if not a:self.groups={};return
        ids=[j for j,_ in a];x=np.stack([z for _,z in a]);n=len(x)
        if p["mode"]=="optics_buffer":
            if n<p["min_samples"]:labels=np.full(n,-1)
            else:labels=OPTICS(min_samples=p["min_samples"],xi=p["xi"]).fit_predict(x)
        elif p["mode"]=="online_hierarchy_cf":
            labels=np.zeros(n,int) if n==1 else cut_tree(linkage(x,method="ward"),n_clusters=min(n,p["k"])).ravel()
        else:
            w=np.array([c.mass for c in self.inner.components])
            k=min(n,p["k"],len(np.unique(x,axis=0)))
            labels=KMeans(k,n_init=5,random_state=0).fit(x,sample_weight=w).labels_
        # Match previous stable group identities to new groups by overlap
        # in retained microcluster or sample IDs. Never recycle retired IDs.
        old=sorted(set(self.groups.values()));new=sorted(set(map(int,labels))-{ -1})
        votes=np.zeros((len(old),len(new)),int)
        for i,j in zip(ids,labels):
            if i in self.groups and j>=0:votes[old.index(self.groups[i]),new.index(int(j))]+=1
        mapping={}
        if votes.size:
            r,c=linear_sum_assignment(-votes)
            mapping={new[b]:old[a] for a,b in zip(r,c) if votes[a,b]>0}
        for j in new:
            if j not in mapping:mapping[j]=self.next_group;self.next_group+=1
        self.groups={i:mapping[int(j)] for i,j in zip(ids,labels) if j>=0}
    def observe(self,x,assignment=None):
        x=self.prepare(x);self.dimension=len(x);self.time+=1;p=self.params
        if p["mode"]=="optics_buffer":
            j=self.time-1;self.bank.append((j,x.copy()));self.bank=self.bank[-p["buffer_size"]:]
            e={"kind":"buffer_insert","id":j}
        else:e=self.inner.observe(x)
        previous=set(self.groups.values())
        live={j for j,_ in self.representatives()}
        self.groups={j:k for j,k in self.groups.items() if j in live}
        if self.time%p["maintenance"]==0:self.maintain()
        assert self.nbytes()<=p["max_state_bytes"]
        return {"kind":e["kind"],"id":self.groups.get(e["id"]),"micro_id":e["id"],"retired_groups":sorted(previous-set(self.groups.values()))}
    def snapshot(self):
        return {"params":self.params,"time":self.time,"dimension":self.dimension,"rejected":self.rejected,"next_group":self.next_group,
                "inner":self.inner.snapshot(),"bank":[[j,x.tolist()] for j,x in self.bank],"groups":sorted([j,k] for j,k in self.groups.items())}
    @classmethod
    def restore(cls,s):
        m=cls(**s["params"])
        for k in ("time","dimension","rejected","next_group"):setattr(m,k,s[k])
        m.inner=DensityStream.restore(s["inner"]);m.bank=[(j,np.array(x,float)) for j,x in s["bank"]];m.groups=dict(s["groups"])
        if m.nbytes()>m.params["max_state_bytes"]:raise MemoryError("Checkpoint cap")
        return m
