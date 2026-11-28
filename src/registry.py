"""Compact registry with explicit object kinds and implementation coverage."""
from dataclasses import dataclass
from . import divergences as d,statistics as s,representations as r,interactions as i
from .utils import unit
import numpy as np

@dataclass(frozen=True)
class Method:
    id:str
    family:str
    inputs:tuple
    output:str
    function:object=None
    status:str="implemented_unverified"
    mode:str="stateless"
    note:str=""

METHODS={}
def register(id,family,inputs,output,function=None,status="implemented_unverified",mode="stateless",note=""):
    if id in METHODS: raise ValueError("Duplicate method")
    METHODS[id]=Method(id,family,tuple(inputs),output,function,status,mode,note)

for name,fn in [("l2",d.l2),("l2sq",d.l2sq),("l1",d.l1),("cosine",d.cosine),("angular",d.angular)]:
    register("dist."+name,"distance",("vector","vector"),"scalar",fn)
for name in ("kl","js","hellinger","tv"):
    register("dist."+name,"distance",("probability","probability"),"scalar",getattr(d,name))
for name in ("wasserstein1","ks"):
    register("dist."+name,"distance",("scalar_sample","scalar_sample"),"scalar",getattr(d,name))
for name in ("mmd2","energy2","sliced_wasserstein"):
    register("dist."+name,"distance",("empirical_set","empirical_set"),"scalar",getattr(d,name))
register("dist.bures2","distance",("psd","psd"),"scalar",d.bures2)
register("dist.log_euclidean","distance",("spd","spd"),"scalar",d.log_euclidean)
register("dist.principal_angles","distance",("subspace","subspace"),"scalar",d.principal_angles)
register("dist.dtw","distance",("sequence","sequence"),"scalar",d.dtw)
register("stat.covariance","statistic",("empirical_set",),"psd",s.covariance)
register("stat.gram","statistic",("empirical_set",),"psd",s.gram)
register("stat.spectral_entropy","statistic",("matrix",),"scalar",s.spectral_entropy)
register("stat.effective_rank","statistic",("matrix",),"scalar",s.effective_rank)
register("stat.entropy","statistic",("probability",),"scalar",s.entropy)
register("stat.summary","statistic",("empirical_set",),"summary",s.summary)
register("interaction.cross_covariance","interaction",("paired_matrix","paired_matrix"),"matrix",i.cross_covariance)
register("interaction.linear_cka","interaction",("paired_matrix","paired_matrix"),"scalar",i.linear_cka)
register("transform.identity","transform",("vector",),"vector",lambda x:x)
register("transform.unit","transform",("vector",),"vector",unit)
register("transform.random_projection","transform",("vector",),"vector",r.random_projection)
register("transform.countsketch","transform",("vector",),"vector",r.countsketch)
register("transform.abs","transform",("vector",),"vector",np.abs)
register("transform.norm","transform",("vector",),"vector",lambda x:np.array([np.linalg.norm(x)]))
register("transform.summary","transform",("vector",),"vector",lambda x:np.r_[np.mean(x),np.std(x),np.quantile(x,[.05,.25,.5,.75,.95])])
for name in ("dp_means","hybrid","dp_gmm","dp_vmf"):
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online")
for name in ("kmeans","minibatch_kmeans","dbscan","optics","mean_shift","birch","agglomerative","spectral","affinity_propagation","gmm","bayesian_gmm"):
    register("offline."+name,"cluster",("empirical_set",),"partition",mode="offline")
for name in ("activation","preactivation","parameter_gradient","input_gradient","jvp","hvp","dinov2_fused_4608"):
    register("obs."+name,"observable",("model","input"),"tensor",mode="probe")
for name in ("denstream","dbstream","clustream","clustree","dp_student","pitman_yor","hdp_hmm","deepcluster","swav","hdbscan","online_kmeans","online_gmm","spectral_online"):
    register("cluster."+name,"cluster",("vector",),"assignment",status="planned",mode="not_available")
for name in ("renyi","tsallis","sinkhorn","gromov_wasserstein","graph_edit","persistence_bottleneck","conditional_mmd","fisher","kernel_stein"):
    register("dist."+name,"distance",(),"unknown",status="planned",mode="not_available")

def resolve(id,family=None):
    if id not in METHODS: raise ValueError("Unknown method: "+id)
    m=METHODS[id]
    if family and m.family!=family: raise ValueError("Wrong family: "+id)
    if m.status=="planned": raise ValueError("Not implemented: "+id)
    return m

def rows(family=None):
    return [{"id":m.id,"family":m.family,"inputs":m.inputs,"output":m.output,
             "status":m.status,"mode":m.mode,"note":m.note} for m in METHODS.values()
            if not family or m.family==family]
