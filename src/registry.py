"""Compact registry with explicit object kinds and implementation coverage."""
from dataclasses import dataclass,field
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
    contract:dict=field(default_factory=dict)

METHODS={}
def register(id,family,inputs,output,function=None,status="implemented_unverified",mode="stateless",note="",contract=None):
    if id in METHODS: raise ValueError("Duplicate method")
    METHODS[id]=Method(id,family,tuple(inputs),output,function,status,mode,note,contract or {})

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
             "status":m.status,"mode":m.mode,"note":m.note,
             "callable":m.function is not None,"availability":availability(m.id),
             "optional_modules":OPTIONAL_MODULES.get(m.id,[]),"contract":method_contract(m)}
            for m in METHODS.values() if not family or m.family==family]

# Extended standalone numerical methods; registration is not evidence of validation.
from . import extended_statistics as es,extended_distances as ed
from functools import partial
for name in es.DESCRIPTIVE:
    register("stat."+name,"statistic",("scalar_sample",),"scalar",partial(es.describe,stat=name))
for name in ("gini","hoyer","topk_energy","expected_shortfall","autocorrelation","permutation_entropy"):
    register("stat."+name,"statistic",("scalar_sample",),"scalar",getattr(es,name))
for name in ("renyi_entropy","tsallis_entropy"):
    register("stat."+name,"statistic",("probability",),"scalar",getattr(es,name))
for name in ("total_correlation","dual_total_correlation","o_information","s_information"):
    register("stat."+name,"statistic",("discrete_matrix",),"scalar",getattr(es,name))
for name in es.MATRIX_STATS:
    register("matrix."+name,"statistic",("matrix",),"vector" if name in ("singular_values","eigenvalues") else "scalar",partial(es.matrix_summary,stat=name))
for name in ("gradient_conflict","gradient_cancellation"):
    register("stat."+name,"statistic",("empirical_set",),"scalar",getattr(es,name))
for name in ("mutual_information_discrete","cross_moment","correlation"):
    register("interaction."+name,"interaction",("scalar_sample","scalar_sample"),"scalar",getattr(es,name))
register("interaction.hsic","interaction",("paired_matrix","paired_matrix"),"scalar",es.hsic)
for name in ("minkowski","mahalanobis"):
    register("dist."+name,"distance",("vector","vector"),"scalar",getattr(ed,name))
for name in ("chebyshev","canberra","braycurtis","correlation","hamming","jaccard","dice"):
    register("dist."+name,"distance",("vector","vector"),"scalar",partial(ed.point,metric=name))
for name in ("aitchison","jeffreys","renyi","bhattacharyya","chi_square","triangular","cauchy_schwarz","tsallis"):
    METHODS.pop("dist."+name,None)
    register("dist."+name,"distance",("probability","probability"),"scalar",getattr(ed,name))
for name in ("cramer_von_mises","kuiper","quantile_distance","wasserstein_p"):
    register("dist."+name,"distance",("scalar_sample","scalar_sample"),"scalar",getattr(ed,name))
for name in ("hausdorff","chamfer"):
    register("dist."+name,"distance",("empirical_set","empirical_set"),"scalar",getattr(ed,name))
for name in ("affine_invariant","stein"):
    register("dist."+name,"distance",("spd","spd"),"scalar",getattr(ed,name))
register("dist.frobenius","distance",("matrix","matrix"),"scalar",ed.frobenius)
register("dist.graph_spectrum","distance",("matrix","matrix"),"scalar",ed.graph_spectrum)
register("dist.sinkhorn_cost_debiased","distance",("empirical_set","empirical_set"),"scalar",ed.sinkhorn,note="Optional POT; transport-cost convention, not entropy-inclusive divergence")
METHODS.pop("dist.persistence_bottleneck",None)
register("dist.persistence_bottleneck","distance",("persistence","persistence"),"scalar",ed.persistence_bottleneck,note="Optional persim")

register("cluster.view_medoid","cluster",("multiview",),"assignment",mode="online",note="Bounded representative-based clustering; fixed scales, delayed births and conservative representative merges")

from .baselines import ALGORITHMS
for name in ALGORITHMS:
    register("offline."+name,"cluster",("empirical_set",),"partition",mode="offline",
             note="Explicitly transductive offline comparator")
register("offline.hdbscan","cluster",("empirical_set",),"partition",mode="offline",note="sklearn or optional hdbscan")

from .online_controls import OnlineControl
for name in OnlineControl.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
             note="Fixed-K control" if name in ("online_kmeans","online_gmm") else "Cold-start dynamic control")
register("transform.sigmoid","transform",("vector",),"vector",lambda x:1/(1+np.exp(-np.clip(x,-700,700))))

# Register implemented standalone routines not yet exposed as general runner pipelines.
from . import temporal as temporal_ops, fusion as fusion_ops, hypothesis as hypothesis_ops
for name,fn in [("cusum",temporal_ops.CUSUM),("ewma",temporal_ops.EWMA),("page_hinkley",temporal_ops.PageHinkley)]:
    register("temporal."+name,"temporal",("scalar_stream",),"evidence",fn,mode="standalone")
register("fusion.weighted","fusion",("scores","weights"),"scalar",fusion_ops.weighted,mode="standalone")
register("stat.robust_standardize","statistic",("scalar","scalar_sample"),"scalar",fusion_ops.robust_standardize,mode="standalone")
for name in ("holm","bh"):
    register("test."+name,"test",("pvalues",),"pvalues",getattr(hypothesis_ops,name),mode="standalone")
register("test.two_sample","test",("scalar_sample","scalar_sample"),"test_result",hypothesis_ops.two_sample,mode="standalone")
register("test.permutation","test",("empirical_set","empirical_set"),"test_result",hypothesis_ops.permutation_test,mode="standalone")
register("interaction.conditional_mi_discrete","interaction",("scalar_sample","scalar_sample","scalar_sample"),"scalar",es.conditional_mi_discrete)
register("repr.empirical_copula","representation",("empirical_set",),"empirical_set",es.empirical_copula)
register("repr.histogram","representation",("scalar_sample",),"probability",r.histogram)
register("repr.shrink_covariance","representation",("empirical_set",),"spd",r.shrink_covariance)
register("stat.characteristic","statistic",("scalar_sample","vector"),"complex_vector",es.characteristic)
register("stat.periodogram","statistic",("sequence",),"spectral_pair",es.periodogram)
from .catalog import PLANNED
for family,groups in PLANNED.items():
    for prefix,names in groups.items():
        for name in names.split():
            id=prefix+"."+name
            if id not in METHODS:
                register(id,family,(),"unknown",status="planned",mode="not_available",
                         note="Research target only; see RESEARCH_PLAN.md")

for name in ("pitman_yor","spherical_dp_means","dp_gmm_full"):
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online")
METHODS.pop("inference.pitman_yor_allocation",None)
register("inference.pitman_yor_allocation","inference",("vector",),"assignment",mode="online",note="Sequential allocation in cluster.pitman_yor; MAP or conditional sample")

from . import advanced_statistics as advs, advanced_distances as advd
def replace_planned(id,family,inputs,output,fn,note=""):
    if id in METHODS and METHODS[id].status!="planned":raise ValueError("Already implemented "+id)
    METHODS.pop(id,None)
    register(id,family,inputs,output,fn,note=note)
for name in ("hodges_lehmann","huber","qn","sn","standardized_moment","bowley_skew","moors_kurtosis","quartile_dispersion","hhi","theil","atkinson","hill_tail","pickands_tail","sample_entropy","approximate_entropy","allan_variance"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"scalar",getattr(advs,name))
for name in ("l_moments","cumulants"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"vector",getattr(advs,name))
for name in ("differential_entropy","intrinsic_dimension"):
    replace_planned("stat."+name,"statistic",("empirical_set",),"scalar",getattr(advs,name))
for name in ("precision_matrix","ledoit_wolf"):
    replace_planned("stat."+name,"statistic",("empirical_set",),"spd" if name=="precision_matrix" else "psd",getattr(advs,name))
for name in ("spectral_gap","eigenvector_ipr","signed_curvature_mass","spectral_moments"):
    replace_planned("matrix."+name,"statistic",("vector",),"vector" if name in ("signed_curvature_mass","spectral_moments") else "scalar",getattr(advs,name))
for name in ("continuous_mi","distance_correlation","cca"):
    replace_planned("interaction."+name,"interaction",("paired_matrix","paired_matrix"),"vector" if name=="cca" else "scalar",getattr(advs,name))
replace_planned("interaction.partial_correlation","interaction",("scalar_sample","scalar_sample","paired_matrix"),"scalar",advs.partial_correlation)
replace_planned("interaction.dhsic","interaction",("paired_matrix","paired_matrix"),"scalar",advs.dhsic,note="dHSIC also accepts more than two aligned arrays directly")
for name in ("reverse_kl","chernoff","neyman_chi_square","cressie_read","amari_alpha","psi","histogram_intersection"):
    replace_planned("dist."+name,"distance",("probability","probability"),"scalar",getattr(advd,name))
for name in ("beta_divergence","itakura_saito","footrule","kendall_distance"):
    replace_planned("dist."+name,"distance",("vector","vector"),"scalar",getattr(advd,name))
for name in ("spectral_wasserstein","graph_heat","procrustes"):
    replace_planned("dist."+name,"distance",("matrix","matrix"),"scalar",getattr(advd,name))
for name in ("grassmann","projector","chordal"):
    replace_planned("dist."+name,"distance",("subspace","subspace"),"scalar",getattr(advd,name))
for name in ("logdet","von_neumann"):
    replace_planned("dist."+name,"distance",("spd","spd"),"scalar",getattr(advd,name))
for name in ("max_sliced_wasserstein","frechet"):
    replace_planned("dist."+name,"distance",("empirical_set","empirical_set"),"scalar",getattr(advd,name))
for name in ("levenshtein","functional_lp","sobolev"):
    replace_planned("dist."+name,"distance",("sequence","sequence"),"scalar",getattr(advd,name))
replace_planned("dist.characteristic_distance","distance",("scalar_sample","scalar_sample"),"scalar",advd.characteristic_distance)
replace_planned("dist.persistence_wasserstein","distance",("persistence","persistence"),"scalar",advd.persistence_wasserstein,"Optional persim")

from . import sequential as seq
for name in ("bocpd","mosum","kernel_change","energy_change","hotelling","sprt","shiryaev","shiryaev_roberts"):
    cls=seq.BOCPD if name=="bocpd" else partial(seq.GaussianLR,method=name) if name in ("sprt","shiryaev","shiryaev_roberts") else partial(seq.WindowEvidence,method=name)
    replace_planned("temporal."+name,"temporal",("scalar_stream",),"evidence",cls,note="Causal evidence score; independent finite-horizon threshold calibration")
register("temporal.kswin_fixed","temporal",("scalar_stream",),"evidence",partial(seq.WindowEvidence,method="kswin_fixed"),note="Adjacent fixed windows, not exact KSWIN")

from . import neural_geometry as ng
for name in ("hessian_trace","hessian_spectrum","integrated_gradients","activation_gradient"):
    replace_planned("obs."+name,"observable",("model","input"),"tensor",getattr(ng,name),note="Standalone derivative helper; DINO view adapter also available")
replace_planned("obs.preactivation_gradient","observable",("model","input"),"tensor",partial(ng.activation_gradient,pre=True))
replace_planned("obs.gradient_times_activation","observable",("model","input"),"tensor",lambda a,g:a*g,note="DINO view adapter; standalone multiplication")
replace_planned("obs.model_fisher","observable",("logits_function","input"),"matrix",ng.model_fisher,note="Exact categorical Fisher on capped input coordinates; not general parameter Fisher")
replace_planned("obs.empirical_gradient_second_moment","observable",("gradient_rows",),"matrix",ng.empirical_gradient_second_moment)
replace_planned("obs.perturbation_response","observable",("model","input"),"tensor",None,note="DINO view adapter")
register("obs.jacobian_frobenius","observable",("model","input"),"tensor",ng.jacobian_frobenius2)

from .particle_mixture import ParticleMixture
replace_planned("inference.particle_filter","inference",("vector",),"posterior",ParticleMixture,note="Fully adapted sequential importance/resampling over partitions")
replace_planned("cluster.smc","cluster",("vector",),"posterior",ParticleMixture,note="Separate particles runner; no cross-particle semantic ID alignment")

from .selection import nondominated
replace_planned("search.pareto_promotion","search",("metric_rows",),"pareto_front",nondominated,note="Offline Pareto ranking of completed matched runs; not adaptive scheduling")

METHODS.pop("fusion.adaptive_reliability",None)
register("fusion.adaptive_reliability","fusion",("multiview",),"weights",mode="online",note="ViewEngram global EMA of pre-update assignment/alternative margins; heuristic, no labels")

from . import graph_transport as gt
for name in ("sinkhorn","gromov_wasserstein","fused_gromov_wasserstein","partial_ot","unbalanced_ot"):
    replace_planned("dist."+name,"distance",("empirical_set","empirical_set"),"scalar",getattr(gt,name),
        note="Optional POT; local/regularized transport solver; unbalanced_ot returns ground cost")
for name in ("netlsd","deltacon","graph_edit"):
    replace_planned("dist."+name,"distance",("matrix","matrix"),"scalar",getattr(gt,name),
        note="Graph edit may return timeout upper bound" if name=="graph_edit" else "Graph adjacency input")
replace_planned("dist.wl_kernel","distance",("matrix","matrix"),"scalar",gt.wl_distance,note="Kernel-induced distance; raw WL similarity in graph_transport.wl_kernel")
register("kernel.wl","kernel",("matrix","matrix"),"scalar",gt.wl_kernel)
replace_planned("repr.knn_graph","representation",("empirical_set",),"matrix",gt.knn_graph)
replace_planned("stat.graph_degree","statistic",("matrix",),"vector",gt.graph_degree)
replace_planned("stat.betti","statistic",("persistence",),"vector",gt.betti)
replace_planned("stat.persistence_entropy","statistic",("persistence",),"scalar",gt.persistence_entropy)
for name in ("persistence_landscape","persistence_image"):
    replace_planned("repr."+name,"representation",("persistence",),"vector",getattr(gt,name))

from .stream_density import DensityStream
for name in DensityStream.MODES:
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
        note="Cold-start DenStream adaptation" if name=="denstream_cold" else "CluStream-inspired online microcluster stage only")

from . import dependence as dep, more_distances as md, density_signatures as ds
for name in ("biweight_midvariance","factorial_moment","extremal_index","dfa","lempel_ziv"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"scalar",getattr(dep,name))
for name in ("gev","gpd","pacf","multiscale_entropy"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"vector",getattr(dep,name))
for name in ("robust_covariance","sparse_precision"):
    replace_planned("stat."+name,"statistic",("empirical_set",),"psd" if name=="robust_covariance" else "spd",getattr(dep,name))
for name in ("local_reachability_density","lofs","hubness"):
    replace_planned("stat."+name,"statistic",("empirical_set",),"vector",getattr(dep,name))
for name in ("tail_dependence","conditional_entropy","transfer_entropy","co_skewness","co_kurtosis","odds_ratio","lagged_mi","phase_locking","cross_spectrum"):
    id=("stat." if name in ("tail_dependence","conditional_entropy","phase_locking","cross_spectrum") else "interaction.")+name
    # Multi-input view operations must use the interaction family.
    replace_planned(id,"interaction",("scalar_sample","scalar_sample"),"vector" if name=="cross_spectrum" else "scalar",getattr(dep,name))
for name in ("continuous_cmi","cross_cumulant","cofiring","svcca","conditional_covariance","conditional_quantile"):
    kinds={"continuous_cmi":("paired_matrix",)*3,"cross_cumulant":("scalar_sample",)*4,
           "cofiring":("paired_matrix",)*2,"svcca":("paired_matrix",)*2,
           "conditional_covariance":("paired_matrix","scalar_sample"),"conditional_quantile":("paired_matrix","scalar_sample")}[name]
    replace_planned("interaction."+name,"interaction",kinds,"psd" if name=="conditional_covariance" else "vector" if name in ("svcca","conditional_quantile") else "scalar",getattr(dep,name))
replace_planned("matrix.coherence","statistic",("matrix",),"scalar",dep.coherence)
replace_planned("matrix.commutator","interaction",("matrix","matrix"),"matrix",dep.commutator)
replace_planned("matrix.resolvent","statistic",("matrix",),"matrix",dep.resolvent)
replace_planned("stat.weighted_welford","interaction",("paired_matrix","scalar_sample"),"vector",dep.weighted_welford)
for name in ("general_f","density_power","gamma_divergence"):
    replace_planned("dist."+name,"distance",("probability","probability"),"scalar",getattr(md,name))
replace_planned("dist.bregman","distance",("vector","vector"),"scalar",md.bregman)
for name in ("multikernel_mmd","copula_distance"):
    replace_planned("dist."+name,"distance",("empirical_set","empirical_set"),"scalar",getattr(md,name))
for name in ("laplace_distance","mgf_distance","cumulant_distance","survival_distance","levy","acf_distance"):
    replace_planned("dist."+name,"distance",("scalar_sample","scalar_sample"),"scalar",getattr(md,name))
for name in ("rv","kernel_cka"):
    replace_planned("dist."+name,"distance",("paired_matrix","paired_matrix"),"scalar",getattr(md,name),note="Requires aligned rows; standalone comparison")
replace_planned("dist.transition_distance","distance",("matrix","matrix"),"scalar",md.transition_distance)
for name in ("betti_distance","landscape_distance"):
    replace_planned("dist."+name,"distance",("persistence","persistence"),"scalar",getattr(md,name))
for name in ("ecdf","survival_function","quantile_function","kde","gaussian_density","student_density","characteristic_function","laplace_transform","mgf"):
    replace_planned("repr."+name,"representation",("scalar_sample",),"vector",getattr(ds,name))
replace_planned("repr.kernel_mean_embedding","representation",("empirical_set",),"vector",ds.kernel_mean_embedding)

from .competitive import Competitive
for name in Competitive.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
             note="GNG resource cap" if name=="growing_neural_gas" else "Fixed-K sequential control")
from .extra_baselines import ALGORITHMS as EXTRA
for name in EXTRA:
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",mode="offline",note="Transductive comparator")

from .design import design
for name in ("sobol","latin_hypercube","fractional_factorial"):
    replace_planned("search."+name,"search",("finite_axes",),"configurations",partial(design,method=name),note="Finite discrete design; collisions deduplicated")
register("search.independent_rung_promotion","search",("development_protocols",),"configurations",mode="runner",note="Independent full development rungs, not standard continuation Hyperband")

from .raw_observables import raw_image
from . import parameter_geometry as pg
for name in ("raw_texture","raw_wavelet","raw_edge","raw_histogram"):
    replace_planned("obs."+name,"observable",("image",),"tensor",partial(raw_image,source=name),note="Integrated image source")
for name in ("firing_mask","topk_activation","gradient_times_weight","layer_gradient_flow","qkv_gradient"):
    replace_planned("obs."+name,"observable",("model","input"),"tensor",None,note="Integrated DINO probe; explicit module/parameter selection")
for name in ("ntk","ggn","jacobian_spectrum","virtual_update"):
    replace_planned("obs."+name,"observable",("functional_model","parameters"),"tensor",getattr(pg,name),note="Standalone exact bounded coordinate probe")
register("obs.parameter_fisher","observable",("logits_function","parameters"),"matrix",pg.parameter_fisher)
register("obs.directional_third","observable",("scalar_function","input","direction"),"scalar",pg.directional_third)

for id,note in (("fusion.local_view_specialization","Per-component pre-update margin EMA"),
                ("memory.adaptive_exemplar_budget","Support-dependent square-root bank cap"),
                ("memory.archive","Dormant in-memory compression to one medoid; no free disk archive")):
    family=id.split(".")[0]
    METHODS.pop(id,None)
    register(id,family,("multiview",),"state",mode="online",note=note)
register("structure.cusum_birth_gate","structure",("prequential_residual",),"evidence",mode="online",note="Optional global CUSUM gate, requires independent threshold calibration")

from .variational import VariationalDP
register("cluster.variational_dp_truncated","cluster",("vector",),"assignment",mode="online",note="Finite stick-breaking assumed-density update; not truncation-free VI")
register("inference.variational_dp_truncated","inference",("vector",),"posterior",VariationalDP,mode="online",note="One-pass fractional conjugate updates, not full ELBO coordinate optimization")

from .encoder_adapters import LocalEncoder
for name in LocalEncoder.MODES:
    replace_planned("model."+name,"model",("local_checkpoint",),"encoder",LocalEncoder,note="Strict local tensor state dictionary; provenance supplied by experimenter")
for name in ("cnn_channel_gram","cnn_spatial_gram"):
    replace_planned("obs."+name,"observable",("model","input"),"psd",None,note="Integrated ResNet adapter probe")
for name in ("dec","idec"):
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",mode="offline",note="Offline autoencoder pretraining and global target refinement")

from .temporal_bayes import FranchiseHMM
from .bayesian_views import BayesianViews
for name in FranchiseHMM.MODES:
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="Single trajectory franchise approximation; no backward latent resampling")
register("cluster.bayesian_multiview_dp","cluster",("multiview_vectors",),"assignment",mode="online",note="Shared allocation, independent conjugate likelihoods")

from . import information_geometry as ig
replace_planned("stat.partial_information_decomposition","interaction",("discrete_matrix",)*3,"vector",ig.pid_imin,note="Discrete two-source I_min PID; natural logs")
replace_planned("interaction.lancaster","interaction",("paired_matrix",)*3,"scalar",ig.lancaster)
replace_planned("dist.conditional_mmd","distance",("empirical_set","empirical_set"),"scalar",ig.conditional_mmd,note="Matched categorical strata only")
replace_planned("dist.fisher","distance",("empirical_set","empirical_set"),"scalar",ig.gaussian_fisher,note="Directed regularized fitted Gaussian Fisher divergence")
replace_planned("dist.kernel_stein","statistic",("empirical_set",),"scalar",ig.gaussian_ksd,note="RBF KSD² for specified Gaussian target, not pairwise distance")
for name in ("soft_dtw","derivative_dtw"):
    replace_planned("dist."+name,"distance",("sequence","sequence"),"scalar",getattr(ig,name))
register("dist.psd_distance","distance",("sequence","sequence"),"scalar",ig.cross_spectral_distance,note="Unpaired power spectra, not cross-spectrum")
replace_planned("stat.recurrence_quantification","statistic",("empirical_set",),"vector",ig.recurrence_quantification)
replace_planned("stat.wavelet_energy","statistic",("scalar_sample",),"vector",ig.wavelet_energy,note="Optional PyWavelets")
replace_planned("stat.granger_predictability","interaction",("scalar_sample","scalar_sample"),"scalar",ig.granger_predictability,note="Descriptive lagged regression ratio")

for name in pg.PARAMETER_SOURCES:
    register("obs."+name,"observable",("model","input"),"tensor",mode="probe",note="Integrated selected-parameter geometry: exact bounded or CountSketch approximate; synthetic feature Fisher explicitly declared")

from .optimization import choose_candidate
for name in ("bayesian_optimization","evolutionary_search","beam_search"):
    replace_planned("search."+name,"search",("finite_candidate_space","development_history"),"candidate",partial(choose_candidate,method=name),note="Bounded finite categorical search; label-free common-target runner")

from . import sequential_extra as sx
replace_planned("temporal.glr","temporal",("scalar_stream",),"evidence",sx.GaussianGLR,note="Known-variance bounded mean-change GLR")
replace_planned("temporal.mewma","temporal",("vector_stream",),"evidence",sx.MultivariateEWMA,note="Specified Gaussian reference covariance")
register("temporal.mcusum_directional","temporal",("vector_stream",),"evidence",sx.DirectionalMCUSUM,note="Specified multivariate mean-shift likelihood ratio")
register("temporal.gaussian_mean_e","temporal",("scalar_stream",),"evidence",sx.GaussianMeanE,note="Gaussian mixture LR e-process under specified iid null; log evidence")
register("temporal.bounded_window_scan","temporal",("scalar_stream",),"evidence",sx.BoundedWindowScan,note="ADWIN-inspired finite full-cut scan, not exact ADWIN")

from . import sketches as sk,tensor_geometry as tg
replace_planned("stat.count_min","statistic",("categorical_stream",),"sketch",sk.CountMin,note="Nonnegative integer frequency sketch with snapshot/merge")
register("stat.compactor_quantiles","statistic",("scalar_sample",),"vector",sk.compact_quantiles,note="Fixed-capacity randomized level compactor; not optimized KLL")
register("memory.compactor_quantiles","memory",("scalar_stream",),"sketch",sk.CompactorQuantiles,note="Checkpointable weighted retained samples")
register("repr.tucker_core","representation",("tensor",),"tensor",tg.tucker_core,note="HOSVD core with explicitly declared ranks")
replace_planned("matrix.tensor_tucker","statistic",("tensor",),"vector",tg.tucker_signature,note="HOSVD unfolding spectra and reconstruction residual")
replace_planned("matrix.tensor_train","statistic",("tensor",),"vector",tg.tt_signature,note="TT-SVD unfolding spectra and residual")
replace_planned("matrix.tensor_cp","statistic",("tensor",),"vector",tg.cp_signature,note="Optional TensorLy CP-ALS normalized weights and residual")

from . import robust_mixtures as rm
for name in ("student_t_mixture","mixture_factor_analyzers","mixture_ppca"):
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(rm,name),mode="offline",note="Fixed-K offline EM control")


def coverage():
    """Live registry inventory, not a percentage of research completeness."""
    from collections import Counter,defaultdict
    total=Counter();families=defaultdict(Counter)
    for method in METHODS.values():
        total[method.status]+=1;families[method.family][method.status]+=1
    return {"total_identifiers":len(METHODS),"statuses":dict(total),
            "by_family":{k:dict(v) for k,v in sorted(families.items())},
            "by_mode":dict(Counter(m.mode for m in METHODS.values())),
            "planned_ids":sorted(m.id for m in METHODS.values() if m.status=="planned"),
            "missing_optional_dependencies":sorted(m.id for m in METHODS.values() if availability(m.id)=="missing_dependency"),
            "note":"Identifiers include aliases, variants and standalone helpers. Implemented_unverified is not scientific validation or end-to-end coverage."}

from .stream_grid import GridStream
for name in GridStream.MODES:
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="Sparse fading grid variant; fixed thresholds, not original D-Stream")

from .recency_mixture import RecencyMixture
from .memory import select_bank
register("cluster.recency_dp_gaussian","cluster",("vector",),"assignment",mode="online",note="Fading allocation power-likelihood approximation; not exact dependent DP")
for id,policy in (("kcenter_coreset","kcenter"),("density_sampling","density"),("boundary_sampling","boundary")):
    replace_planned("memory."+id,"memory",("candidate_vectors",),"exemplars",partial(select_bank,policy=policy),note="Bounded candidate-bank heuristic, integrated vector Engram")

from .shared_density import SharedDensity
for name in SharedDensity.MODES:
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="DBSTREAM-inspired shared-coverage density graph, explicitly bounded variant")

from .mixtures import nig_predictive_many
register("inference.nig_predictive_blocked","inference",("vector","component_moments"),"log_likelihoods",nig_predictive_many,note="Exact model, bounded block vectorization; no candidate pruning")

from .fusion_rules import aggregate,rank_aggregation,consensus
for name in ("median","maximum"):
    replace_planned("fusion."+name,"fusion",("view_distances","weights"),"scalar",partial(aggregate,mode=name),note="Integrated absolute view-distance rule")
replace_planned("fusion.rank_aggregation","fusion",("component_view_scores","weights"),"scores",rank_aggregation,note="Weighted normalized ranks; separate absolute novelty gate")
replace_planned("fusion.consensus","fusion",("component_view_scores","weights"),"scores",consensus,note="Weighted winner voting; separate absolute novelty gate")

from .hierarchy_baselines import ALGORITHMS as HIERARCHY
for name,fn in HIERARCHY.items():
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Bounded transductive comparator; see assumptions in METHODS.md")

from . import metric_extensions as mx
for name,kinds in (("bounded_lipschitz",("empirical_set",)*2),("graphlet_distance",("matrix",)*2)):
    replace_planned("dist."+name,"distance",kinds,"scalar",getattr(mx,name),note="Explicit finite estimator; see METHODS.md")
# Preserve previous estimators and input contracts. Alternative estimators
# must have distinct IDs, even where they estimate the same mathematical object.
for id,name,kinds in (("max_sliced_wasserstein_random","max_sliced_wasserstein",("empirical_set",)*2),
                      ("levy_bisection","levy",("scalar_sample",)*2),
                      ("graph_heat_aligned","graph_heat",("matrix",)*2),
                      ("acf_profile_distance","acf_distance",("sequence",)*2),
                      ("categorical_transition_distance","transition_distance",("sequence",)*2),
                      ("functional_lp_interpolated","functional_lp",("sequence",)*2)):
    register("dist."+id,"distance",kinds,"scalar",getattr(mx,name),note="Alternative finite estimator; see METHODS.md")
replace_planned("dist.graphlet_kernel","kernel",("matrix",)*2,"scalar",mx.graphlet_kernel,note="Three-node induced graphlet count kernel, not a distance")
replace_planned("stat.graph_motifs","statistic",("matrix",),"vector",mx.graphlet_signature,note="Induced three-node graphlet counts")
register("stat.acf_signature","statistic",("scalar_sample",),"vector",mx.acf_signature)
register("repr.transition_matrix","representation",("sequence",),"matrix",mx.transition_signature)

from .indexed_engrams import IndexedEngram,ProjectionIndex
for name in IndexedEngram.MODES:
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="P-stable LSH shortlist with exact reranking and full novelty fallback")
replace_planned("memory.approximate_index","memory",("component_vectors",),"candidate_ids",ProjectionIndex,note="Incrementally updated Euclidean projection hash index, integrated geometric Engram")

from .objectives import pair_objective,augment_input
register("obs.auxiliary_loss","observable",("model","input"),"vector",mode="probe",note="Configurable pointwise label-free pair objective")
for name in ("cosine","mse","l1","huber","feature_kl","feature_js","feature_cross_entropy"):
    register("objective."+name,"objective",("batched_features","batched_features"),"loss",partial(pair_objective,spec={"id":name,"categorical_feature":True} if name.startswith("feature_") else {"id":name}),note="Synthetic feature probabilities only for categorical variants")

from .robust_dp import RobustDP
register("cluster.dp_student_adf","cluster",("vector",),"assignment",mode="online",note="Fixed-scale Student-t emissions, quadrature and diagonal assumed-density moment matching; exact DP-t remains planned")

from .coreset_stream import MergeReduce
register("cluster.merge_reduce_coreset","cluster",("vector",),"assignment",mode="online",note="Weighted merge-reduce quantization; not a certified StreamKM++ coreset")
register("memory.merge_reduce_summary","memory",("vector_stream",),"weighted_summary",MergeReduce,note="Checkpointable binary-level weighted summaries")

from .deep_cluster_controls import ALGORITHMS as DEEP_CONTROLS,iic_loss,scan_loss
for name,fn in DEEP_CONTROLS.items():
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Vector-domain objective control, not original image-model reproduction")
register("objective.iic_mi","objective",("batched_probabilities","batched_probabilities"),"loss",iic_loss)
register("objective.scan_neighbor","objective",("batched_probabilities","batched_probabilities"),"loss",scan_loss)

from . import deep_mixture_controls as dm
for name in ("swav_vectors","vade_vectors"):
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(dm,name),mode="offline",note="Vector-domain fixed-K control; not full image reproduction")
register("objective.balanced_codes","objective",("matrix",),"matrix",dm.balanced_codes,note="Finite Sinkhorn iterations in log domain")

from . import spectral_statistics as ss
for name in ("fuzzy_entropy","hurst","adf","kpss","phillips_perron"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"scalar",getattr(ss,name),note="Explicit finite estimator; stationarity statistics require optional libraries")
for name in ("bispectrum","bicoherence","trispectrum"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"vector",getattr(ss,name),note="Segmented FFT bin signature")
replace_planned("stat.local_tangent","statistic",("empirical_set",),"vector",ss.local_tangent,note="Local PCA explained variance profile")
replace_planned("stat.wavelet_coherence","interaction",("scalar_sample","scalar_sample"),"vector",ss.wavelet_coherence,note="Optional PyWavelets; scale-wise time-aggregated coherence")

from . import collapsed_partition as cp
for name in ("dp_gibbs_offline","dp_split_merge_offline"):
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(cp,name),mode="offline",note="Collapsed NIG partition MCMC; no semantic K")
replace_planned("inference.gibbs","inference",("empirical_set",),"partition_posterior_sample",cp.fit_partition,note="Offline collapsed DP Gibbs sweeps")
replace_planned("inference.split_merge_sampling","inference",("empirical_set","partition"),"partition",cp.split_merge,note="Random anchored split/merge MH kernel with explicit proposal ratio")

from .adaptive_encoder import AdaptiveEncoder
register("cluster.adaptive_autoencoder_engram","cluster",("vector",),"assignment",mode="online",note="Post-assignment reconstruction updates; raw exemplar bank re-encoded at current weights")
replace_planned("model.adaptive_encoder","model",("vector_stream",),"adaptive_learner",AdaptiveEncoder,note="Integrated adaptive downstream vector autoencoder; not backbone fine-tuning")

from .scheduling import brackets
replace_planned("search.hyperband","search",("resource_levels",),"brackets",brackets,note="Hyperband bracket counts; integrated independent-rung runner, not continuation")

from .structural_calibration import upper_binomial
register("structure.null_path_upper_bound","structure",("alarm_count","path_count","failure_probability"),"scalar",upper_binomial,note="Exact one-sided binomial upper confidence bound for independent null paths")

from .hdp_gibbs import fit_hdp,hdp_window_gibbs
register("offline.hdp_window_gibbs","cluster",("empirical_set",),"partition",hdp_window_gibbs,mode="offline",note="Collapsed CRF Gibbs with fixed index windows; no supplied domains")
replace_planned("inference.hdp_inference","inference",("empirical_set",),"partition_posterior_sample",fit_hdp,note="Offline collapsed CRF Gibbs; customer and table dish conditionals")

from .latent_features import indian_buffet
replace_planned("cluster.indian_buffet","cluster",("empirical_set",),"binary_feature_matrix",indian_buffet,note="Offline bounded IBP overlapping features; separate latent runner, not exclusive clustering")

from . import distribution_extensions as dx
for name,kind in (("alpha_beta","vector"),("anderson_darling","scalar_sample"),("prokhorov","empirical_set"),("dudley","empirical_set"),("generalized_sliced_wasserstein","empirical_set"),("fisher_ipm","empirical_set"),("sobolev_ipm","empirical_set"),("classifier_two_sample","empirical_set"),("rank_biased_overlap","vector"),("hazard_distance","scalar_sample")):
    replace_planned("dist."+name,"distance",(kind,kind),"scalar",getattr(dx,name),note="Finite estimator with explicit convention")
replace_planned("dist.density_ratio","distance",("empirical_set",)*2,"scalar",dx.density_ratio_pearson,note="Directional in-sample regularized uLSIF Pearson plug-in, not a metric")
replace_planned("repr.density_ratio","representation",("empirical_set",)*2,"density_ratio_model",dx.density_ratio,note="Standalone nonnegative least-squares ratio fit")
replace_planned("interaction.conditional_density","interaction",("paired_matrix",)*2,"vector",dx.conditional_density,note="Fixed paired query points and Gaussian product kernels")

from . import remaining_statistics as rs
for name in ("hartigan_dip","silverman_modality","lyapunov"):
    replace_planned("stat."+name,"statistic",("scalar_sample",),"scalar",getattr(rs,name),note="Explicit finite statistic; diptest optional; modality grid approximation not calibrated")
replace_planned("stat.geodesic_dimension","statistic",("empirical_set",),"scalar",rs.geodesic_dimension)
replace_planned("stat.modularity","interaction",("matrix","scalar_sample"),"scalar",rs.modularity,note="Standalone aligned adjacency/partition")
register("stat.mdl_gaussian_bic","statistic",("empirical_set",),"scalar",rs.mdl_gaussian,note="Two-part BIC-style Gaussian code length; not universal MDL")
replace_planned("stat.state_innovation","statistic",("empirical_set",),"empirical_set",rs.state_innovation,note="Prefix fit, suffix residuals; ordered rows only")
replace_planned("interaction.pwcca","interaction",("paired_matrix",)*2,"scalar",rs.pwcca,note="Directional ridge PWCCA")
for name,fn in (("cca",rs.cca_distance),("svcca",rs.svcca_distance),("pwcca",rs.pwcca_distance)):
    replace_planned("dist."+name,"distance",("paired_matrix",)*2,"scalar",fn,note="Requires aligned samples; standalone until pair provenance is available")
replace_planned("dist.community_distance","distance",("vector","vector"),"scalar",rs.community_distance,note="Variation of information of aligned partitions")
replace_planned("dist.euler_distance","distance",("persistence",)*2,"scalar",rs.euler_distance,note="Single declared homology degree")
replace_planned("repr.vmf_density","representation",("empirical_set",),"vector",rs.vmf_density,note="Fixed unit-direction evaluation, rejects Bessel underflow")
# Exact aliases with identical estimators and domain contracts.
for new,old in (("stat.transfer_entropy","interaction.transfer_entropy"),
                ("stat.persistence_landscape","repr.persistence_landscape"),
                ("stat.persistence_image","repr.persistence_image"),
                ("interaction.conditional_mmd","dist.conditional_mmd"),
                ("dist.edit_distance","dist.levenshtein"),
                ("dist.motif_kernel","dist.graphlet_kernel"),
                ("repr.copula","repr.empirical_copula")):
    m=METHODS[old]
    replace_planned(new,m.family,m.inputs,m.output,m.function,note="Alias of "+old+"; "+m.note)

from . import manifold_controls as mc
for name,fn in mc.ALGORITHMS.items():
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Bounded transductive manifold/subspace comparator")
register("offline.ridge_subspace","cluster",("empirical_set",),"partition",mc.low_rank_subspace,mode="offline",note="Ridge shape representation, not robust LRR")
for name,fn in (("diffusion_map",mc.diffusion_map),("isomap",mc.isomap_embedding),("umap",mc.umap_embedding)):
    replace_planned("repr."+name,"representation",("empirical_set",),"empirical_set",fn,note="Fit on supplied rows only; offline or local window, no cross-window coordinate alignment")
replace_planned("cluster.subclu","cluster",("empirical_set",),"subspace_catalog",mc.subclu,note="Bounded overlapping subspace enumeration; separate catalog, not a partition")

from . import evidence_tests as et
for name,inputs in (("sign_test",("scalar_sample",)),("variance_ratio",("scalar_sample",)*2),("z_mean",("scalar_sample",)),
                    ("multi_sample",("scalar_samples",)),("contingency",("matrix",)),("mardia",("empirical_set",)),
                    ("equivalence_welch",("scalar_sample",)*2),("block_bootstrap_mean",("scalar_sample",)),
                    ("information_criteria",("likelihood","parameter_count","sample_count"))):
    register("test."+name,"test",inputs,"test_result",getattr(et,name),mode="standalone",note="Explicit assumptions; not a distance or automatic structural decision")
register("test.bonferroni","test",("pvalues",),"pvalues",et.bonferroni,mode="standalone")

from . import temporal_models as tm
register("temporal.kswin_score","temporal",("scalar_stream",),"evidence",tm.KSWINScore,note="Random reference KS score with independent path calibration; not post-alarm resetting KSWIN")
replace_planned("temporal.mcusum","temporal",("vector_stream",),"evidence",tm.CrosierCUSUM,note="Crosier-style radial shrinkage in known whitened coordinates")
register("temporal.bounded_mean_e","temporal",("scalar_stream",),"evidence",tm.BoundedMeanE,note="Log e-process for bounded conditional mean null, fixed bet mixture")
replace_planned("temporal.confidence_sequence","temporal",("scalar_stream",),"evidence",tm.BoundedMeanCS,note="Hoeffding alpha-spending confidence sequence for bounded fixed conditional mean")
replace_planned("temporal.state_space_detector","temporal",("vector_stream",),"evidence",tm.LinearGaussianInnovation,note="Specified Kalman filter innovation score")
replace_planned("temporal.hmm_detector","temporal",("vector_stream",),"evidence",tm.GaussianHMMEvidence,note="Specified finite HMM predictive surprise, not learned unknown-K HMM")

from .competitive_maps import CompetitiveMap
for name in CompetitiveMap.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="Causal bounded prototype map; growing grid variant distinct from published GSOM")
from .graph_blocks import ALGORITHMS as BLOCKS
for name,fn in BLOCKS.items():
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Bounded transductive control; see METHODS.md for graph/likelihood conventions")

from . import neural_probes_extra as ne
for name in ne.FORWARD_SOURCES+ne.DERIVATIVE_SOURCES:
    METHODS.pop("obs."+name,None)
    register("obs."+name,"observable",("model","input"),"tensor",mode="probe",note="Explicit supported module/token contracts; DINO attention verifies reconstructed output")
replace_planned("obs.nngp","observable",("empirical_set",),"psd",ne.relu_nngp,note="Analytic infinite-width fully connected ReLU kernel; not a DINO NNGP")
replace_planned("obs.higher_derivative","observable",("scalar_function","input","direction"),"scalar",ne.directional_derivative,note="Directional derivative order 1-5 by default, also parameter_higher_derivative view")
replace_planned("obs.optimizer_dynamics","observable",("functional_model","parameters"),"vector",ne.virtual_optimizer,note="Single virtual SGD/momentum/RMSProp/Adam step; supplied state; no actual trajectory")

from . import representation_extensions as re
for name,fn,kind,out in (("ica",re.local_ica,"empirical_set","empirical_set"),("factor_model",re.factor_covariance,"empirical_set","psd"),
    ("sparse_code",re.sparse_code,"empirical_set","empirical_set"),("cp_tensor",re.cp_tensor,"tensor","tensor"),
    ("tucker_tensor",re.tucker_tensor,"tensor","tensor"),("tensor_train",re.tensor_train,"tensor","tensor"),
    ("trajectory",re.trajectory,"scalar_sample","empirical_set"),("functional_curve",re.functional_curve,"scalar_sample","sequence"),
    ("spectral_measure",re.spectral_measure,"scalar_sample","vector"),("hypergraph",re.hypergraph,"empirical_set","matrix")):
    replace_planned("repr."+name,"representation",(kind,),out,fn,note="Local or fixed-coordinate numerical representation; explicit estimator assumptions")
replace_planned("repr.dictionary","representation",("empirical_set",),"dictionary_model",re.dictionary_model,note="Standalone fitted dictionary/codes")
replace_planned("repr.multiplex_graph","representation",("matrix",)*2,"matrix",re.multiplex_graph,note="Aligned graph layers, standalone variable arity")
replace_planned("stat.euler_characteristic","statistic",("persistence",),"vector",re.euler_characteristic,note="Single-degree signed Betti curve contribution")
register("interaction.hypergraph_affinity","statistic",("matrix",),"psd",re.hypergraph_affinity,note="Incidence-weighted clique affinity; not general hypergraph dependence")

from .multiview_controls import ALGORITHMS as MULTIVIEW,multiple_kernel,coassociation
from .fusion_rules import pareto_front
for name,fn in MULTIVIEW.items():
    METHODS.pop("cluster."+name,None)
    register("offline."+name,"cluster",("aligned_vector_views",),"partition",fn,mode="offline",note="Aligned-vector multiview transductive runner")
replace_planned("fusion.multiple_kernel","fusion",("aligned_vector_views",),"psd",multiple_kernel,note="Fixed weighted sum of PSD RBF kernels")
replace_planned("cluster.coassociation","cluster",("aligned_partitions",),"psd",coassociation,note="Agreement matrix, not exclusive partition; used by offline consensus")
replace_planned("fusion.pareto_fusion","fusion",("component_view_scores","weights"),"boolean_vector",pareto_front,note="Integrated ViewEngram nondominated shortlist, weighted absolute score tie-break")

from . import dependent_partition as dpn
for name in ("distance_dependent_crp","dp_student_offline"):
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(dpn,name),mode="offline",note="Bounded posterior sampler; final draw, no convergence claim")
replace_planned("cluster.distance_dependent_crp","cluster",("empirical_set",),"partition",dpn.distance_dependent_crp,note="Offline index-decay directed-link ddCRP")
replace_planned("cluster.dp_student","cluster",("empirical_set",),"partition",dpn.dp_student_offline,note="Offline partially collapsed Gibbs with latent Gamma precisions; not the online ADF")

from . import quantile_extensions as qe,distribution_geometry as dg
replace_planned("stat.quantile_sketch_kll","statistic",("scalar_sample",),"vector",qe.kll_quantiles,note="Optional upstream DataSketches KLL; approximate and not seeded")
replace_planned("stat.tdigest","statistic",("scalar_sample",),"vector",qe.tdigest_quantiles,note="Optional upstream DataSketches t-digest")
replace_planned("stat.recursive_divergence","statistic",("scalar_sample",),"scalar_sample",qe.recursive_divergence,note="Ordered adjacent complete blocks; finite discrepancy sample")
register("repr.wasserstein_barycenter_1d","representation",("scalar_samples",),"scalar_sample",dg.wasserstein_barycenter_1d,note="1D W2 quantile barycenter discretization; multivariate target remains")
register("dist.geodesic_shape","distance",("empirical_set",)*2,"scalar",dg.geodesic_distance,note="W1 of within-cloud kNN geodesic lengths; not pointwise manifold distance")
register("dist.diffusion_shape","distance",("empirical_set",)*2,"scalar",dg.diffusion_distance,note="W1 of within-cloud diffusion distances")
replace_planned("dist.local_mmd","distance",("empirical_set",)*2,"scalar",dg.local_mmd,note="Fixed anchor localized normalized weighted kernel means")
replace_planned("interaction.conditional_independence","interaction",("paired_matrix","paired_matrix","scalar_sample"),"test_result",dg.conditional_independence,note="Standalone exact-stratum conditional permutation test")
register("repr.gaussian_copula_correlation","representation",("empirical_set",),"spd",dg.gaussian_copula_correlation,note="Shrinkage normal-score rank correlation")
replace_planned("fusion.copula_fusion","fusion",("probability","spd"),"scalar",dg.copula_fusion,note="Standalone Gaussian copula density correction; calibrated CDFs required")
replace_planned("fusion.bayesian_averaging","fusion",("log_densities","log_weights"),"scalar",dg.bayesian_averaging,note="Standalone normalized log mixture; valid supplied predictive densities required")

from .generative_models import MODES as GEN_MODES,build as build_generative
for name in GEN_MODES:
    replace_planned("model."+name,"model",("model_spec",),"neural_model",build_generative,note="Small vector-domain local architecture and independent offline training; no pretrained image reproduction")
for name in ("vae_posterior","reconstruction_residual","flow_logdet","diffusion_score","gan_discriminator"):
    METHODS.pop("obs."+name,None)
    register("obs."+name,"observable",("model","input"),"vector",mode="probe",note="Integrated local generative checkpoint adapter, explicit objective/coordinate convention")

from .continuation_search import successive_halving
replace_planned("search.successive_halving","search",("search_spec",),"promotion_history",successive_halving,note="Same-stream prefix continuation, explicit update budget and common-target objective")

from .grid_subspace import clique,robust_lrr,hypergraph_clustering
replace_planned("cluster.clique","cluster",("empirical_set",),"subspace_catalog",clique,note="Equal-width dense units with Apriori and face adjacency; no MDL pruning")
replace_planned("cluster.low_rank_subspace","cluster",("empirical_set",),"partition",robust_lrr,note="Offline robust nuclear norm + column L21 self-representation, primal residual check")
replace_planned("cluster.hypergraph_clustering","cluster",("empirical_set",),"partition",hypergraph_clustering,note="Normalized incidence Laplacian spectral control")
register("offline.robust_lrr","cluster",("empirical_set",),"partition",robust_lrr,mode="offline")
register("offline.hypergraph_clustering","cluster",("empirical_set",),"partition",hypergraph_clustering,mode="offline")

from .drift_adapters import ADWIN,KSWIN,GraphChange
for name,cls in (("adwin",ADWIN),("kswin",KSWIN)):
    replace_planned("temporal."+name,"temporal",("scalar_stream",),"binary_alarm",cls,note="Optional upstream River implementation; native alarm or conservative rank-calibrated path maximum")
replace_planned("temporal.graph_change","temporal",("vector_stream",),"evidence",GraphChange,note="Adjacent-window weighted kNN graph heat-trace discrepancy")

from .factor_partition import dp_factor_model
replace_planned("cluster.dp_factor_model","cluster",("empirical_set",),"partition",dp_factor_model,note="Offline partially collapsed DP Gaussian factor-analyzer mixture; fixed factor rank, unknown occupied components")
register("offline.dp_factor_model","cluster",("empirical_set",),"partition",dp_factor_model,mode="offline")

# Reconcile exact, already implemented scopes without equating broader
# approximate streaming/image variants to their original algorithms.
from .clustering import offline as offline_dispatch
for alias,target in (("hdbscan","hdbscan"),("hdp","hdp_window_gibbs"),("bayesian_split_merge","dp_split_merge_offline")):
    id="cluster."+alias
    if id not in METHODS or METHODS[id].status=="planned":
        METHODS.pop(id,None)
        register(id,"cluster",("empirical_set",),"partition",partial(offline_dispatch,target),mode="offline",
                 note="Alias for offline."+target+"; fixed index-window HDP and anchored split/merge conventions apply where relevant")
if METHODS["cluster.consensus"].status=="planned":
    METHODS.pop("cluster.consensus")
    register("cluster.consensus","cluster",("aligned_vector_views",),"partition",MULTIVIEW["consensus_clustering"],mode="offline",note="Alias for aligned-vector consensus comparator")
# Explicit module requirements. This is a module-presence check, not an
# import/ABI/device/checkpoint or mathematical correctness certificate.
OPTIONAL_MODULES={}
def _optional(module,*ids):
    for id in ids:
        if id in METHODS:OPTIONAL_MODULES.setdefault(id,[]).append(module)
_optional("ot",*("dist."+n for n in ("sinkhorn","sinkhorn_cost_debiased","gromov_wasserstein","fused_gromov_wasserstein","partial_ot","unbalanced_ot")))
_optional("persim","dist.persistence_bottleneck","dist.persistence_wasserstein")
_optional("networkx","dist.graph_edit","offline.louvain","offline.greedy_modularity")
_optional("igraph","offline.leiden")
_optional("leidenalg","offline.leiden")
_optional("tensorly","matrix.tensor_cp","repr.cp_tensor")
_optional("pywt","stat.wavelet_energy","stat.wavelet_coherence")
_optional("statsmodels","stat.adf","stat.kpss")
_optional("arch","stat.phillips_perron")
_optional("diptest","stat.hartigan_dip")
_optional("datasketches","stat.quantile_sketch_kll","stat.tdigest")
_optional("umap","repr.umap","offline.umap_clustering")
_optional("river","temporal.adwin","temporal.kswin")
_optional("torch",*("offline."+n for n in ("dec","idec","deepcluster_vectors","swav_vectors","iic_vectors","scan_vectors","vade_vectors")))
_optional("torch",*("model."+n for n in GEN_MODES+("resnet_ssl","vit_ssl")))
_optional("torchvision","model.resnet_ssl","model.vit_ssl")
_optional("torch",*(m.id for m in METHODS.values() if m.family=="observable" and m.status!="planned" and m.id not in ("obs.raw_texture","obs.raw_wavelet","obs.raw_edge","obs.raw_histogram","obs.nngp")))
def availability(id):
    from importlib.util import find_spec
    m=METHODS[id]
    if m.status=="planned":return "planned"
    if any(find_spec(module) is None for module in OPTIONAL_MODULES.get(id,[])):return "missing_dependency"
    if id in ("offline.hdbscan","cluster.hdbscan"):
        from importlib.metadata import version
        try:
            v=version("scikit-learn").split(".")
            builtin=tuple(int(x) for x in v[:2])>=(1,3)
        except (ValueError,IndexError):builtin=False
        if not builtin and find_spec("hdbscan") is None:return "missing_dependency"
    return "module_requirements_present"

from . import measure_geometry as mg
replace_planned("dist.csi","distance",("probability",)*2,"scalar",mg.csi,note="Fixed aligned characteristic bins; Jeffreys/PSI convention")
replace_planned("dist.geodesic","distance",("shared_cloud","point_index","point_index"),"scalar",mg.geodesic,note="Standalone shortest-path point distance on common kNN geometry")
replace_planned("dist.diffusion_distance","distance",("shared_cloud","point_index","point_index"),"scalar",mg.diffusion_distance,note="Standalone point diffusion metric on common Markov geometry")
replace_planned("dist.cross_spectral_distance","distance",("empirical_set",)*2,"scalar",mg.cross_spectral_distance,note="Two ordered channels per window, complex CSD comparison")
replace_planned("dist.wasserstein_barycenter","representation",("empirical_sets",),"discrete_measure",mg.wasserstein_barycenter,note="Standalone fixed-support W2 linear program")
replace_planned("dist.wasserstein_fisher_rao","distance",("empirical_set",)*2,"scalar",mg.wfr_static,note="Static entropy-transport HK convention with unit KL penalties and length scale")

from . import ssl_models as ssl
for name in ssl.MODES:
    replace_planned("model."+name,"model",("model_spec",),"neural_model",ssl.build,note="Local vector-domain SSL training and checkpoint adapter; not full image reproduction")
    _optional("torch","model."+name)
for name in ("simclr_loss","vicreg_loss","barlow_loss"):
    register("objective."+name,"objective",("paired_matrix",)*2,"scalar",getattr(ssl,name),note="Batched vector SSL objective")
    _optional("torch","objective."+name)

# MULTIVIEW is populated by both original and expert control modules.
from .expert_multiview import ALGORITHMS as EXPERT_MULTIVIEW
for name,fn in EXPERT_MULTIVIEW.items():
    # The original MULTIVIEW loop already registered these offline names.
    if "offline."+name not in METHODS:
        register("offline."+name,"cluster",("aligned_vector_views",),"partition",fn,mode="offline",note="Aligned bounded multiview control")

from .online_spectral import OnlineSpectral
register("cluster.spectral_online_landmarks","cluster",("vector",),"assignment",mode="online",note="Fixed-prefix Nyström embedding with online K-means; broader evolving-graph spectral target remains")
from . import incremental_projection as ip
replace_planned("repr.incremental_pca","representation",("empirical_set",),"empirical_set",ip.incremental_pca,note="Incremental SVD over supplied batches; final local coordinate transform")
register("repr.manifold_geodesic_signature","representation",("empirical_set",),"vector",ip.manifold_signature,note="Fixed quantile signature of connected kNN geodesic geometry")
register("stat.mdl_quantized_gaussian","statistic",("empirical_set",),"scalar",ip.gaussian_mdl_quantized,note="Quantized diagonal Gaussian two-part approximation, not universal MDL")

from . import blocked_temporal as bt
for name in ("temporal_mixture","hdp_hmm_weak_limit","sticky_hdp_hmm_weak_limit"):
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(bt,name),mode="offline",note="Blocked posterior path sampler; finite capacity, not truncation-free HDP")
replace_planned("cluster.temporal_mixture","cluster",("empirical_set",),"partition",bt.temporal_mixture,note="Offline fixed-K Gaussian HMM, ordered observations")
register("inference.hdp_hmm_weak_limit","inference",("empirical_set",),"posterior_path",bt.blocked_hmm,note="Finite symmetric Dirichlet weak-limit hierarchy with auxiliary sticky table counts")

from . import structured_models as sm
for name in sm.MODES:
    replace_planned("model."+name,"model",("model_spec",),"neural_model",sm.build,note="Bounded local structured reconstruction model; independent offline training")
    _optional("torch","model."+name)
for name in ("rnn_hidden","lstm_gate","gate_route","gnn_message","moe_route","spike_train","ensemble_disagreement"):
    METHODS.pop("obs."+name,None)
    register("obs."+name,"observable",("model","input"),"tensor",mode="probe",note="Integrated structured-model observable; declared within-row axes")
    _optional("torch","obs."+name)

from . import neural_discrepancies as nd
for name in ("deep_mmd","neural_ipm"):
    replace_planned("dist."+name,"distance",("empirical_set",)*2,"scalar",getattr(nd,name),note="Fixed-feature MMD or held-out fitted bounded neural critic; see METHODS.md")
_optional("torch","dist.neural_ipm")
for name in ("flow_density","score_model"):
    replace_planned("repr."+name,"representation",("empirical_set",),"vector" if name=="flow_density" else "empirical_set",getattr(nd,name),note="Frozen local model checkpoint; standalone model evaluation")
    _optional("torch","repr."+name)
replace_planned("interaction.virtual_intervention","interaction",("functional_model","input","perturbation"),"tensor",nd.virtual_intervention,note="Standalone controlled finite response")
_optional("torch","interaction.virtual_intervention")
replace_planned("interaction.cross_model_alignment","interaction",("paired_matrix",)*2,"scalar",nd.cross_model_alignment,note="Held-out orthogonal alignment residual, equal feature width")
replace_planned("interaction.hypergraph_interaction","interaction",("paired_matrix",)*2,"vector",nd.hypergraph_interaction,note="Aligned joint hyperedge incidence; supports additional views")
replace_planned("obs.attribution","observable",("scalar_function","input"),"tensor",ng.integrated_gradients,note="Integrated gradients attribution; existing DINO source integrated_gradients")
_optional("torch","obs.attribution")
from .temporal_models import PredictableBettingE
replace_planned("temporal.e_process","temporal",("scalar_stream",),"log_evidence",PredictableBettingE,note="Predictable two-sided bounded-mean betting martingale")

from .advanced_cluster_controls import ALGORITHMS as ADVANCED_CLUSTER
for name,fn in ADVANCED_CLUSTER.items():
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Bounded offline control; see METHODS.md for geometry and assumptions")
for name in ("bayesian_hierarchy","distribution_barycenters"):
    replace_planned("cluster."+name,"cluster",("empirical_set",),"partition",ADVANCED_CLUSTER[name],note="Offline scoped model; not causal streaming")

from .macro_stream import MacroStream
for name in MacroStream.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="Bounded causal periodic macro extraction; no full historical repartitioning")

from . import vine_statistics as vs
replace_planned("interaction.vine_copula","interaction",("empirical_set",),"scalar",vs.vine_copula,note="Specified-order simplified C-vine; sequential Kendall tau fitting")
replace_planned("stat.mdl","statistic",("scalar_sample",),"scalar",vs.mdl,note="Enumerative multinomial code on declared finite alphabet")
replace_planned("obs.state_space_innovation","observable",("empirical_set",),"empirical_set",vs.state_space_innovation,note="Specified linear Gaussian model; ordered window whitened one-step innovations")
register("repr.state_space_innovation","representation",("empirical_set",),"empirical_set",vs.state_space_innovation,note="Typed ordered-window transform; resets at window start")
register("stat.vine_copula","statistic",("empirical_set",),"scalar",vs.vine_copula,note="Descriptive fitted C-vine mean log copula density")

from .native_stream import NativeStream
for name in NativeStream.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note="Native River algorithm; finite numeric replay checkpoint, snapshot-local native IDs")
    _optional("river","cluster."+name)

from .deletion_dp import DeletionDP
METHODS.pop("cluster.dependent_dp",None)
register("cluster.dependent_dp","cluster",("vector",),"assignment",mode="online",note="Independent deletion and CRP immigration dependent partition; single-path conjugate allocation")
METHODS.pop("inference.dependent_dp",None)
register("inference.dependent_dp","inference",("vector",),"posterior",DeletionDP,mode="online",note="Deletion-urn DP prior, conditional single-path inference; not arbitrary dependent random measure posterior")

from .projected_graph_clustering import proclus,chameleon
for name,fn in (("proclus",proclus),("chameleon",chameleon)):
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("empirical_set",),"partition",fn,mode="offline",note="Bounded algorithmic control with documented heuristic substitutions; not original-paper numerical reproduction")
    register("offline."+name,"cluster",("empirical_set",),"partition",fn,mode="offline")

from .adaptive_density import AdaptiveDensity
from .growing_som import GrowingSOM
for cls in (AdaptiveDensity,GrowingSOM):
    for name in cls.MODES:
        METHODS.pop("cluster."+name,None)
        register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
                 note="Bounded causal adaptive-density or spread-factor GSOM; explicit scope in METHODS.md")
from .manifold_representation import manifold,geodesic_profile_distance
replace_planned("repr.manifold","representation",("empirical_set",),"manifold",manifold,
                note="Connected finite sample metric-space geometry; deduplicated kNN geodesic matrix")
register("dist.manifold_geodesic_profile","distance",("manifold",)*2,"scalar",geodesic_profile_distance,
         note="W1 of off-diagonal geodesic distances, not a complete metric-space invariant")

from .d_stream import DStream
from .streamkmpp import StreamKMPlusPlus
from .online_hierarchy import OnlineHierarchy
for cls,note in ((DStream,"Finite-domain density-only D-Stream with sporadic-grid rule"),
                 (StreamKMPlusPlus,"Weighted coreset-tree merge/reduce and fixed-K macro extraction"),
                 (OnlineHierarchy,"Persistent binary CF tree with leaf novelty and exact aggregation")):
    for name in cls.MODES:
        METHODS.pop("cluster."+name,None)
        register("cluster."+name,"cluster",("vector",),"assignment",mode="online",note=note)

from .deep_image import METHODS as IMAGE_CLUSTER_METHODS,image_partition
for name in IMAGE_CLUSTER_METHODS:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("image_set",),"partition",partial(image_partition,method=name),
             mode="offline",note="Convolutional image-domain transductive training via deep-image; fixed-K control")
    register("offline."+name+"_image","cluster",("image_set",),"partition",partial(image_partition,method=name),
             mode="offline",note="Image-set comparator, separate from vector objective control")
    _optional("torch","cluster."+name,"offline."+name+"_image")

from .streaming_vi import StreamingVI
for name in StreamingVI.MODES:
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
             note="Streaming CAVI against previous posterior; adaptive remainder-factor approximation where declared")
    METHODS.pop("inference."+name,None)
    register("inference."+name,"inference",("vector",),"posterior",partial(StreamingVI,mode=name),mode="online",
             note="Coordinate optimization with explicit Beta/NIG KL; adaptive support is not exact infinite posterior")

from . import slice_temporal as beam
for name in ("hdp_hmm","sticky_hdp_hmm","infinite_hsmm"):
    METHODS.pop("cluster."+name,None)
    register("cluster."+name,"cluster",("empirical_set",),"partition",getattr(beam,name),mode="offline",
             note="Retrospective slice path sampler; explicit fail-on-cap, HSMM finite duration support")
    register("offline."+name,"cluster",("empirical_set",),"partition",getattr(beam,name),mode="offline")
register("inference.temporal_beam","inference",("empirical_set",),"posterior_path",beam.slice_temporal,
         note="Offline slice-augmented posterior path draws; not a convergence certificate")

from .evolving_graph import EvolvingGraph
from .stream_optics import StreamingOPTICS
for cls in (EvolvingGraph,StreamingOPTICS):
    for name in cls.MODES:
        METHODS.pop("cluster."+name,None)
        register("cluster."+name,"cluster",("vector",),"assignment",mode="online",
                 note="Incremental bounded graph/core state; explicit community, spectral or OPTICS policy")

from .clustree import ClusTree
METHODS.pop("cluster.clustree",None)
register("cluster.clustree","cluster",("vector",),"assignment",mode="online",note="Balanced fading CF tree with buffered interrupted insertions and bounded idle refinement; deterministic work budget, not wall-clock scheduler.")

METHODS.pop("cluster.adaptive_view_selection",None)
register("cluster.adaptive_view_selection","cluster",("multiview",),"assignment",mode="online",note="Anchor-based causal cost-budgeted acquisition, periodic exploration, masked per-view representative banks; runner skips unselected training expressions.")

def method_contract(m):
    """Explicit unknown fields remain null; mode is not a fidelity certificate."""
    info={"observation_unit":None,"required_axes":None,"minimum_support":None,
          "label_requirement":None,"fit_scope":None,"symmetry":None,"metric":None,
          "psd_kernel":None,"estimator":None,"cost_tier":None,"provenance":None,
          "paired_required":True if "paired_matrix" in m.inputs else None,
          "probability_input_required":True if "probability" in m.inputs else None,
          "streaming_mode":m.mode}
    if m.mode=="online":info["fit_scope"]="past_only"
    elif m.mode=="offline":info["fit_scope"]="offline"
    if m.id in ("dist.l1","dist.l2","dist.angular","dist.l2sq","dist.cosine"):
        info.update(observation_unit="object_pair",required_axes=["feature"],minimum_support=1,
                    label_requirement="none",fit_scope="stateless",symmetry=True,
                    metric=m.id in ("dist.l1","dist.l2"),estimator="exact_formula",
                    cost_tier="linear_feature_dimension",provenance="src/divergences.py")
    if m.id in ("cluster.dp_means","cluster.hybrid","cluster.dp_gmm","cluster.dp_vmf"):
        info.update(observation_unit="sample",required_axes=["feature"],minimum_support=1,
                    label_requirement="none",fit_scope="past_only",provenance="src/engrams.py")
    info.update(m.contract)
    return info

register("cluster.streaming_pca_engram","cluster",("vector",),"assignment",mode="online",note="Rank-one centered SVD updates; raw exemplar banks reprojected under current basis; discarded scatter tracked.",contract={"observation_unit":"sample","required_axes":["feature"],"label_requirement":"none","fit_scope":"past_only","estimator":"rank-truncated incremental SVD","provenance":"src/streaming_pca_engram.py"})
