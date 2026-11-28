"""Outstanding implementation targets, not placeholder algorithms.

The registry merges these names into its coverage listing only when no real
implementation is registered. Full definitions and assumptions are in
RESEARCH_PLAN.md. Some families require optional libraries or new research.
"""
PLANNED={
 "observable": {
  "obs": """
raw_texture raw_wavelet raw_edge raw_histogram synaptic_contribution activation_derivative
firing_mask topk_activation normalization_pre_post residual_branch gate_route attention_gradient
activation_gradient preactivation_gradient qkv_gradient per_token_gradient gradient_times_activation
gradient_times_weight layer_gradient_flow model_fisher empirical_gradient_second_moment ggn ntk nngp
hessian_spectrum hessian_trace jacobian_spectrum higher_derivative virtual_update optimizer_dynamics
attribution integrated_gradients perturbation_response ensemble_disagreement reconstruction_residual
cnn_channel_gram cnn_spatial_gram rnn_hidden lstm_gate gnn_message vae_posterior gan_discriminator
diffusion_score flow_logdet moe_route state_space_innovation spike_train
"""},
 "statistic":{
  "stat":"""
huber hodges_lehmann qn sn biweight_midvariance quartile_dispersion standardized_moment
factorial_moment cumulants l_moments bowley_skew moors_kurtosis hartigan_dip silverman_modality
gev gpd hill_tail pickands_tail extremal_index tail_dependence theil atkinson hhi
differential_entropy conditional_entropy partial_information_decomposition transfer_entropy
sample_entropy approximate_entropy fuzzy_entropy multiscale_entropy lempel_ziv mdl
precision_matrix sparse_precision robust_covariance weighted_welford ledoit_wolf
quantile_sketch_kll tdigest count_min intrinsic_dimension local_reachability_density
lofs hubness local_tangent geodesic_dimension graph_degree graph_motifs modularity betti
euler_characteristic persistence_entropy persistence_landscape persistence_image
pacf bispectrum trispectrum bicoherence wavelet_energy wavelet_coherence phase_locking
adf kpss phillips_perron hurst dfa allan_variance recurrence_quantification granger_predictability
lyapunov state_innovation cross_spectrum recursive_divergence
""",
  "matrix":"""
coherence commutator eigenvector_ipr spectral_gap spectral_moments resolvent
signed_curvature_mass tensor_cp tensor_tucker tensor_train
"""},
 "interaction":{"interaction":"""
partial_correlation cca svcca pwcca distance_correlation conditional_density conditional_mmd
conditional_covariance conditional_quantile conditional_independence continuous_mi continuous_cmi
cross_cumulant co_skewness co_kurtosis dhsic lancaster vine_copula hypergraph_interaction
cofiring odds_ratio lagged_mi transfer_entropy virtual_intervention cross_model_alignment
"""},
 "distance":{"dist":"""
reverse_kl chernoff neyman_chi_square cressie_read amari_alpha beta_divergence gamma_divergence
alpha_beta density_power bregman itakura_saito fisher kernel_stein psi csi histogram_intersection
general_f sinkhorn gromov_wasserstein fused_gromov_wasserstein partial_ot unbalanced_ot
wasserstein_fisher_rao max_sliced_wasserstein generalized_sliced_wasserstein wasserstein_barycenter
bounded_lipschitz dudley fisher_ipm sobolev_ipm neural_ipm classifier_two_sample density_ratio
conditional_mmd local_mmd deep_mmd multikernel_mmd levy prokhorov anderson_darling
survival_distance hazard_distance characteristic_distance laplace_distance mgf_distance cumulant_distance
copula_distance footrule kendall_distance rank_biased_overlap geodesic diffusion_distance
logdet von_neumann spectral_wasserstein grassmann chordal projector procrustes cca svcca pwcca
kernel_cka rv graph_edit graph_heat netlsd deltacon wl_kernel graphlet_kernel motif_kernel
community_distance persistence_wasserstein landscape_distance betti_distance euler_distance
soft_dtw derivative_dtw frechet edit_distance levenshtein functional_lp sobolev cross_spectral_distance
transition_distance acf_distance
"""},
 "representation":{"repr":"""
kde gaussian_density student_density vmf_density flow_density density_ratio score_model
ecdf quantile_function survival_function characteristic_function laplace_transform mgf
kernel_mean_embedding copula incremental_pca ica factor_model dictionary sparse_code
cp_tensor tucker_tensor tensor_train manifold knn_graph multiplex_graph hypergraph diffusion_map
isomap umap persistence_landscape persistence_image trajectory functional_curve spectral_measure
"""},
 "cluster":{"cluster":"""
online_spherical_kmeans online_kmedians online_kmedoids possibilistic_cmeans kernel_kmeans
bregman_clustering som growing_som growing_neural_gas competitive_hebbian spherical_dp_means
student_t_mixture dp_student mixture_factor_analyzers mixture_ppca dp_factor_model pitman_yor
hdp dependent_dp distance_dependent_crp indian_buffet hdp_hmm sticky_hdp_hmm infinite_hsmm
bayesian_split_merge streaming_variational smc denstream d_stream dbstream clustream
streamkmpp clustree adaptive_density optics_stream online_hierarchy cure rock chameleon
bayesian_hierarchy micro_macro spectral_online normalized_cuts ratio_cuts markov_clustering
leiden stochastic_block degree_corrected_block nonparametric_block diffusion_clustering
shared_neighbor hypergraph_clustering multiplex_clustering incremental_community
sparse_subspace low_rank_subspace spectral_subspace proclus clique subclu nmf_clustering
dictionary_clustering diffusion_map_clustering isomap_clustering umap_clustering
dec idec deepcluster swav iic scan vade multiview_kmeans multiview_mixture multiple_kernel_clustering
coregularized_spectral multiview_graph consensus coassociation evidence_accumulation
product_experts mixture_experts multiobjective_clustering adaptive_view_selection hierarchical_multiview
distribution_barycenters temporal_mixture
"""},
 "temporal":{"temporal":"""
mosum sprt glr shiryaev shiryaev_roberts bocpd adwin kswin hotelling mcusum mewma
kernel_change graph_change energy_change state_space_detector hmm_detector e_process confidence_sequence
"""},
 "model":{"model":"""
resnet_ssl vit_ssl mae simclr moco byol vicreg barlow_twins autoencoder vae diffusion normalizing_flow
ensemble adaptive_encoder rnn gnn gan moe neural_ode spiking
"""},
 "inference":{"inference":"""
streaming_variational truncation_free_variational particle_filter gibbs split_merge_sampling
pitman_yor_allocation dependent_dp hdp_inference
"""},
 "fusion":{"fusion":"""
rank_aggregation median maximum consensus multiple_kernel bayesian_averaging copula_fusion
pareto_fusion adaptive_reliability local_view_specialization
"""},
 "memory":{"memory":"""
kcenter_coreset density_sampling boundary_sampling adaptive_exemplar_budget archive approximate_index
"""},
 "search":{"search":"""
fractional_factorial sobol latin_hypercube hyperband successive_halving bayesian_optimization
evolutionary_search beam_search pareto_promotion
"""}
}
