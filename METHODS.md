# Method implementation coverage

The full scientific specification is in [RESEARCH_PLAN.md](RESEARCH_PLAN.md). It is substantially broader than the current implementation. A named item is not proof of a working or validated algorithm.

Run:

    python run.py list
    python run.py list --family cluster
    python run.py list --family distance

Registry states:
- implemented_unverified: executable source exists. CPU checks cover a subset, not every operator, parameter or input domain.
- planned: no executable algorithm registered; selecting it fails explicitly.
- online/offline/probe/standalone are operating modes, not validity or quality claims.

## End-to-end paths

| Path | Current state |
|---|---|
| Sample-level vector learning | DP-means, prototype–exemplar hybrid, diagonal NIG DP-GMM (collapsed Student-t MAP), fixed-concentration DP-vMF (uniform direction prior), fixed-K online K-means/soft GMM, fuzzy ART, decayed microclusters |
| Sample-level multi-view learning | Typed expression trees and bounded representative medoids, explicit per-view scales/weights, optional delayed births, adaptive residual radii, candidate expiration, recurrence, merges, exact-history splits |
| Window-level learning | Separate trailing-window distribution/covariance/other typed-view clustering; no semantic image accuracy claim |
| Offline controls | scikit-learn clustering/mixture adapters plus spherical K-means, alternating medoids, fuzzy C-means, k-center, density peaks, linkage, K-subspaces and optional graph communities/HDBSCAN |
| Historical comparator | Reconstructed DINOv2 fixed-K warm-start, hybrid score, tiny EMA and evaluator-only stream-label Hungarian mapping; original repository unavailable |
| Evaluation | Separate many-to-one calibration; development metrics, final-test lock, fixed and refitted checkpoint probes, ARI/NMI/AMI/homogeneity/completeness/purity and class metrics |
| Experiment control | One runner, JSON, deterministic cache, explicit configs, checkpoint/resume, capped typed expression/view search, one-field ablations, aggregate summaries |
| Data | Synthetic and CIFAR-10/100 loading; independent splits, IID, class blocks, recurrence, overlapping emergence |
| Neural features | DINOv2 4608D fused representation; patch/CLS/register tokens, selected pre/post module tensors, QKV/standard attention reconstruction, deterministic flip consistency, selected input/parameter gradients and sketches |
| Standalone derivative probes | Generic hooks, JVP/HVP and auxiliary reconstruction/entropy/contrastive objectives |
| Numerical library | Descriptive/robust statistics, discrete information, cross-covariance, CKA, HSIC, gradient conflicts, spectra, covariance/Gram, geometric/probability/transport/kernel/matrix/sequence distances, statistical tests and p-value adjustment |

## Scientific contracts and limitations

- No semantic labels or task boundaries reach primary cluster updates. The stream generator and evaluator can use labels; semantic calibration is supervised. Checkpoint probes are evaluator-only.
- DINOv2 configurations require a verified pinned revision and explicitly permitted download. CPU checks do not exercise real weights, CIFAR or GPU extraction. Reconstructed standard attention probabilities are not guaranteed to match every attention implementation.
- DP-GMM and DP-vMF are greedy sequential allocation approximations with proper prior predictive models, not exact posterior sampling. The DP-vMF likelihood concentration is fixed; adaptive concentration is not yet implemented.
- Multi-view distances are configured with fixed weights and scales. This is a heuristic representative-based geometry, not a Bayesian posterior. Merging uses retained representative coverage and splitting is allowed only if the complete assigned history is retained. Residual quantile radii are heuristic and not calibrated sequential coverage. The decayed microcluster control is not exact DenStream.
- Memory accounting is an explicit numeric state estimate plus fixed per-object estimates, not exact Python heap or GPU peak accounting. Cached experiment features and evaluator probes are not learner state.
- Final-test locking protects a particular run; it cannot prevent human inspection or external reuse of test data. The official test has not been evaluated.
- Search is finite and capped, not exhaustive over unbounded mathematics. It supports typed expression generation and view subsets; no automatic label-free promotion or calibrated multi-view learning yet.
- Full mathematical-domain and statistical-inference checks remain necessary for each method and input shape. Optional methods may require an extra dependency. Standalone helper functions are not all compatible with the main view grammar.
- Historical numbers (95.87% calibration and 95.53% separate historical test) are not reproduced results. The expanded mixture and recalled cluster counts remain unrecovered.

## Remaining research implementation

The historical catalog in src/catalog.py records research targets. Use the live coverage command for current pending identifiers. The original 22-item remaining registry backlog now has executable scoped implementations; this does not imply every method reproduces the full published algorithm, supports arbitrary pipelines, or has been independently scientifically validated. Remaining research work includes fidelity comparisons, real-model and large-scale benchmarks, broader compatible composition, calibrated structural decisions, exact resource measurement and independent confirmatory experiments.

No publication novelty, real-data accuracy, or continual-learning performance advantage is claimed.

## Additional Bayesian controls

Full-covariance NIW DP-GMM (dimension-capped), Pitman–Yor Gaussian mixture with weights n_k−discount and alpha+discount*K, spherical DP-means (cosine dissimilarity), and optional reproducible conditional sampling of allocations are implemented. These are sequential allocation approximations, not exact posterior inference or particle filtering. Full NIW covariance uses O(d²) state per component; default dimension cap is 64. The original diagonal model remains unchanged by default.

## Extended numerical estimators

Added robust location/scale, L-moments and cumulants, tail estimators, inequality, KL entropy/KSG mutual information, regularized CCA, distance correlation, dHSIC, sample/approximate entropy, intrinsic dimension, regularized precision, spectral summaries, generalized probability divergences, positive-vector beta divergence, Grassmann/projector/chordal geometry, Burg/von Neumann matrix divergences, rank and sequence comparisons, heat traces and optional persistence transport. KSG and kNN entropy assume continuous samples without tied neighborhoods; high-dimensional reliability remains an experimental question. Several multi-argument operators remain standalone until explicit pairing in view trees is supported. Max-sliced W uses a finite sampled projection maximum, and heat traces are not a complete graph invariant.

## Sequential evidence and paired views

Added bounded Student-t BOCPD, adjacent-window MOSUM/KS/kernel/energy/regularized Hotelling scores and simple Gaussian SPRT/Shiryaev/Shiryaev–Roberts evidence. `detect` independently calibrates the maximum score over a fixed null horizon and tests first alarms on separate synthetic paths. BOCPD truncates run-length mass; these are not universally calibrated thresholds. Fixed-window KS is not exact KSWIN. Paired operators use matching row alignment, with explicit column selection and fixed-bin discretization; higher-arity expression generation is capped. These detectors are a separate evaluation path, not yet a mandatory birth gate.

## Neural derivative extension

Added frozen activation/preactivation gradients, gradient-times-activation, input-space Hutchinson Hessian trace and Jacobian Frobenius estimates, single-probe Lanczos spectral moments, integrated gradients and seeded perturbation responses as DINO view sources. Their objective is flip consistency against a detached reference. Generic tiny exact categorical input-coordinate Fisher and empirical gradient second moment are separate helpers. These are not full parameter Fisher/NTK or full-network Hessian matrices. Actual DINO/GPU execution and estimator convergence remain unverified. A separate small CPU PyTorch workflow exercises analytic toy functions; no weights downloaded in that test.

## Particle inference

Fully adapted sequential importance/resampling for the diagonal conjugate DP or Pitman–Yor mixture is now implemented as a separate `particles` path. It maintains finite particles with sufficient statistics, updates weights by predictive likelihood, samples conditional allocations, and systematically resamples below an ESS threshold. Cross-particle component IDs are deliberately not aligned or scored as semantic identities. Memory exhaustion fails rather than truncating the target distribution. This is an approximate posterior over partitions, not exact inference; particle impoverishment remains possible.

## Label-free selection

Added a common raw-vector or fixed 8×8 RGB block-mean target. Fit cluster-conditioned target means from unlabeled calibration observations; development MSE is normalized against the calibration global-mean baseline. The Pareto front minimizes relative MSE, unsupported fraction, estimated state and stream latency among matching data/split manifests. This is a diagnostic common-target proxy, not a semantic objective, and it does not yet automatically promote or stop experiments. Completed runs can be skipped by exact configuration hash. No test data or semantic labels are used for this ranking.

## Adaptive fusion extension

ViewEngram can optionally learn global weights using a bounded EMA of each view's normalized pre-update discrepancy margin between the assigned medoid and its closest alternative. Fixed prior weights and a minimum prior-mixture fraction prevent automatic removal of views. Weight updates are causal and checkpointed; fixed fusion remains default. This is a self-consistency heuristic with possible confirmation bias, not calibrated reliability or a proof of better discovery. Adaptive weights alter the geometry of existing representatives, so comparison against fixed weights and separate null calibration are necessary. A bounded monotone distance transform is also available, but is not rank voting.

## Graph, topology and transport extension

Added weighted kNN graphs, normalized Laplacian heat signatures, DeltaCon affinities, Weisfeiler–Lehman kernel-induced distances, optional time-limited graph edit, Betti curves, persistence entropy, fixed-grid landscapes/images, entropy-inclusive debiased Sinkhorn and POT GW/FGW/partial/unbalanced transport. Unbalanced transport returns ground cost rather than the full regularized objective; graph edit may be a timeout upper bound; GW/FGW have local solutions. Optional POT numerical smoke tests require the extra dependency. Graph and persistence view expressions use the same typed registry.

## Streaming density extensions

Added `denstream_cold` (exponentially fading CFs, nearest potential/outlier insertion, promotion and periodic DenStream-form pruning, optional approximate macro connectivity) and `clustream_micro` (bounded online microclusters with stale removal or nearest-pair merge). They are explicitly named variants: the former skips offline DBSCAN initialization and its macro connectivity is simplified; the latter does not implement the original pyramidal time-frame history or macro clustering stage. Standard exact published implementations remain separate targets. Evaluation currently measures microcluster IDs, not macro partition quality.

## CIFAR setup and batching

Pinned upstream DINOv2 commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` (verified through upstream GitHub), added CIFAR-100 configuration and explicit CLI download opt-in. Fixed-shape batched cache warming for frozen independent vector features; padding repeats a current batch item. Training still consumes observations sequentially and does not fit global transforms or inspect future cache entries. Cache keys include source code, actual weights, transforms, views, device, batch size and dependency versions. Batch size is part of the numerical experiment configuration; real-model equivalence and GPU throughput have not yet been measured. Multi-view/gradient pipelines remain single-image.

## Extended conditional and distribution signatures

Added conditional discrete entropy, continuous kNN conditional MI, discrete transfer entropy, lagged MI, conditional covariance/quantiles, cross-cumulants, co-moments, SVCCA, robust/sparse covariance, extreme-value fits, local density/hubness, PACF, DFA, cross-spectrum and other statistics. Added fixed-grid density/CDF/quantile/transform signatures and RFF kernel means, additional probability and distribution divergences. Multi-input operations require aligned observations; row-paired distances remain standalone unless alignment is explicitly represented. No universal validity for temporal statistics on unordered token rows. GEV/GPD and kNN estimators require sufficient support; KDE grids and transform parameters are configured, not learned on future data.

## Competitive and spectral controls

Added causal fixed-K spherical means, stochastic L1 medians, bounded reservoir L1 medoids, and growing neural gas with aged edges, accumulated errors, insertion and resource limits. The medoid and median variants are sequential approximations, not exact batch optima. Added offline RBF kernel K-means, normalized/ratio cuts, Markov clustering, NMF/dictionary/Isomap clustering and optional Leiden. Dense affinity algorithms use sample caps; offline controls do not qualify as continual discovery.

## Experiment designs and independent promotion

Finite Sobol, Latin hypercube, random and regular two-level half-fraction designs are available. Discrete collisions are deduplicated and deterministic fill is used if required. `promote` screens candidates on explicitly supplied complete development protocols, ranks by label-free Pareto layers and promotes between independent rungs; it does not resume short prefixes, implement standard Hyperband, or examine test labels. Shape-level resource estimates are not measured peak allocations. Added gradual/rare-burst orderings and evaluator-side temporary noise, brightness and vector rotation shifts; all preserve disjoint probe sets. These are controlled synthetic/covariate benchmarks, not evidence of realistic continual-learning superiority.

## Additional neural and raw probes

Integrated RGB histograms, LBP texture, Sobel gradients and fixed Haar subband summaries; DINO firing masks, top-k activation values, QKV gradients, parameter-gradient×weight and per-selected-parameter gradient norms. Added standalone exact finite-coordinate NTK, GGN, Jacobian spectrum, parameter Fisher and virtual SGD probes with explicit element limits, plus directional third derivatives. These are generic functional helpers, not full-backbone exact geometry or infinite-width NNGP. Real DINO execution remains unverified, and exact parameter geometry is not yet a DINO view source.

## Local Engram specialization and memory

Added optional per-component pre-update discrepancy margin EMA, support-dependent bank size, dormant representative compression, and a configurable CUSUM residual gate on candidate promotion. These are label-free heuristics, not a calibrated posterior or guaranteed sequential test. Local weights change assignment geometry; representative merge/split checks remain global and reset affected local reliability. Compression loses exemplar information and is charged within learner state; it is not a free external archive. CUSUM requires independent null calibration for any claimed false-birth control. Defaults preserve previous fixed behavior.

## Finite-stick variational approximation

Added a separate causal truncated stick-breaking Gaussian mixture, with expected log mixture weights, expected conjugate Gaussian log likelihood and one-pass fractional sufficient-statistic updates. Active factors are defined by a declared support threshold; the truncation is a resource/model capacity, not a class count. This is a variational assumed-density approximation, not a full batch ELBO solver or truncation-free streaming variational inference. All allocated factors count toward the numeric budget. Predictive responsibilities are approximate and not independently calibrated.

## Local SSL adapters and deep controls

Added torchvision ResNet-18/50 and ViT-B/16 local frozen checkpoint adapters, requiring a SHA256-verified plain state dictionary without classifier and explicit provenance. No claim that arbitrary local weights are self-supervised; source/normalization must be verified by the experimenter. These adapters support embeddings and selected activation/gradient probes, plus CNN spatial/channel Gram matrices. Actual checkpoint integration has not yet been tested with supplied SSL weights. Added offline vector DEC/IDEC with autoencoder pretraining, Student-t assignments, global target refinement and optional reconstruction objective; these transductive baselines are not online learners and require a configured fixed K.

## Evaluation and resource reporting

Soft calibration can accumulate fractional normalized existing-component responsibilities, falling back to hard assignments for geometric methods. B-cubed scores, probe fragmentation, occupied/effective component counts, singleton fraction, weakest-three recall and selective accuracy are reported. Added process-lifetime peak RSS and CUDA allocator peaks (where supported), separate from learner numeric bytes. These do not measure exact object heap or isolated method peak allocations. Development-only paired reports match data/split/model/seed manifests and report seed differences, t and bootstrap intervals; they do not establish independence or sufficient statistical power automatically.

## Temporal Bayesian allocation and shared multi-view mixtures

Added `hdp_hmm_online_path` and `sticky_hdp_hmm_online_path`, single-path approximations using transition counts, global-table counts and collapsed NIG emissions. These sample global-table indicators conditionally after a hard MAP or sampled state allocation. No backward state resampling, global posterior smoothing or exact HDP-HMM inference is claimed. Independent frozen probes use emission likelihood and occupancy rather than the final stream transition row. The original HDP/HDP-HMM inference targets remain planned. Added `bayesian_multiview_dp`, one shared DP allocation with independent conjugate Gaussian vector-view likelihoods and per-view priors. Correlated views can double count evidence; the demonstration config is a smoke test, not evidence for the independence model. Geometric view distances are not used for Bayesian assignment; weights/scales must be one. Both methods fail explicitly at capacity, preserving their declared model rather than silently truncating the allocation law.

## Conditional information and additional geometry

Added discrete two-source Williams–Beer I_min PID, biased Lancaster interaction, categorical matched-stratum conditional MMD, regularized fitted-Gaussian Fisher divergence, Gaussian-target RBF KSD, debiased soft-DTW and derivative DTW, recurrence quantification, optional wavelet energy, and descriptive Granger regression predictability. PID is one estimator/convention, not a universal decomposition; no class labels are used as learner conditions. Conditional MMD needs an explicit integer-coded observed condition column and sufficient shared support. KSD is a one-sample statistic, not a symmetric distance. The PSD distance compares unpaired spectra and is intentionally not registered as cross-spectral distance. Euler curves are a standalone multi-diagram helper. Corrected the Hellinger import in generalized f-divergence.

## Integrated selected-parameter geometry

DINO and local SSL adapters now expose `parameter_ntk`, `parameter_ggn`, `parameter_jacobian_spectrum`, `parameter_feature_fisher`, `parameter_virtual_update` and `parameter_third` as typed view sources. Explicit parameter tensor names, output-coordinate subsets and element caps prevent dense full-network geometry. NTK is a self-output Gram of selected-coordinate Jacobians; GGN uses a squared feature-consistency objective with detached flipped reference. The feature Fisher requires explicit opt-in to a synthetic categorical softmax model over feature coordinates, not semantic labels or a supervised classifier. Functional parameter probes do not mutate the backbone. Exact higher derivatives may be unsupported by some attention kernels; errors are explicit. Small analytic tests do not verify real DINO GPU execution.

## Finite adaptive search

Added `optimize` for finite explicitly capped categorical spaces: Gaussian-process expected improvement with fixed RBF kernel on one-hot levels, elite-neighborhood beam selection, and crossover/mutation evolutionary selection. Each candidate is evaluated on a declared seed set with a common raw-target development objective plus optional coverage and state-byte penalties. No semantic or test metric participates. Completed trials are resumed by exact spec/config hashes; failures are recorded and excluded. This is a small finite-space search, not continuous Bayesian optimization, a general evolutionary population scheduler, or full Hyperband. One-hot categorical distances do not encode ordinal hyperparameter magnitudes.

## Additional sequential evidence and null stress tests

Added bounded known-variance Gaussian GLR, Gaussian-mean mixture likelihood-ratio e-process, specified-reference MEWMA and directional MCUSUM, and bounded-observation full-cut window scanning. The latter is ADWIN-inspired, not an exact ADWIN implementation. The e-process has a Ville threshold only under its declared iid Gaussian null and fixed prior; no universal guarantee under correlated/heavy-tailed data. `detect` now supports independent Gaussian, Student-t, stationary AR1 and uniform null paths, with controlled mean/variance/correlation changes and empirical finite-horizon calibration. The optimizer also enforces a one-hot encoding allocation cap.

## Streaming sketches and tensor signatures

Added mergeable Count-Min frequency estimates and checkpointable randomized fixed-capacity level compaction for quantiles. The latter is not the optimized KLL algorithm, and no unverified error guarantee is asserted. Tensor support adds explicit reshape (no implicit axis flattening), HOSVD/Tucker cores, TT-SVD reconstruction, fixed-rank spectral/residual signatures and optional TensorLy CP-ALS summaries. Tensor outputs may be explicitly flattened for vector methods; degenerate factor bases can rotate, so invariant spectra/residuals are preferable. These sketches are standalone numerical/state helpers, not yet substitutions for every learner's residual bank.

## Robust and low-rank offline mixture controls

Added fixed-degree-of-freedom diagonal multivariate Student-t mixture EM (a shared observation/component latent precision, not independent coordinate t factors), Gaussian mixture of factor analyzers and mixture PPCA with diagonal/isotropic residual noise. Factor EM estimates conditional latent Gaussian moments and joint mean/loading updates; variance floors and size caps are explicit. These are fixed-K transductive controls through `offline`, not DP-t or DP factor-model inference. Their likelihood improvement is checked on synthetic examples; no real-data accuracy claim is made.

## Typed search coverage

Recursive generation now filters incompatible expression types before consuming the accepted-expression limit, bounds attempted expressions separately, reports rejected reasons and supports ordered or explicitly symmetric arguments with optional repeated operands. Directional is the conservative default; no broad algebraic equivalence claims are made. Distance parameters are checked at catalog construction; shape and aligned-row constraints still need runtime checks. `coverage` reports live registry identifiers and declared statuses rather than an inflated percentage of scientific completion. Tensor reshapes now retain explicit axis metadata in the view result.

## Sparse density-grid streaming

Added D-Stream-inspired sparse fading grid cells with fixed density thresholds, periodic pruning and optional macro connectivity of face-adjacent dense cells. Transitional cells attach without bridging dense groups. Macro IDs reuse previous IDs by member overlap where possible; micro and macro assignments are distinct modes. Fixed thresholds and finite sparse storage do not reproduce the original adaptive density/sporadic-grid rules. The main smoke configuration evaluates micro IDs. Fixed the coverage CLI's local-variable shadowing and added CLI regression tests.

## Recency Bayesian allocation and vector memory policies

Added `recency_dp_gaussian` with exponentially fading allocation support and optional power-likelihood discounted emission sufficient statistics. Lifetime counts remain separate. With zero decay this reduces to the existing hard-path diagonal DP-GMM allocation; the nonzero-decay model is an explicit approximation, not exact dependent-DP inference. Added reservoir, central, boundary, density and farthest-first candidate-bank policies to vector Engram, preserving the default central-diverse policy. These policies act only on retained exemplars plus the incoming observation; no claim of whole-history optimal coresets. Density and boundary selection may bias coverage. The sparse-grid macro component count now reports macro groups, not cells.

## Shared-density streaming graph

Added bounded DBSTREAM-inspired microclusters with fading support, Gaussian-neighborhood center steps, shared-coverage edge counts and normalized connectivity of supported nodes. Separate micro and macro prediction modes preserve the distinction between representation cells and discovered groups; macro IDs reuse historical overlap when possible. The original DBSTREAM center separation and cleanup rules are not claimed. Missing edges under numeric capacity are counted, and independent frozen predictions do not mutate the graph. Exact DBSTREAM remains planned.

## Block-vectorized Bayesian scoring

Vector Engram DP-GMM and Pitman–Yor modes can use `score_batch_size > 1` to compute conjugate predictive log densities in bounded component blocks. All components and the new-component prior are still considered. This is a numerical acceleration of the same diagonal NIG model, not approximate indexing or a new statistical inference method. The work-byte cap bounds estimated array shape, not actual allocator peak; roundoff can affect exact ties. Scalar scoring remains the default and equivalence is tested on synthetic scores and allocation trajectories. Real large-K throughput has not yet been benchmarked.

## Absolute and relative view fusion

Added weighted median and maximum distance aggregation, plus weighted average ranks and winner-vote consensus across components. Relative ranks use per-view hybrid medoid/exemplar scores among absolutely compatible components; ties resolve by absolute weighted score and component ID. Novelty and candidate confirmation still use absolute distances. Structural maintenance uses absolute distances. Maximum treats all nonzero-weight views equally and weighted median can ignore minority-view disagreement; thresholds must be calibrated separately. These heuristic fusion controls are not likelihoods.

## Additional hierarchical and density controls

Added bounded full-subset CURE representative-point agglomeration, ROCK link-goodness agglomeration on a declared radius graph, shared-nearest-neighbor density clustering with DBSCAN core rules, and fixed-scale possibilistic C-means. ROCK can stop above the requested K if positive links are exhausted; PCM typicalities are not probabilities and coincident centers are possible. These are offline controls, not causal learning. Dense graph/agglomerative methods have sample caps; CURE does not implement its optional sampling/partition acceleration.

## Additional distribution, graph and temporal comparisons

Added finite empirical bounded-Lipschitz transport (truncated Euclidean ground metric with the max-norm/Lipschitz convention), finite random-direction maximum sliced Wasserstein (lower bound on the directional supremum), univariate empirical Levy distance, aligned graph heat-kernel distance, induced three-node graphlet signatures/kernel/distance, ACF profiles, smoothed categorical transition matrices/distances, and normalized-time interpolated functional Lp discrepancy. Graphlet kernel is registered as a kernel, not a distance. Graph heat requires known aligned vertices; functional Lp is a discrete quadrature approximation, not dynamic alignment. Transport and graph computations have explicit size limits.

## Optional indexed geometric Engrams

Added incremental Euclidean p-stable projection hashing, with fixed random Gaussian projections and offsets, per-centroid bucket updates, exact hybrid/centroid score reranking, and full enumeration if no shortlist candidate passes the novelty threshold. This preserves the original full-search birth decision (assuming finite scores) but may select a different existing component. Optional periodic exact comparisons log assignment agreement on the pre-update state; audit observations do not override the approximate assignment. Frozen evaluation uses the same shortlist policy with new components disabled. The index is reconstructed from current centroids on restore; numeric bytes include projection arrays and conservative bucket metadata estimates, not exact heap or transient peak. This path is not used for Bayesian scores and no speedup/recall claim is made before real-data benchmarking.

Alternative discrepancy implementations retain separate IDs (`max_sliced_wasserstein_random`, `levy_bisection`, `graph_heat_aligned`, `acf_profile_distance`, `categorical_transition_distance`, `functional_lp_interpolated`) to preserve previously registered estimators and typed contracts. These are not six independent new mathematical divergence families. Registry collision found by CI corrected; legacy `transition_distance` still accepts matrix pairs.

## Configurable auxiliary neural probes

DINO and local SSL loss/gradient probes now accept explicit `objective` and `augmentation` dictionaries. Cosine consistency remains the default; MSE, L1, Huber and synthetic feature-softmax KL, JS and cross-entropy are additional objectives. Categorical variants require explicit `categorical_feature=true` in view specifications. Horizontal/vertical flips, identity, 90-degree rotation, fixed seeded Gaussian perturbation and a central mask operate on preprocessed images. These are pairwise feature-consistency probes, not reconstruction, semantic classification, or training a contrastive model. DINO's simple derivative branch preserves its historical symmetric default and optionally detaches the target; internal derivatives and local adapters use a detached target. Jacobian/perturbation probes independent of a loss and the selected-parameter geometry keep their own defined objectives. Added aggregate retrieval, fallback and periodic assignment-audit diagnostics for indexed Engram. Tiny tensor tests do not validate real DINO execution.

## Robust online DP allocation

Added `dp_student_adf`, a cold-start CRP allocation with fixed-scale multivariate Student-t emissions (one shared Gamma latent precision per observation), Gaussian location prior and generalized Gauss-Laguerre integration. After each hard assignment, the conditional location posterior is approximated by its diagonal Gaussian moment match. It is not an exact DP-t posterior, does not learn a full scale matrix, and quadrature can lose accuracy for extreme tails/high dimensions; report sensitivity to quadrature order and dimensionality. Numeric state and estimated work-array caps are explicit. Independent frozen evaluation disables new allocation. Synthetic tests cover prior predictive integration, robust latent precision, capacity and deterministic resume.

## Merge-reduce stream summaries

Added a StreamKM++-inspired weighted merge-reduce quantizer. Each binary level stores at most a configured number of representatives; a carry compresses two summaries by weighted k-means++ initialization and Lloyd iterations. The full represented mass and weighted first moment are conserved. The numeric budget is conservatively reserved at initialization; max-level exhaustion fails without mutation. Representative IDs are not stable semantic identities: compressions retire IDs, and the prequential prediction refers to the previous summary. This is a bounded stream-memory comparison, not an exact StreamKM++ reproduction or a provable epsilon-coreset. No semantic K or labels are used, and no macro clustering is implied.

## Additional deep vector clustering controls

Added `iic_vectors` (negative mutual information of paired noisy-view cluster assignments), `scan_vectors` (fixed-feature nearest-neighbor agreement and marginal entropy), and `deepcluster_vectors` (alternating K-means pseudo-targets and class-balanced neural embedding updates). These are offline fixed-K adaptations of the respective objectives to the existing vector pipeline, not full published image-model reproductions. SCAN's optional confidence-based self-label stage is absent, and IIC's image augmentation/overclustering heads are not reproduced. DeepCluster uses a small MLP, not image-backbone fine-tuning. Original planned identifiers remain distinct. Synthetic tests verify objectives, gradients and runner dispatch, not scientific superiority.

## Adaptive acceptance correction

All multi-view fusion modes now select among absolutely compatible existing components when any are available, not simply the nearest component irrespective of its radius. If every component rejects, the observation remains novel. Frozen predictions ignore radii by design but abstain when every discrepancy is nonfinite (e.g., disjoint-support KL). This corrects an adaptive-radius false-birth edge case, not a calibrated novelty guarantee. Regression tests cover each fusion mode and nonfinite support mismatch.

## Swapped assignments and variational deep mixtures

`swav_vectors` uses paired noisy features, normalized trainable prototypes, log-domain finite Sinkhorn balancing and swapped prediction. `vade_vectors` uses an MLP autoencoder warm start, diagonal GMM initialization and a Gaussian latent mixture ELBO with factorized posterior responsibilities optimized analytically for expected KL. Both are fixed-K offline vector-domain controls, not original image-model reproductions. Neither claims continual representation learning. SwAV balancing is approximate at finite iteration count; VaDE fixes the observation variance.

## Nonlinear and higher-order spectral signatures

Added fuzzy entropy with explicit distance/scale convention, segmented bispectrum and fourth-cumulant trispectrum real/imaginary signatures, squared bicoherence at specified FFT tuples, rescaled-range Hurst slope, local PCA variance profiles, optional ADF/KPSS/Phillips–Perron statistics and time-aggregated CWT coherence. Optional statsmodels/arch/PyWavelets dependencies are lazy. These are descriptive finite estimators, not universal stationarity tests or evidence of causation; sparse/zero-energy support is handled explicitly. No local wavelet-coherence map or theoretical polyspectral consistency is claimed.

## Collapsed partition MCMC

Added offline diagonal NIG DP Gaussian Gibbs sweeps and reversible random anchored split/merge Metropolis–Hastings moves. The split allocates non-anchor members by fair coin, and the merge is deterministic conditional on the chosen anchor pair, with the corresponding proposal ratio. This is not restricted-Gibbs split/merge or online inference. The final partition is one posterior sample, with log-joint trace and acceptance counts available via the fit helper. Sample and dimension caps bound repeated all-past access. No semantic K, no labels and no claim of mixing/convergence.

## Causal adaptive vector encoder

Added `adaptive_autoencoder_engram`: a small NumPy tanh autoencoder learns reconstruction by clipped SGD after each prequential decision, optionally using a bounded replay sample from raw exemplar banks. Assignment uses the current latent medoid and nearest exemplar; raw exemplars are re-encoded every prediction, avoiding stale latent coordinates. The encoder and decoder weights are charged to numeric state; replay uses only previous exemplars. The encoder updates even if a capacity rejection prevents memory insertion. `train_encoder=false` gives a matched fixed random encoder control. This is downstream feature adaptation, not DINO fine-tuning, and no exact whole-history latent sufficient statistics or retention guarantee is claimed. Replay and raw feature dimension are capped by configuration; actual transient peak requires measurement.

## Bracket scheduling and local isolated workers

`hyperband` implements standard bracket counts and successive elimination with explicitly configured increasing independent development-stream rungs. It uses a common raw-target proxy, coverage and optional byte penalty; never official-test metrics. It does not carry checkpoints across rungs and is not exact continuation Hyperband. `parallel` schedules independent resolved configs on explicit CPU or CUDA slots in fresh subprocesses, limiting BLAS threads and isolating logs. Device selectors, return codes and output paths are recorded; identical configs are rejected. GPU execution requires hardware and has not been verified. CPU scheduling and bracket dry-runs are tested. The resource estimate is approximate.

## Independent structural-policy null calibration

Added `calibrate-structure` for finite candidate grids on independent stationary Gaussian, Student-t and AR(1) vector paths. The entire learner policy is rerun for each path; any selected post-warmup birth/merge/split is an alarm. Simultaneous one-sided exact binomial upper limits (Bonferroni across candidates and null families) determine whether any policy satisfies the configured finite-horizon alarm target. A separate seed stream evaluates the selected policy on null and shifted paths. This controls the specified synthetic alarm event under the path-sampling assumptions, not semantic correctness or universal false birth/merge/split guarantees; valid duplicate cleanup can count as an alarm. No true class labels or final test data are used. The default smoke specification deliberately uses a loose alarm target; scientific runs require a predeclared target and sufficient independent paths. The selection is conservative and may select no policy.

## Offline collapsed HDP franchise inference

Added `hdp_window_gibbs`, a collapsed Chinese restaurant franchise sampler with proper diagonal NIG emissions. Customer moves sample an existing local table or a new table serving an existing/new global dish; table dish moves integrate the marginal likelihood of all customers at that table. Groups are fixed consecutive index windows, never evaluator task/domain labels. The global dish partition is the readout. This is a bounded offline Gibbs comparator, not a causal HDP-HMM or a posterior convergence certificate. The original single-path temporal franchise learners remain distinct.

## Overlapping nonparametric latent features

Added a bounded offline linear-Gaussian Indian buffet process sampler. Existing binary indicators use collapsed Gaussian likelihood and Bernoulli conditional odds; singleton-feature counts are proposed from the Poisson conditional prior and accepted by the likelihood ratio. Over-cap proposals are rejected (resource-truncated posterior). The `latent` runner outputs binary feature allocations, posterior mean loading weights, and reconstruction/coverage metrics; it never uses exclusive partition accuracy or semantic labels. This is not online IBP inference, nor a mixing guarantee.

## Finite IPMs, empirical transport and conditional density

Added positive-domain alpha-beta divergence, pooled tail-weighted CDF discrepancy, finite empirical Prokhorov coupling, Dudley dual LP with sum-norm convention, circular random-slice Wasserstein, regularized finite-RFF Fisher and Sobolev IPMs, held-out logistic two-sample separation, nonnegative least-squares density-ratio model/Pearson plug-in, Gaussian product-kernel conditional density at fixed queries, finite extrapolated RBO discrepancy and discrete hazard profiles. These finite estimators are not all metrics: classifier scores have sampling noise, the in-sample density ratio is regularized and need not vanish at identical finite inputs, and nonlinear slice collections are finite. No semantic labels are used. LP sizes and feature counts are bounded. Conditional density requires aligned rows; source-discriminator targets identify only the compared sample sets.

## Additional statistical signatures and aligned comparisons

Added optional Hartigan dip statistic, finite-grid Gaussian KDE critical bandwidth approximation, kNN-path local dimension estimate, partition modularity and variation of information, prefix-fit autoregressive innovations, finite Rosenstein-style divergence slope, directional ridge PWCCA and aligned CCA/SVCCA distances, single-degree Euler comparison, and fixed-direction normalized vMF density. BIC-style Gaussian code length is registered separately from general MDL. The critical bandwidth and divergence slope are descriptive, not calibrated modality or chaos tests. Temporal operators need ordered rows. Pairwise canonical correlations and modularity are standalone where the view grammar cannot guarantee alignment. Equivalent names for existing exact estimators are explicitly aliases (not additional mathematical discoveries). The conditional MMD alias retains the existing matched categorical strata convention; graphlet/motif alias refers to the existing three-node count kernel.

## Manifold and subspace controls

Implemented density-normalized diffusion maps and offline diffusion clustering, Isomap and optional UMAP embeddings, UMAP clustering, Lasso self-expression sparse subspace clustering, shape-interaction spectral subspace clustering, and a separate ridge subspace comparator (not robust LRR). SUBCLU-style bounded Apriori enumeration returns overlapping subspace clusters and is a standalone catalog, not an exclusive partition. Embedding methods fit only supplied rows; fitting on a trailing window does not make its coordinate system globally aligned. No causal or held-out inference claim is made. Added a regression correction permitting one evaluation row for vMF densities.

## Expanded evaluator and statistical tests

Optional `eval.extended_metrics=true` adds bounded Euclidean intrinsic metrics (silhouette, Davies–Bouldin, Calinski–Harabasz, Dunn, within-probe quantization MSE), calibration-support summaries, confusion matrices and readout-score selective-risk curves on frozen development/test evaluations. Intrinsic vector metrics deliberately abstain for heterogeneous view learners; scores are not assumed calibrated. Added sign, known-variance z, variance ratio, ANOVA/Kruskal/Brown–Forsythe, Pearson/G/Fisher categorical tests, Mardia asymptotic normality statistics, Welch TOST, circular moving-block bootstrap means, AIC/BIC and Bonferroni. These helpers declare assumptions and do not automatically authorize structural decisions. No label-based feedback reaches learner updates.

## Further causal sequential evidence controls

Added a KSWIN-style random old-reference KS score (first-alarm experiments, not the full resetting algorithm), Crosier-style multivariate CUSUM, a fixed-bet Hoeffding mixture log e-process for bounded conditional means, a summable-alpha Hoeffding confidence sequence, fixed linear-Gaussian Kalman innovation scores, and fixed finite Gaussian HMM predictive-surprise filtering. All integrate with `detect`. The confidence sequence and e-process guarantees require the declared bounded conditional-mean null and no unaccounted resets. Kalman/HMM parameters are externally specified; this does not implement unknown-state Bayesian inference. Real-stream threshold validity is not implied by synthetic path calibration.

## Topological maps and block-model controls

Integrated fixed-grid online SOM, competitive Hebbian nearest-pair edges with winner prototype updates, and a separately named growing grid threshold variant. Map topology and edges count toward numeric state. The growing grid is not a published GSOM reproduction. Added offline right-sided separable Bregman clustering (KL, Itakura–Saito, squared), beta-Bernoulli fixed-K block coordinate MAP, degree-corrected Poisson profile objective, and collapsed beta-Bernoulli CRP block Gibbs sampling. Graph controls construct an unlabeled binary kNN graph on supplied offline rows, with bounded repeated objective calculations. Degree-corrected block inference uses the multigraph likelihood convention for a binary graph. Nonparametric sampler is a single final draw, not a convergence claim. No semantic K is used for the CRP model; fixed-K maps and comparators use declared K as controls.

## Extended neural observables

Integrated selected linear-unit synaptic contributions (optional bias), elementwise activation derivatives, normalization input/output joint rows, explicitly declared identity residual branches, standard attention probability/logit derivatives reconstructed from the actual projection-input gradient, and selected patch-token parameter gradients for spatially preserving perturbations. Attention reconstruction must match actual module output; unsupported masks/normalization fail. Token gradients are bounded in selected parameters/tokens. Added analytic fully connected infinite-width ReLU NNGP, bounded higher directional derivatives and virtual SGD/momentum/Adam/RMSProp probes. NNGP is not DINO geometry; optimizer state is supplied, not evolved on frozen weights. Actual pretrained model/GPU execution is still required.

## Numerical representations and subspace catalog runner

Added local FastICA, fitted factor covariance, standalone learned dictionary/codes, sparse coding against fixed atoms, CP/Tucker/TT reconstruction in original coordinates, delay trajectories, interpolated curves, one-sided spectral masses, signed single-degree Euler curves, aligned multiplex block adjacency and thresholded incidence hypergraphs. Local fitted coordinates are not globally aligned; tensor reconstruction returns numerical arrays, not an assertion that factors are unique. The `subspace` runner saves SUBCLU-style overlapping clusters without exclusive partition metrics. Additional evaluator-only blur/rotation/resolution/color/combined image shifts and variance/heavy-tail/outlier/autocorrelation/mean/zero-missingness vector shifts preserve probe splits. Zero imputation is an explicit corruption, not a native missing-data likelihood. Fixed module pre-hook capture for in-place activation inputs.

## Aligned-vector multiview comparators and Pareto assignment

Added offline shared-label weighted K-means, independent diagonal Gaussian multi-view mixtures, fixed weighted RBF kernel spectral clustering, partition coassociation/consensus, weighted average-link hierarchy, fused kNN graph spectral clustering and pairwise co-regularized spectral eigenspace alternation. `multiview-offline` consumes aligned vector views; the algorithms use their declared geometry rather than silently applying arbitrary configured divergences. All are transductive fixed-K controls. Online `pareto` fusion selects from the nondominated compatible candidates and resolves ties by the existing absolute weighted discrepancy; novelty uses the absolute gate, not Pareto rank. This is a deterministic heuristic, not proof of a unique multiobjective optimum. The full evidence-accumulation, model-averaging and copula-fusion targets remain distinct.

## Dependent link and robust emission posterior controls

Added a bounded offline distance-dependent CRP with self/earlier directed links and explicit index-distance decay; Gibbs scores connected-component NIG marginal likelihoods. Added a DP mixture of multivariate Student-t emissions with fixed degrees of freedom, diagonal scales, shared latent Gamma precision per vector, and independent coordinate NIG priors. Collapsed label updates alternate with conditional parameter/precision draws. Both integrate through `offline`, return a final posterior draw, and use no semantic class count. Neither is causal inference or a posterior convergence certificate. The existing online robust ADF and recency-weighted learners remain distinct. ddCRP is not an exact dependent-DP random measure.

## Quantile sketches and explicit distribution geometry

Added upstream DataSketches KLL and t-digest quantile adapters with optional dependency tests; these are local summaries of supplied observations, not yet persistent cluster-state sketches. Added recursive adjacent-block discrepancies, exact 1D W2 quantile barycenter evaluated on a finite grid, W1 of within-cloud geodesic/diffusion distance distributions, fixed-anchor localized weighted MMD, exact-stratum conditional permutation test, Gaussian copula correlation and log density correction, and finite log predictive model averaging. The graph shape discrepancies do not solve pointwise manifold alignment. Conditional permutation validity requires exchangeability within discrete strata. Copula and Bayesian averaging are standalone probabilistic operators; they require calibrated CDFs or valid predictive densities, respectively, and are not mixed into geometric novelty scores.

## Local generative architecture adapters

Added small MLP autoencoder, VAE, affine-coupling normalizing flow, epsilon-prediction diffusion and GAN discriminator/generator architectures. `train-auxiliary` accepts an explicitly provisioned training-only `.npy` matrix and provenance, trains without semantic labels, writes a plain tensor state dictionary plus SHA256/provenance manifest. Frozen adapters accept vectors or fixed flattened CIFAR images; probe embedding, reconstruction residual, VAE posterior mean/log variance, flow log determinant, diffusion score at an explicit noise level, GAN realness logit, auxiliary objective and input gradient. Diffusion noise is fixed per row for batch-invariant extraction; VAE negative ELBO uses one fixed reparameterization sample. These are small vector-domain implementations, not pretrained large image generators. Caller must enforce independent pretraining data; supplied provenance is not attested. No official test data is opened during auxiliary pretraining.

## True checkpoint-continuation successive halving

Added `successive-halving` with explicitly increasing prefix budgets of a fixed full stream. Each candidate retains its own original config, split hashes, learner and event cursor; promotion resumes the same checkpoint. Partial runs are marked paused, emit unlabeled common-target reconstruction scores only, and cannot be final-test locked or calibrated through frozen-run operations. Full-length finalists use ordinary evaluator semantics. Intermediate ranking uses fixed unlabeled development/calibration targets, coverage and optional numeric-state penalty; semantic scores are not selection inputs. Short prefixes may omit later regimes, unlike independent complete-stream rungs. Rung records allow replaying completed comparisons; failed trials are retained as failures, not silently retried. Update charges conservatively count allocated updates, not exact executed work after recovery. This does not alter the independent-rung Hyperband implementation.

## Grid subspaces, robust LRR and hypergraph clustering

Added bounded CLIQUE-style grid enumeration with Apriori dense-unit filtering and face-adjacent connected units; returns overlapping memberships through `subspace --algorithm clique`, without original MDL pruning. Added robust low-rank self-representation solving the nuclear norm plus column L2,1 error objective with split augmented-Lagrangian iterations and explicit primal feasibility check. Feasibility alone is not a full optimality certificate. Its spectral partition is offline and distinct from the ridge control. Added normalized feature-incidence hypergraph spectral clustering, requiring nonisolated vertices. Both exclusive controls are callable through `offline` with declared K; no causal or inductive inference claim.

## Native ADWIN/KSWIN and graph drift monitoring

Added optional River ADWIN and KSWIN adapters retaining upstream drift-alarm and reset semantics, with explicit update-count cap. Native binary alarms integrate into the independent-path detector experiment using `threshold_mode=native_alarm`; this mode measures alarm rates and does not claim rank calibration. Rank-calibrated binary maxima are conservative and may suppress all alarms. The graph detector builds weighted kNN graphs over two consecutive windows and compares normalized heat traces, without assuming cross-window node identities. Its null calibration remains finite-horizon and synthetic. The update count cap is not a byte-accurate bound on upstream sketch allocation.

## Dirichlet-process mixture of factor analyzers

Added bounded offline partially collapsed Gibbs inference for a DP mixture of Gaussian factor analyzers. The emission uses a component-specific intercept/loading matrix and independent coordinate residual variances with conjugate regression NIG priors; per-observation factors have standard normal priors. Label moves integrate out regression parameters conditional on latent factors, followed by conditional parameter and factor draws. Fixed factor rank is not semantic K. The final draw is not a MAP or mixing certificate; latent factors are rotation-nonidentifiable. `offline --algorithm dp_factor_model` exposes the partition. This is distinct from fixed-K EM factor/PPCA controls and is not a causal streaming DP factor learner.

## Registry scope and live audit

`coverage` now includes the exact sorted planned identifiers, mode counts and known missing optional-module requirements. `list` rows expose callable presence, optional modules and a module-presence status. This does not certify ABI compatibility, pretrained weights, device availability, complete runner integration or scientific correctness. Reconciled exact offline aliases for HDBSCAN, fixed-index-window HDP Gibbs, anchored Bayesian split/merge and aligned-vector consensus. Broad planned methods are not cleared merely because a related approximation or vector-domain variant exists.

## Common-geometry distances and fixed-support measures

Added fixed-bin CSI (Jeffreys/PSI convention), common-cloud kNN geodesic and Markov diffusion point distances, ordered two-channel complex cross-spectrum distance, fixed-support W2 barycenter linear programming and finite static entropy-transport Hellinger–Kantorovich/WFR convention. Barycenters return a discrete measure, not a scalar distance; shared-cloud point distances require explicit indices and are not arbitrary independent-view distances. WFR uses numerical constrained dual optimization, unit KL penalties, scale-dependent angular cutoff, finite caps and a feasibility check; it is not a certified primal-dual solver. Cross-spectrum depends on declared channel order and sampling frequency.

## Local self-supervised learning controls

Added vector-domain SimCLR (symmetric NT-Xent), MoCo (EMA key encoder and FIFO negative queue), BYOL (EMA teacher and online predictor), VICReg (invariance/variance/covariance), Barlow Twins (cross-correlation redundancy objective), and feature-mask reconstruction (MAE-style, not a patch transformer). All use the existing explicit independent training-matrix checkpoint workflow and frozen central runner. Pointwise auxiliary probes use consistency or masked reconstruction, not a fabricated singleton contrastive/batch covariance loss. These small MLP controls do not reproduce published image-backbone pipelines. Corrected CSI normalization to follow the aligned probability contract.

## Additional multiview clustering controls

Integrated fixed-K product-of-experts (conditional independent Gaussian view emissions), a normalized mixture-of-experts with component-specific expert weights and fixed broad Gaussian backgrounds in inactive views, repeated base-partition evidence accumulation using average linkage on coassociation dissimilarity, aligned supra-graph multiplex spectral clustering, and a Pareto-shortlist multiobjective centroid heuristic. All use `multiview-offline`. The mixture density remains defined on the full joint observation; unlike averaging marginal log likelihoods, expert choices share a common observation space. None is causal online inference or a global Pareto optimum certificate.

## Fixed-landmark online spectral control and incremental projection

Added causal fixed-prefix normalized-kernel Nyström embedding with online K-means, checkpointable landmark/basis/prototype state and explicit warmup abstention. Landmark fit uses only previously consumed observations; historical predictions are not rewritten. This is a fixed-K comparator, not an evolving full-graph spectral algorithm. Added sklearn IncrementalPCA fitting over supplied ordered batches, connected-kNN geodesic quantile signatures and quantized two-part diagonal Gaussian codelength approximation. Independent local PCA coordinate systems are not implicitly aligned, and the codelength is not universal MDL.

## Blocked temporal mixture posterior inference

Added offline Gaussian HMM and finite weak-limit sticky/nonsticky HDP-HMM Gibbs controls. Historical state paths are resampled by forward filtering/backward sampling; NIG emission parameters, transition rows, auxiliary restaurant table counts and global Dirichlet weights are sampled conditionally. The initial state is drawn from the global weights in the hierarchy. Capacity is explicit and numerical underflow is rejected. These finite weak-limit samplers are distinct from truncation-free HDP-HMM and from the existing online single-path franchise approximation. The final posterior path draw is not a mixing or MAP certificate. `offline` exposes all three methods.

## Local structured neural models

Added reconstruction-trained LSTM (explicit hidden/gate trajectories), fixed-adjacency message-passing GNN, soft-gated mixture of experts, fixed-step RK4 neural ODE, surrogate-gradient leaky integrate-and-fire spiking model, and bootstrap-trained reconstruction ensemble. Ensemble disagreement uses variance in the common reconstruction coordinates, not arbitrary latent alignment. Model adapters use the existing independent training-matrix/checkpoint workflow and frozen central extraction; declared positions are within one input vector/image, not future or prior stream samples. GNN requires explicit nonnegative symmetric adjacency. The spiking surrogate changes backward gradients, not binary forward spike decisions. Neural ODE uses a fixed finite integrator; the architecture is not an adaptive continuous solver. These are bounded small reconstruction controls, not pretrained architecture reproductions.

## Neural distribution geometry and predictable betting evidence

Added fixed deep-feature plus raw-kernel MMD, held-out Lipschitz-projected bounded neural critic discrepancy, frozen flow density/score and noisy-input diffusion score evaluation, explicit virtual response, held-out orthogonal cross-model alignment and bounded higher-order hyperedge coactivation. The fitted critic is a finite estimator, not the exact IPM supremum; deep kernel weights must be fixed independently. Model density/score evaluation is standalone and may be expensive if repeatedly loading checkpoints. Integrated gradients is the scoped attribution implementation. Added a predictable adaptive two-sided betting e-process for an interior conditional bounded mean null; its wealth factors are nonnegative and bets are based only on prior observations. No automatic restart or general unrestricted null validity is claimed.

## Bayesian hierarchy and projected/distribution clustering

Added greedy Bayesian hierarchical clustering with conjugate diagonal NIG marginal likelihoods and the recursive DP-tree merge posterior; tree cuts use a declared posterior threshold, not a semantic class count. Added a separately named PROCLUS-style projected medoid variant with local dispersion-selected subspaces and mean Manhattan distance; the published PROCLUS sampling/refinement schedule is not reproduced. Added offline equal-length one-dimensional empirical W2 k-barycenter clustering using exact sorted quantile coordinates and Lloyd updates. The last method treats each supplied feature row as an unordered scalar sample, not a multidimensional point cloud, and is not a free-support multivariate barycenter solver. All three integrate via `offline`.

## Causal micro/macro and bounded hierarchy controls

Added periodic weighted K-means extraction from bounded CluStream-style CF summaries (`micro_macro`), Ward hierarchy extraction over CF centers (`online_hierarchy_cf`, unweighted center geometry), and a bounded rolling-buffer OPTICS control (`optics_buffer`). Frozen predictions use nearest retained representative and the last macro assignment; unassigned/noise representatives abstain. Macro IDs match previous groups by maximum retained-ID overlap, with fresh IDs for unmatched groups. No prior stream events are rewritten. These are explicit finite-memory variants, not the full original CluStream pyramidal history, ClusTree, or a native evolving OPTICS ordering.

## Simplified C-vine, finite-alphabet MDL and innovations

Added fixed-order simplified C-vine fitting with Gaussian/Clayton pair copulas, sequential Kendall-tau estimates and conditional CDF recursion; joint log copula density is evaluated on declared marginal CDFs. The descriptive mean fitted log density is not an unbiased information estimator. Added exact idealized enumerative multinomial code length for known finite alphabet and sequence length, not universal MDL. Added standardized one-step Kalman innovation rows on ordered input windows with fixed parameters and reset-at-window-start semantics; available as a typed representation as well as a standalone observable. No future smoothing or hidden model fitting.

## Native River streaming algorithms

Added optional upstream `river.cluster.DenStream`, `DBSTREAM` and `CluStream` (https://github.com/online-ml/river/tree/main/river/cluster), distinct from the earlier cold-start/CF/shared-density adaptations. Central runner modes use native learn/predict; prediction runs on a copy because upstream macro extraction can mutate caches. Warmup/no valid native centers abstain. Checkpoints retain a capped numeric input history and reconstruct via replay under the identical River version and seed; they never deserialize a pickle. State budget counts replay data and serialized model size, not actual RAM or temporary copy peak. These adapters have explicit finite replay horizons and snapshot-local native IDs, not persistent lineage, so they are not the large-scale bounded-state primary learner or an exact original-paper reproduction. The optional River CI exercises deterministic continuation.

## Dependent DP deletion-urn allocation

Added independent thinning of previous active CRP customers followed by conjugate CRP immigration. The CRP marginal partition prior is preserved under independent deletion and subsequent immigration, conditional on population size. Persistent identities retire when their final customer disappears. Online NIG predictive allocation follows one conditional sampled/MAP path and does not integrate over all past survival/assignment paths or infer arbitrary dependent random measures. Frozen probes use the current active population without simulating further deletion. Active observations are retained under explicit row and numeric-state caps; exceeding either raises without changing the learner. This is distinct from exponential fractional-count forgetting and the offline ddCRP link sampler.

## Projected and relative-connectivity clustering

Added bounded PROCLUS algorithmic control with farthest-first medoid candidate sampling, medoid-local dispersion z-scores, global dimension-budget allocation, iterative low-support/worst-medoid replacement, cluster-local refinement and optional separation-based outlier rejection. Search and outlier details are explicit heuristics, not an original-paper numerical replication. Added CHAMELEON two-phase relative-interconnectivity/relative-closeness merging on a weighted kNN graph; balanced spectral bisection substitutes for the original multilevel graph partitioner, and zero internal cuts use a declared numerical floor. The implementation refuses forced merges across disconnected groups. Both are offline controls with fixed declared K.

## Adaptive density, spread-factor growing SOM and finite manifold geometry

Added causal `adaptive_density`: fading weighted Welford scalar scatter, local regularized RMS bandwidth with configured floors and ceilings, mutual-radius connectivity among sufficiently supported CFs, bounded sparse candidates, pruning and overlap-based persistent macro IDs. Predictions use the old state; prediction abstains until supported macroclusters exist. The density criterion is local effective support rather than an estimate of a globally normalized density. This is a new scoped ENGRAM control, not exact DenStream or an assertion of statistical optimality.

Added `growing_som`: 2x2 causal initialization, Euclidean winner error, spread-factor threshold -d log(SF), four-neighbor growth with interpolation/extrapolation, interior error redistribution and explicit no-growth smoothing phase. Original published random initialization, epoch schedules and preprocessing are not claimed reproduced. The finite lattice and memory cap can block growth, which is recorded.

Added `repr.manifold` as an explicit finite sampled metric-space representation: deduplicated connected symmetric kNN graph and shortest-path distance matrix, with `dist.manifold_geodesic_profile` comparing pairwise geodesic distributions by W1. Compatible with typed window views and representative memory; disconnected graphs fail instead of fabricating distances. This is not a complete manifold invariant, a learned atlas or cross-time point alignment. Complexity is quadratic storage and capped shortest-path computation. Checkpointed retained view matrices are charged to learner memory.

Run the synthetic configs `adaptive_density.json`, `growing_som.json`, and window config `manifold_regime.json`. Numerical and dispatch tests are included; scientific validation remains separate.

## Finite-grid D-Stream, weighted coreset-tree StreamKM++ and persistent CF hierarchy

Added `d_stream` with independently declared finite grid bounds, geometric fading, dense and sparse thresholds normalized by grid count, derived maintenance gap, age-dependent sporadic pruning, dense face-connected components, and transitional neighbor attachment. The density-only macro extraction is recomputed rather than applying the original incremental cluster-adjustment pseudocode; this is not the later attraction model. Out-of-domain and capacity rejects are explicit. Formula reference: Tu & Chen, Stream Data Clustering Based on Grid Density and Attraction, https://www.cse.wustl.edu/~yixin.chen/public/cluster.pdf (threshold and sporadic rules, not attraction).

Added `streamkmpp` with weighted cost-proportional binary coreset-tree leaf splits, original observed representatives and conserved weights, binary merge/reduce buckets, periodic weighted k-means++ macro extraction and nearest-center matching of macro identities. Fixed K is a declared comparator setting. No epsilon-coreset guarantee, original-code numerical parity or claim that matched macro IDs are semantic identities. Reference: Ackermann et al., StreamKM++, https://doi.org/10.1145/2133803.2184450.

Added `online_hierarchy` with persistent binary CF tree, greedy nearest-child descent, novelty-driven branch insertion, exact weighted aggregate moments, optional sibling consolidation and arbitrary hierarchy cuts. It preserves old leaf IDs on branch insertion and records retired IDs on consolidation. It is a defined incremental hierarchy control, not the separate anytime-buffered ClusTree target. All three integrate with causal train, frozen evaluation and checkpoint restore.

## Image-domain deep clustering pipelines

Added the separate `deep-image` runner and convolutional image encoder controls for DeepCluster, SwAV, IIC, SCAN and VaDE. Unlike the prior frozen-vector variants, these optimize the encoder from spatially transformed images. DeepCluster alternates normalized feature k-means, reset classifier and balanced pseudo-label cross-entropy. SwAV uses two global and configurable local crop assignments, balanced Sinkhorn codes and swapped predictions. IIC maximizes paired assignment mutual information. SCAN performs contrastive image pretraining, unlabeled nearest-neighbor mining, neighbor agreement with marginal entropy and confidence-gated self-label refinement. VaDE pretrains an image autoencoder, initializes a diagonal GMM in latent space, then optimizes a Gaussian reconstruction ELBO with variational categorical allocation and trainable mixture prior.

These are small CNN image-domain implementations with explicit augmentation, optimizer and architecture choices, not original-paper pretrained backbone or benchmark-score reproductions. Local crops are resized to the declared input shape; no large-scale SwAV assignment queue, distributed synchronization, original DeepCluster PCA/whitening recipe or IIC auxiliary overclustering head is claimed. They are fixed-K offline transductive controls: selected training images only, labels accessed after assignments, no final test split. Runner saves configuration, input/split hashes, assignments, training losses, tensor checkpoint and metrics. Optional neural CI exercises all five on tiny images. Large CIFAR/GPU execution and scientific equivalence remain unverified.

## Coordinate-optimized streaming variational inference

Added `streaming_variational`: diagonal NIG emission factors and finite stick-breaking Beta factors. At each observation, the preceding variational posterior is the cavity prior. Local responsibilities and updated global factors are alternated to optimize the streaming ELBO E log p(x,z|theta) - E log q(z) - KL(q(theta)||q_old(theta)). The implementation computes exact Beta and NIG KLs, records per-observation objective traces and convergence flags, and conserves fractional observation mass. It does not reoptimize the historical batch ELBO.

Added adaptive-support `truncation_free_variational`: no preallocated fixed number of sticks, one explicit aggregate remainder factor, promotion of supported residual factors and allocation of a fresh remainder. Earlier mass is preserved rather than discarded. The promotion changes the variational family and is an approximation to the unrepresented infinite tail, not exact infinite-dimensional posterior optimization. Byte/component limits can block promotion and are reported. This method is distinct from the older one-pass truncated assumed-density control; neither claims exact posterior inference. Both support causal central-runner execution, frozen active-component predictions and checkpoint continuation.

## Retrospective HDP-HMM, sticky HDP-HMM and explicit-duration infinite HSMM

Added offline slice-augmented posterior path samplers, distinct from the existing finite weak-limit and online single-path controls. The hierarchical posterior uses CRF auxiliary table counts, residual global mass and conditional transition-row splitting. Slice variables restrict the feasible transitions; their uniform densities cancel transition probabilities in the conditional path sampler. New atoms are exposed retrospectively until all represented transition-row residual bounds and initial residual are below the minimum slice. The state/workspace limit raises rather than silently truncating a feasible tail. Sticky HMM uses base/sticky table attribution. Infinite HSMM uses a categorical duration distribution of explicitly declared finite support, deterministic countdown transitions, no self jumps, negative-binomial rejected self-transition augmentation and right-censored final duration. The number of states is not fixed by the duration support. All use diagonal NIG Gaussian emissions. These are offline posterior path samplers and do not establish mixing or causal continual learning. Numerical and auxiliary customer caps fail explicitly.

References: Van Gael et al., Beam Sampling for the Infinite Hidden Markov Model (2008), https://doi.org/10.1145/1390156.1390293; Johnson & Willsky, Bayesian Nonparametric Hidden Semi-Markov Models (2013), https://jmlr.org/papers/v14/johnson13a.html. The HSMM countdown implementation is a slice-augmented finite-duration formulation rather than a verbatim reproduction of the authors' samplers.

## Incremental graph communities, evolving spectral clustering and streaming OPTICS

Added a common bounded rolling-distance graph that computes only an incoming distance row/column, removes expired rows/columns, and charges retained observations and pair distances. `incremental_community` inserts/deletes weighted radius-graph vertices, updates affected local communities using weighted modularity gains, propagates moves through neighborhoods, and periodically runs a bounded global local-move sweep. It records modularity before/after moves and retains community identities, without claiming global modularity optimality or infinite-history retention.

`spectral_online` updates the evolving affinity graph, performs warm-start shifted normalized-affinity subspace iteration with Rayleigh-Ritz extraction and overlap Procrustes alignment, records the residual, and uses periodic fixed-K macro clustering with maximum-overlap identity matching. The finite iteration count is an approximation; fixed K is a comparator parameter rather than discovered semantic count. Neither graph control can preserve identities after all representatives expire.

`optics_stream` maintains exact core distances incrementally for neighborhoods affected by insertion/expiry, computes OPTICS reachability ordering with a priority queue, and extracts DBSCAN-style clusters at a configured epsilon on the maintenance schedule. This is not repeated offline sklearn OPTICS fitting; global ordering is recomputed on bounded retained data, rather than claiming a sublinear exact dynamic-order algorithm. Provisional assignments between maintenance steps are explicitly based on the last macro state. Tests exercise graph distance invariants, core-distance updates, modularity monotonicity, spectral orthogonality and checkpoint continuation.

## Buffered ClusTree and actual adaptive acquisition

ClusTree maintains a balanced fading clustering-feature tree with exact weighted moment aggregation, bounded node-visit insertion budgets, internal-entry buffers on interruption, conservative state-cap reservation, farthest-seed node splits, disjoint anytime cuts and optional idle refinement. This is a deterministic budgeted variant rather than original wall-clock scheduling or all original pruning and tree-maintenance rules. Buffer summaries are not raw samples; flushing them is a compressed update.

Adaptive view selection uses an always-acquired anchor plus optional views chosen causally by past anchor-agreement margins, declared costs and periodic exploration. The training runner evaluates only selected expression trees, retaining masked per-component bounded banks without filling missing views. Frozen evaluation does not update the policy. Relative costs are configuration values; real hardware savings are not established. The evaluator computes all configured views independently, outside the learner's stream-acquisition budget. This control implements acquisition rather than merely adaptive fusion weights.

The implementation register counts aliases and variants, and a closed planned backlog is not a publication-readiness criterion. Full optional-dependency CI complements minimal CPU CI; real pretrained-model weights, GPU runs and external datasets still require explicit experiment execution.

## Provenance and development reporting

Version-2 sample-stream manifests include content hashes for run.py and all src Python files, device and dependency identity. Resume and frozen reevaluation reject mismatched code or environment; older manifests without these fields require a new run rather than silently assuming compatibility. Checkpoints preserve global Python/NumPy and enabled Torch RNG state in JSON (learner-local state remains the learner's responsibility). CUDA RNG restoration requires identical visible device topology. The report --out option produces derived CSV traces, development confusion figures (when extended metrics recorded), retention, component growth, memory, latency and matched-provenance resource tradeoff figures. Raw runs are not modified; historical assignment counts are not final occupancy. Reporting does not read final test results.

## Additional nonstationary benchmark and synthetic shift protocols

CORe50 RGB local adapter follows the dataset's held-out sessions 3/7/10 (source: https://vlomonaco.github.io/core50/). The ENGRAM-specific session stream uses training sessions, with entire distinct training sessions reserved for development and calibration (defaults 9 and 11). No test files are opened before locked evaluation. Frame stride, object/category labels and fixed 32x32 RGB resize are explicit. This is not a reproduction of official NI/NC/NIC filelists. Users must provision the extracted dataset; fixture tests exercise data isolation, not real-model performance. Additional stream orderings implement changing prior preference and temporary class disappearance; mixed-vector and support-expansion corruptions affect stream samples only. The detector runner supports Rademacher parity changes with unchanged lower-order marginals and Gaussian-to-Student-t tail changes with matched variance.

## Persistent finite campaign accounting

The campaign planner expands explicitly declared finite stage axes across supported operational commands, validates sample-stream configurations, checks registered optional dependencies, hashes resolved jobs, and records rejects, duplicates and unscanned combinations. Its example campaign is bounded and includes paired seeds. Deduplication is syntactic (name/output excluded), not a general proof of mathematical equivalence. Execution is deliberately sequential and isolates attempts; it does not claim GPU resource packing or continuation across heterogeneous search algorithms.

## Stateful normalized predictive fusion

Bayesian multiview DP now optionally maintains a finite mixture of joint predictive models on identical observation coordinates. Component-specific log model weights are updated by the assigned observation's pre-update likelihood. Independent NIG alternatives share sufficient statistics and are exact conditional evidence updates for the fixed hard allocation history. Optional fixed positive-definite Gaussian copulas use Student predictive CDFs and log-domain tail transforms, with normalized joint density per step. Marginal NIG updates under copula dependence are a composite-likelihood approximation, not exact joint conjugate Bayes. Correlations and model-prior weights are declared in the config; they are not fitted from future samples. No raw distance is called a likelihood. The supplied config exercises independent, dependent and broader-prior alternatives.

## Retained-bank structural evidence and destructive pressure control

The optional heldout_vector structural policy adds fixed-bandwidth per-view biased MMD² on retained fitting banks and practical held-out representative-loss checks to merging. Splitting can require disjoint fitting/holdout gain on retained banks. If explicitly allowed, approximate splitting rebuilds children from the retained points only and records unrepresented parent support instead of inventing past assignments. Representative selection means these held-out bank points are not independent samples; the thresholds are heuristic practical effects, not calibrated equivalence tests. Optional dormant retirement under memory/component pressure selects least-support/oldest dormant components, records lost support and never recycles IDs. Default policies remain unchanged. This is a view-medoid extension, not a universal structural mechanism for all Bayesian learners.

## Typed observation provenance

The view extractor now exposes typed observations with actual rank/axis metadata, sample IDs and time range when supplied, model identity, fit scope, normalization where defined and expression provenance. Current uncached sample-stream and window paths supply their IDs; learners still receive numerical values only. Cross-observation pairing explicitly rejects mismatched row IDs, sample IDs or times. Cached legacy array paths remain numeric-only rather than inventing row alignment. Registry list exposes structured contract fields; core contracts are populated and unknown metadata is explicitly null. This is a contract foundation, not a claim every method has complete metadata.

## Evaluator-only semantic discovery proxies and lineage metrics

Opt-in stream_discovery evaluates recorded pre-update novelty against semantic first arrival (explicitly a proxy, not local-mode truth), birth-linked class discovery coverage/delay, recurrence-gap identity reuse, and survival of explicit merge/split/retire lineage. Extra births within a semantic class are not automatically errors. Labels are read only by the evaluator after streaming; the raw prequential trace remains unlabeled. Unsupported structural-event contracts are not claimed as full lineage coverage. Campaigns now freeze nested base configurations and reject changed code at execution. Environment manifests include optional statistical library versions.

## Causal adaptive PCA coordinates

The streaming_pca_engram branch maintains an incrementally updated mean and rank-truncated centered scatter SVD. Rank-one mean-corrected updates are exact when the rank covers the dimension; discarded scatter is recorded otherwise. Every stored raw exemplar is reprojected in the current basis before scoring, so historical latent coordinates cannot become stale. Optional residual-space weighting preserves a portion of unexplained direction evidence. Prediction precedes the basis update and checkpoints preserve the basis, singular values and raw banks. This is a bounded adaptive-coordinate control, not a global exact covariance estimator after truncation.

## Large selected-parameter Jacobian sketches

Added reverse-mode CountSketch of selected parameter gradients. The output-coordinate empirical NTK is approximated as JS(JS)^T without constructing a full Jacobian, and the squared-output-loss GGN trace, synthetic categorical feature Fisher trace and singular spectrum use the same sketch. One reverse pass per selected output coordinate retains the forward graph; scratch caps are conservative numeric estimates and do not cover all neural activations. These are parameter-subset approximations, not full-network exact matrices, trained-model NNGPs, or actual DINO/GPU validation. A dedicated CIFAR/DINO configuration is supplied; the model revision and downloads remain explicit. Tiny analytic tests compare the sketch to a manual projection and check frozen weights.
