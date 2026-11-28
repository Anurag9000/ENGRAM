# Implementation coverage (initial research implementation)

Status terms: implemented_unverified = source exists; tested requires executed numerical tests; validated requires independent experimental evidence. No method is publication-validated.

| Area | Current implementation | Remaining |
|---|---|---|
| Runner | list, validate, prepare, train, sweep, resume, report, test | extract/cache, standalone calibrate/evaluate, ablate, reproduce, full resource estimates |
| Data | synthetic and CIFAR loaders, disjoint splits, IID/blocks/emergence/recurrence | realistic drift benchmark, full shift taxonomy |
| Encoder | pinned-revision DINOv2 4608D pointwise extraction | independent GPU check, historical reproduction, cache |
| Neural observables | tensor forward/preactivation hooks, auxiliary losses, selected parameter/input gradients, JVP/HVP helpers | integrated gradient/activation views, attention/Fisher/spectra, additional models |
| Statistics | incremental mean/variance/merge, covariance, Gram, entropy, summaries, rank, cross-covariance, paired CKA | broad higher-order, conditional, graph, topology, temporal library |
| Distances | L1/L2/cosine/angular, KL/JS/Hellinger/TV, W1/KS/MMD/energy/sliced W, Bures/log-Euclidean/principal angles/DTW | further divergences and typed distribution pipelines |
| Clustering | online DP-means, hybrid, DP-GMM, DP-vMF; offline sklearn adapters | remaining online, hierarchical, graph, deep, multi-view and Bayesian inference methods |
| Memory | numeric-state estimate and component cap, central/diverse exemplars | exact heap/peak resource accounting, buffers, reservoirs, archives |
| Structure | immediate births, reinforcements, capacity rejection; merge/dormancy helpers only | confirmed birth, integrated merge/split/recurrence, adaptive radii |
| Temporal | CUSUM/EWMA/Page-Hinkley helpers | integration, null calibration and remaining detectors |
| Fusion | fixed standardized weighted helper | multi-view learner and adaptive reliability |
| Search | capped lazy grid, basic deduplication and vector validation | full typed AST, nested operators, costs, Pareto/halving |
| Evaluation | separate calibration and development ARI/NMI/AMI/purity/accuracy/F1/recall | retention curves, untouched final test protocol, paired statistical analysis |

Online DP-GMM: independent normal-inverse-gamma priors, collapsed Student-t predictive, CRP support/alpha weights, MAP assignment. Online DP-vMF: fixed concentration and uniform prior on unknown mean direction; predictive integrates direction through vMF normalizer ratios. Both are sequential greedy approximations, not exact posterior sampling. Hybrid geometry uses squared centroid and nearest exemplar distances, threshold birth and exact mean accumulation. This is not the historical fixed-K experiment. Numeric memory estimate excludes Python heap overhead and immutable encoder. Checkpoints store accumulated events outside learner state; these are experiment logs and not used by the learner. Some helper operators and offline adapters are not yet exposed as end-to-end runner pipelines. No recovered expanded-mixture result or CIFAR accuracy is claimed.

See RESEARCH_PLAN.md for intended full scope when available. Every remaining family is a research implementation target, not silently approximated by a different algorithm.


## Subsequent implementation additions

The initial coverage table above describes the first implementation. Subsequent commits added:

- Expanded descriptive, robust, discrete information, spectral, gradient, dependence and temporal statistics; probability, geometric, matrix, distribution and optional graph/topology discrepancies; statistical testing and p-value adjustment helpers.
- Typed recursive per-sample view expressions, explicit cross-token alignment, multiple weighted view distances, representative-based medoid learner with delayed birth, candidate expiry, conservative representative merge and dormancy/reactivation events.
- DINOv2 probes for patch/CLS/register tokens, selected module pre/post responses, QKV, reconstructed standard attention probabilities, deterministic flip-consistency loss and selected parameter/input gradients. Only synthetic pipelines have CPU CI coverage; DINO probes require actual model/GPU verification.
- Separate extract/cache, calibrate, evaluate, lock and ablate commands. The official CIFAR test is opened only by an explicitly locked final evaluation. The lock is a run-level safeguard, not proof that no one inspected the dataset elsewhere.
- Cache keys include model weights, pointwise extraction configuration, code hash and input content; cached results are not used to fit future-dependent transformations.
- The multiview model's medoid/representatives are bounded; merge is a heuristic on retained representatives, not a statistical equivalence proof. Candidate buffers count toward the numeric estimate. No exact split or posterior multi-view inference yet.

Remaining tasks include additional clustering and representation families, genuine window-level regime learner, full statistical test calibration, adaptive weights, exact memory instrumentation, historical fixed-K reproduction, comprehensive ablations and real-data validation. The registry and source should be consulted together; a listed standalone helper is not necessarily a runner-compatible configuration.


Additional structural experiments now support fixed or accepted-residual quantile radii, deterministic reservoir retention, recurrence, and conservative medoid split proposals only when the full assigned history is still in the exemplar bank. This avoids inventing historical support when compressed components cannot be exactly partitioned. Radius and merge/split tests are heuristic, not calibrated equivalence or posterior evidence. Pure Bayesian baselines retain immediate posterior allocations; the representative-based structural branch is separate.


Additional native online controls: fixed-K first-K-seeded online K-means and soft diagonal online GMM (regularized weighted moments), complement-coded fuzzy ART, and a decayed-radius microcluster control with optional low-support pruning. The microcluster implementation is not exact DenStream and is registered under its own name. Fixed-K controls are not the unknown-K primary method. 
