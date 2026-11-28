# EngramStream — Master research repository implementation plan

**Status:** Proposed specification, not an implemented or validated system.  
**Scope:** A Python-first, task-free, label-blind research framework for combinatorial statistical clustering, structural discovery and continual memory.  
**Design principle:** One central runner; simple modules, explicit numerical contracts, reproducible experiments, and a broad extensible method registry. Avoid unnecessary software infrastructure.

## 1. Research objective and non-negotiable boundaries

The primary objective is to learn a growing and evolving collection of statistical Engrams from incoming unlabeled observations, using different neural observables, statistical representations, interactions, divergences, and clustering algorithms. Engrams may represent local visual modes rather than semantic classes. Multiple Engrams may belong to one semantic class; neither the semantic count nor final component count is available to the learner. A resource cap is permitted if disclosed and tested; it must not encode the ground-truth class count.

Maintain three distinct scientific tasks: (A) sample-level clustering and novelty; (B) distribution/window-level regime discovery; (C) component-to-component structural decisions. A successful regime detector is not automatically a successful semantic clusterer. Evaluate all three separately. Cold start begins with zero components. The first observation can create a provisional component, and subsequent evidence may confirm it. No mandatory K-means warm start or oracle class count in primary experiments. Include fixed-K algorithms only as explicit controls, or local subroutines such as two-way split proposals. A frozen feature encoder is allowed; what must learn continually is the component state. An adaptive encoder is an independent optional branch, not a hidden change in the primary experiments.

**Strict causal contract.** At time t, predictions and decisions use current observation x_t and previously observed data/state only. A batch or trailing window is a separate, explicitly defined observation unit; delayed confirmation may update stored assignments but must not rewrite already logged prequential predictions. Dataset ordering is created by an independent evaluator. No training class labels, class counts, domain IDs, boundaries, recurrence IDs, future observations, or label-derived thresholds reach the learner. True labels may be used by a separate stream generator to construct controlled benchmarks and by a separate evaluator or semantic calibration. Distinguish label-free learning from supervised hyperparameter selection and from supervised post-hoc semantic naming. A fixed externally pretrained model, its data provenance and any known overlap risks are disclosed. The default branch uses self-supervised encoders without a supervised downstream classifier. True supervised loss gradients are excluded from primary discovery; optionally measure them as a clearly privileged diagnostic in a separate experiment namespace.

**Historical baseline.** Reproduce the recorded 4,608D frozen DINOv2 feature fusion, K-means on the first 5,000 of 45,000 stream images, K=10, n_init=20, Lloyd, max_iter=300, seed 42, 5 exemplars, radius 0.80, boundary tolerance 20%, w=0.15, EMA 1e-6, no temporal gate or extra boundary reinforcement. Historical result 95.87% mean *calibration* accuracy, no official test for that candidate, zero post-initialization structural events; 95.53% historical test result belongs to a different w=0.10 pseudo-phase configuration and is not a clean final test. Reproduction must mark unrecoverable implementation details and must not claim exact replication absent the original checkout. The expanded Bayesian mixture and recalled 300–400 clusters/class are hypotheses to recover/verify, not established results or desired quotas.

## 2. Repository layout

```text
EngramStream/
  run.py                      # sole operational entry point
  README.md                   # setup, quickstart, commands, protocols
  RESEARCH_PLAN.md            # this specification
  METHODS.md                  # formulas, sources, assumptions, implementation status
  requirements.txt            # minimal runtime
  requirements-extra.txt      # explicitly optional packages
  .gitignore
  configs/
    smoke.json                # synthetic, CPU, tiny
    reproduction.json         # historical comparison only
    baseline.json
    nonparametric.json
    statistics.json
    combinatorial.json
    continual.json
  src/
    __init__.py
    data.py                   # dataset access, partitioning, fingerprints
    streams.py                # evaluator-side stream construction, unlabeled reader
    models.py                 # encoder adapters, fixed/controlled model state
    objectives.py             # label-free loss definitions
    observables.py            # forward hooks, derivative probes, per-sample extraction
    interactions.py           # aligned pairwise, conditional, higher-order and lagged operations
    statistics.py             # descriptive, robust, information, spectral, temporal summaries
    representations.py        # vector, density, matrix, kernel, graph, topology, etc.
    divergences.py            # point, probability, OT, matrix, graph, sequence comparisons
    clustering.py             # distance/density/hierarchical/graph/deep baseline adapters
    mixtures.py               # online Bayesian/directional/Gaussian inference
    engrams.py                # Engram state and primary streaming loop
    memory.py                 # exemplars, buffers, byte budgets, indexes
    structure.py              # birth, merge, split, dormancy, retirement, recurrence
    temporal.py               # windows, drift monitors, sequential evidence
    fusion.py                 # standardized multi-view combination
    registry.py               # method IDs, types, compatibility, status, discovery
    search.py                 # valid configuration generation, staged sweep
    experiments.py            # experiment lifecycle, resume, checkpoint, run isolation
    calibration.py            # separate labeled mapping; never imported by learner
    evaluation.py             # intrinsic and external metrics, independent evaluation
    results.py                # CSV/JSONL summaries, plotting, aggregation
    utils.py                  # RNG, timing, hashing, basic I/O and safe numerics
  tests/
    test_observables.py
    test_statistics.py
    test_divergences.py
    test_clustering.py
    test_mixtures.py
    test_engrams.py
    test_protocol.py
    test_runner.py
  docs/references/            # supplied report/record or their provenance links
  data/                       # ignored
  cache/                      # ignored
  runs/                       # ignored (publish selected manifests/results separately)
```

Start flat. Split statistics.py, divergences.py or clustering.py into a small package only when size or independent dependencies warrant it; keep public method IDs unchanged. Use plain functions for stateless operations, dataclasses for state, small classes only for algorithms with streaming state. No mandatory notebook, service, database, job queue, framework for dependency injection, config DSL, or giant inheritance tree. Python modules use a consistent lowercase naming scheme. Use NumPy for statistical operations, PyTorch for neural work, SciPy for numerical distributions/tests and scikit-learn for established baselines. Matplotlib for reports, torchvision for data/transforms. Use Python standard library argparse, json, pathlib, dataclasses, hashlib, logging, csv, time, itertools, unittest, concurrent.futures where needed. Pin tested dependency versions in a reproducibility manifest; do not invent version numbers in this plan. Optional extras loaded only when an operator needs them: POT for transport, hdbscan where needed, networkx for graph methods, ripser/persim for topology, optional FAISS for approximate indexing, optional PyWavelets for wavelets; add other packages only after a real need. Do not require every extra to run the main system. A missing extra is a reported unavailable method, not silently replaced with a different algorithm. Record model license and weight revision. Use one environment and separate per-run output paths; Python 3.11 is a proposed starting point subject to dependency/accelerator verification.

## 3. Central runner and configuration

All commands go through `python run.py`. Use argparse subcommands and plain JSON. One resolved configuration is the source of truth. Defaults are explicit in one place, and overrides are recorded. No hidden benchmark-dependent defaults. `--dry-run` validates and prints estimated resource demand; `--seed`, `--device`, `--out`, `--limit` override named fields. Do not silently ignore unknown keys. A config may specify a single run, a list of seeds or a finite search grid. All runtime outputs are generated under `runs/`, never mixed with tracked source.

| Command | Contract |
|---|---|
| list | list methods by family/type/status and availability; optional JSON output |
| validate | parse config; type-check operation chain, scope, labels, stream rules, resource bounds |
| prepare | download dataset with consent/config; create split/order manifests and hashes; no global feature fit |
| extract | materialize allowed fixed-observable cache, keyed by sample ID and extractor identity |
| train | run one causal experiment (optionally named seeds) and checkpoint |
| calibrate | load frozen checkpoint; fit mapping on calibration split only |
| evaluate | evaluate frozen snapshot/readout; restrict to configured split; final test requires locked manifest |
| sweep | expand typed finite grid; deduplicate; screen/promote candidates; resume completed work |
| ablate | generate matched variants differing in one explicit mechanism |
| resume | verify original configuration and hashes; restore state and stream cursor |
| report | aggregate runs, paired comparisons, Pareto plots, event curves, diagnostics |
| reproduce | execute historical recoverable baseline with explicit deviations recorded |
| test | run unit/integration/causal tests using unittest discovery |

Illustrative CLI (not working commands until implemented):

```bash
python run.py list --family divergence
python run.py validate --config configs/nonparametric.json
python run.py prepare --config configs/nonparametric.json
python run.py extract --config configs/nonparametric.json
python run.py train --config configs/nonparametric.json --seed 42 --device cuda
python run.py calibrate --run runs/<run_id> --split calibration
python run.py evaluate --run runs/<run_id> --split development
python run.py sweep --config configs/combinatorial.json --dry-run
python run.py sweep --config configs/combinatorial.json
python run.py ablate --config configs/continual.json
python run.py resume --run runs/<run_id>
python run.py report --group runs/<study_id>
python run.py test
```

Example single-run JSON (illustrative proposed values, not optimized):

```json
{
  "name": "cold_start_directional",
  "seed": 42,
  "device": "cuda",
  "data": {"dataset": "cifar10", "partition_seed": 42, "stream_n": 40000,
           "development_n": 5000, "calibration_n": 5000, "test": "official"},
  "stream": {"kind": "class_emergence_overlap", "seed": 42, "unit": "sample",
             "batch_extract": 32, "checkpoint_every": 1000},
  "model": {"id": "dinov2_vitb14_reg", "frozen": true, "revision": "resolve_and_record"},
  "views": [{"id": "semantic", "observable": "dinov2_fused_4608",
             "transforms": [{"id": "l2_normalize"}], "representation": "unit_vector",
             "distance": "cosine", "weight": 1.0}],
  "cluster": {"id": "online_dp_vmf", "inference": "sugs", "alpha": 1.0,
              "prior": "uniform_direction_regularized_concentration", "initial_components": 0},
  "structure": {"birth": "posterior_immediate", "merge": "off", "split": "off",
                "recurrence": "include_dormant"},
  "memory": {"max_state_bytes": 268435456, "max_components": null,
             "exemplars_per_component": 0, "candidate_max_bytes": 16777216},
  "selection": {"labels": false, "metric": "prequential_log_loss_with_complexity"},
  "eval": {"calibration": "soft_many_to_one", "test_locked": true},
  "cache": {"enabled": true, "dtype": "float32"}
}
```

This partition is a proposed stricter new protocol (40k stream, 5k development, 5k calibration); the historical reproduction keeps 45k/5k separate as recorded. Use development streams or synthetic shifts for selecting hyperparameters, calibration only for final semantic mapping, and untouched official test for locked final runs. If development labels are used, label the experiment as label-informed model selection; do not allow semantic feedback to influence the strict learner. Configure the DP-vMF prior and likelihood precisely before enabling the run; the example prior ID is a specification target, not an implementation. A different config selects `hybrid_distance` and central-plus-diverse exemplar memory; do not double-count cosine and squared Euclidean on unit vectors. A byte cap includes pending buffers and indices; no component cap means a budget policy still needs to handle exhaustion.

## 4. Common data and method contracts

A lightweight registry is critical because a raw Cartesian product is both mathematically invalid and computationally wasteful. Every registered method has a stable ID and a plain descriptor: family, callable/factory, accepted input kinds, output kind, unit (sample/token/window/component), required axes, minimum observations, label requirement, fit policy (stateless, past-only, frozen independent pretrain, offline), nonnegativity/PSD/paired requirements, metric/symmetry/kernel properties, streaming support, optional dependency, approximate/exact estimator, default parameters, cost tier, provenance, and implementation status (`planned`, `implemented`, `tested`, `validated`, `unavailable`). `list` should expose these distinctions. An entry in the catalog is not proof that it is implemented.

Use a small typed container (dataclass or equivalent) for extracted values: `value`, `kind`, `axes`, `sample_ids`, `time_range`, `model_id`, `fit_scope`, `normalization`, `metadata`. Types: real vector, unit vector, positive vector, probability vector, binary mask, categorical sequence, scalar sample, paired sample matrix, unpaired empirical set, PSD matrix, SPD matrix, symmetric indefinite matrix, general matrix, subspace, kernel/Gram, graph, hypergraph, tensor, time series, persistence diagram, density/score model, quantile function. Distinguish feature Gram from sample Gram, and covariance from uncentered second moments. Input kinds carry axes and sample alignment: a per-token probability distribution is not the distribution of samples through time. Never flatten all axes without an explicit operator.

Minimal interfaces (pseudocode contracts only):

```python
encoder.extract(x, requested_observables, objective=None) -> dict[str, Observation]
transform(obs, reference_state, params) -> Observation
interaction(left, right, pairing, params) -> Observation
compare(left, right, params) -> Score
cluster.predict(obs, state) -> Assignment
cluster.observe(obs, assignment, state) -> Events
cluster.snapshot() -> SerializableState
cluster.restore(state)
cluster.nbytes() -> int
```

`Score` records raw value, direction (smaller/bigger = more compatible), estimator/support status, cost and invalid reason. `Assignment` has component IDs, scores, probabilities only if probabilistically justified, novelty evidence, ambiguity and prediction status. `Event` has time, kind, component IDs, evidence, counts, before/after state and reasons. Store `None`/NA with reason for inapplicable statistics; never replace missing estimates with zero or pretend a heuristic score is a calibrated probability. Separate operators that fit a reference (PCA, KDE, standardizer) from those that merely transform; fit using allowed past/independent data and version the reference. If adaptive coordinates change, transform historical state exactly where possible or rebuild from budgeted exemplars, otherwise freeze the basis. No future-dependent global cache normalizer.

## 5. Module implementation order and responsibilities

| Module | Implement first | Extend later | Invariant |
|---|---|---|---|
| data.py | CIFAR-10/100, stable IDs and disjoint split hashes | additional vision and synthetic data | labels exposed only to evaluator |
| streams.py | IID, emergent, recurrent, gradual/overlap | corruption, temporal and dependency shifts | all stream manifests independent of learner |
| models.py | frozen DINOv2 adapter, fixed transforms | ViT/ResNet, SSL encoders, generative and adaptive branches | weight hash and inference mode recorded |
| objectives.py | augmentation consistency and defined embedding objective | masking, reconstruction, contrastive, teacher, density/score | objective definition and pairing fixed |
| observables.py | CLS/patch/intermediate features, pre/post activations | per-example gradients, attention, JVP/VJP, HVP, Fisher, virtual update | correct axes and no accidental optimizer steps |
| interactions.py | concatenation, products, correlation/cross-covariance | conditional laws, MI, copulas, higher order, lagged | matched pairing or explicitly unpaired estimator |
| statistics.py | Welford, norms, quantiles, robust moments | spectra, information, topology, extreme values, recursive | reference-only fits and minimum support |
| representations.py | vector, sample reservoir, diagonal/low-rank covariance | density, kernel, graph, subspace, topology | object types preserved |
| divergences.py | Lp, cosine, regularized Mahalanobis, JS, W1, MMD, energy | broad transport, matrix, graph, sequence and information | validate domains and estimator assumptions |
| clustering.py | online K-means, DP-means, frozen baseline | density, hierarchy, spectral, graph, deep adapters | offline algorithms never mislabelled online |
| mixtures.py | SUGS Gaussian/Student predictive, directional | soft variational, PYP, HDP, temporal and factor models | normalized posterior scores and valid new-component prior |
| engrams.py | cold start, predict-before-update, deterministic IDs | multi-view state, adaptive policies | state never sees semantic labels |
| memory.py | byte tracking, reservoirs, central+diverse exemplars | ANN, coreset, archive policy | total byte cap includes candidates |
| structure.py | immediate vs confirmed births | merge/split/recurrence, adaptive radii | auditable event lineage and conservation |
| temporal.py | windows, EMA, CUSUM, Page-Hinkley | BOCPD, tests, e-processes, multiscale | no lookahead, null calibration on full alarm logic |
| fusion.py | standardized sum, rank, voting | multiple kernels, posterior/consensus, adaptive view reliability | no uncalibrated mixing of incomparable scores |
| registry.py | type checking, dispatch, statuses | compatibility equivalences, lazy optional dependencies | reject invalid compositions before execution |
| search.py | finite grid, hashes, resume, budgets | factorial, Sobol, halving, multiobjective | no test-driven promotion |
| experiments.py | lifecycle, RNG, checkpoint | isolated workers, resource scheduling | deterministic next observation on resume |
| calibration.py | hard/soft many-to-one mapping | smoothing, abstention, mapping diagnostic | frozen learner and held-out labels only |
| evaluation.py | clustering/accuracy, memory, event metrics | time-resolved retention and stress tests | independent evaluator, no feedback |
| results.py | JSONL events, CSV summary | paired tests, Pareto, trace plots | immutable raw results, documented aggregation |

## 6. Dataset, stream and extraction protocol

Use synthetic Gaussian/directional clouds, covariance rotations, XOR/parity dependence and recurrence first; known generating components are hidden from the learner and available for exact testing. CIFAR-10 then CIFAR-100. Add at least one independently chosen realistic nonstationary visual benchmark; do not claim results for an unspecified dataset. For all data, maintain independent IDs, content/split hashes, preprocessing, and an evaluator-side manifest of true metadata. Each stream run has a public unlabeled sequence and a private truth sidecar. The learner receives `(sample_id, x, timestamp)`; sample ID must not encode class or task, and cannot become a learned feature.

Implement IID mixed, abrupt class emergence, single-class blocks (stress test, not only setting), gradual mixture shift, overlapping old/new classes, recurrence, rare classes, changing priors, covariate corruption (noise/color/blur/rotation/resolution), transient outliers, support expansion/disappearance, multimodal drift, mean/variance/tail/covariance shifts, higher-order dependence, temporal correlation, acquisition/missingness and mixed shifts. Stable but autocorrelated/heavy-tailed null streams are necessary for false-alarm calibration. For artificial phase construction, true metadata never passed to model. Unknown class count is a primary constraint; class-aware K is an oracle baseline. Evaluate pure conditional/concept shifts only in supervised diagnostic track if marginal input law stays unchanged: label-free observations cannot identify it in general.

For frozen DINOv2, exact historical feature recipe: resize 32x32 RGB to 224x224 antialiased bilinear; ImageNet normalization; final CLS normalized 768D, final patch mean normalized 768D, 2x2 spatial means normalized and flattened then normalized 3072D. Base `normalize(concat(sqrt(.55)*CLS, sqrt(.45)*patchmean))`; final `normalize(concat(sqrt(.80)*base,sqrt(.20)*grid))`. Effective squared-distance weights 44%, 36%, 20%. Record exact extraction version, dtype, device, preprocessing and pooling. Hooks requested explicitly by layer/block/head, remove after use. Use inference_mode for forward-only extraction, autograd enabled for derivative probes without optimizer step. Per-example gradients, not averaged minibatch gradients, when the clustering unit is an image. Batch extraction is allowed for fixed deterministic independent samples, but the sequential engine consumes them one at a time. If batch-dependent operations are used, declare the batch unit or avoid lookahead via independent evaluation-mode processing. Cache only deterministic pointwise or declared causal outputs; lookup must expose current sample or allowed past samples, never future fitting or global inspection. Cache key includes sample hash, model hash, objective/pairing/RNG, layer, dtype, transforms and extractor version. Store simple .npy shards with manifest and mmap; keep label metadata in evaluator files. Expensive raw activation/gradient caches may be prohibitively large; sketch/aggregate during extraction and retain only requested features. Account for cached features used by the learner as memory if they are accessible; external experiment replay cache is not learner memory but report disk size separately.

## 7. Observable and auxiliary objective registry (complete planned families)

Use prefixes such as `obs.activation`, `obs.preactivation`, `obs.grad.parameter`, `stat.mean`, `dist.js`, `cluster.dp_means`. Stable names and aliases in METHODS.md; implementation status per ID. Initial support prioritizes DINOv2/ViT; other architecture-specific probes only enabled if model exposes them.

**Forward/raw:** pixel/channel distributions, edges, texture LBP/cooccurrence, Fourier/wavelet bands, patch occupancy, preprocessing residuals; neuron/synapse weighted inputs, bias contributions, preactivation, activation, derivative/saturation, firing masks, top-k activity, sign patterns, coactivation, layer norms, feature maps, pooling locations, residual branches before/after sum, normalization pre/post, mean/variance/gain, gating/routing, CLS/register/patch token streams, multi-layer embeddings, Q/K/V, attention logits/probabilities/head outputs, attention entropy/mass/distance, positional behavior, MLP intermediates, output logits/probabilities/margins/energy where defined, feature and model disagreement.

**Backward:** per-sample parameter/weight/bias gradients; input, activation, preactivation, attention/QKV/head/gate derivatives; gradient-times-activation/weight, sign, direction, norm, layer share, projection residual, gradient cancellation/conflict, gradient covariance/second moment/Gram, error-flow ratios, optimizer preconditioned virtual steps. Use fixed layer subset or random sketch (record seed) when full vectors unaffordable. Zero gradients: return zero magnitude plus direction unavailable, not arbitrary cosine.

**Loss/uncertainty:** self-supervised consistency, contrastive, masking, reconstruction, denoising, forecasting (target must have arrived), teacher–student, pseudo-label/prototype, density NLL, VAE ELBO/KL, score matching, redundancy reduction, auxiliary output entropy/uniform KL where head exists, margins, rank, confidence, perturbation response, ensemble/MC variance with documented sampling, vote entropy and predictive entropy. No true semantic cross-entropy/error in primary learner. DINOv2 backbone does not inherently provide classification logits or reconstruction; require explicit head/objective. Pseudo-label objectives are label-free but state-dependent: freeze teacher/snapshot or record version. Contrastive positives are transformations of same sample; negatives from causally observed reservoir, or explicitly current minibatch. Do not use future negatives. Maintain consistent augmentation distribution; use separate RNG streams. A frozen model can be differentiated without training.

**Differential geometry:** J_x, J_theta, layer Jacobian, JVP/VJP, sensitivity norms and spectra, local amplification, finite perturbations, Hessian/HVP, Hutchinson trace, Lanczos signed spectra, curvature along g, mixed/higher derivatives where well-defined, empirical gradient second moment vs true model Fisher, GGN, NTK/NNGP kernel evaluations, natural-gradient norm with damping, Fisher–Rao local geometry. Exact full Hessians/Jacobians only tiny tests; never construct dense parameter-size arrays in normal runs. Model Fisher needs specified output probability distribution; arbitrary loss gradient outer product is not automatically Fisher. Fixed parameters/optimizer moments do not vary with x; use virtual copy updates or separately controlled adaptive branch for update trajectories. Evaluate same-sample adaptation separately from held-out transfer.

**Architecture-specific additions:** CNN spatial/channel Gram, filter/receptive-field response; ResNet skip dominance/cancellation; transformer attention and token probes; RNN/LSTM/GRU hidden/cell/gate dynamics; GNN message/graph aggregation and motifs; autoencoder/VAE bottleneck/posterior and residual spectra; GAN discriminator/generator signals; diffusion timestep-conditioned residual/score; flows latent density/Jacobian log-det; MoE routing and expert usage; state-space/neural ODE innovations, trajectories; spiking firing/synchrony; ensembles/Bayesian posterior predictive. RNN/GNN/etc are optional extensions beyond image backbone study and require suitable data/model; do not implement meaningless probes for unavailable architectures. Record costs and exact preprocessing. Support DINOv2, self-supervised ViT/ResNet, MAE, SimCLR/MoCo, BYOL/VICReg/Barlow Twins, autoencoder/VAE first as independently sourced or causally trained adapters; diffusion/flow/ensemble extensions when justified. Pretraining source, model weights and licensing are explicit.

## 8. Interaction and transformation registry

Implement operators by input/output type with axes explicitly passed. Same-sample, same-augmentation, temporal lag, anchor-paired and unpaired modes are distinct. Cross-model gradients require aligned parameter coordinates or invariant features; CKA/CCA require paired samples. Per-neuron vs per-sample statistics are not interchangeable. Support all single observable groups, compatible unordered pairs and ordered directional pairs, triples and quadruples, then bounded higher-order subsets. Limit recursive depth in config; allow expressions as JSON trees, canonicalize commutative operations, reject invalid cycles. Do not implement a generic arbitrary-code eval.

| Family | Planned methods |
|---|---|
| Algebraic | identity, concatenate, difference, sum, product, safe ratio, absolute difference, elementwise, inner product, outer product, angle, norm ratio, Kronecker/tensor product, gradient-times-activation/weight |
| Pair dependence | Pearson/Spearman/Kendall, covariance/cross-covariance, partial correlation, CCA, distance correlation, HSIC, MI, copulas, rank dependence, cross-moments/cumulants, co-firing, odds ratio, Jaccard, tail dependence |
| Conditional | conditional mean/variance/quantile/entropy/MI/covariance, conditional density, copula, residualization, conditional MMD, conditional independence, conditioning by inferred component/time/confidence/density/auxiliary loss (true class only evaluator) |
| Higher-order | joint law, mixed moments, cumulant tensors, co-skewness/co-kurtosis, total/dual total correlation, co-information, O/S-information, partial information decomposition (choose exact estimator), dHSIC/Lancaster (different nulls), vine copulas, hypergraphs, tensor factorization |
| Cross-layer/model | gain, residual cancellation, covariance, CKA/CCA/SVCCA/PWCCA, paired outputs, representation trajectory, cross-model disagreement, cross-objective gradient alignment |
| Temporal | lagged products, cross-correlation, lag MI, transfer entropy, transitions, temporal derivative and recursion |
| Interventional | masking/ablation, perturbation responses, fixed-anchor replacement, virtual step loss/feature response, cross-window transfer |

Examples: activation×preactivation, activation×gradient, activation×loss, gradient×loss×Hessian, attention×gradient, embedding×attention, loss×density, residual×residual, Jacobian×Fisher, gradients across layers, coactivation over tokens, and time×each compatible feature. Create a registry of interaction pairings and statistical transformations independent of the encoder. For higher-order tensor products use projected vectors or tensor sketches, estimate stability on independent/null samples. Do not equate arbitrary correlations with causal effects.

## 9. Statistical operator registry

Implement cheap exact statistics in NumPy/SciPy and streaming equivalents where possible. For each operator document formula, axes, ddof, log base, tolerances, sample requirement, estimator bias, invalid-value handling, incremental state size and reference fitting.

| Family | Planned catalog |
|---|---|
| Location | mean, weighted mean, median, mode, trimmed/Winsorized, geometric/harmonic (valid positive domain), Huber, Hodges–Lehmann |
| Scale | variance/std, RMS, range, IQR, MAD, mean abs deviation, Qn/Sn, biweight, relative dispersion, coefficient of variation (meaningful denominator), SNR |
| Shape | raw/central/absolute/standardized/factorial moments, skewness, excess kurtosis, cumulants, L-moments, robust quantile skew/kurtosis, modality (KDE/dip/Silverman) |
| Quantiles/tails | order statistics, quantiles, interquantile intervals, asymmetry, survival/exceedance, CVaR, VaR, GEV/GPD, Hill/Pickands, extremal index, bursts, tail dependence |
| Energy/sparsity | Lp norms, layer energy share, Gini/Theil/Atkinson/HHI, Hoyer, sign entropy, near-zero, top-k mass, firing/saturation, run lengths |
| Information | Shannon/differential/Rényi/Tsallis entropy, joint/conditional entropy, MI/CMI, total/dual total correlation, O/S-information, PID, transfer entropy, permutation/sample/approximate/fuzzy/multiscale entropy, Lempel–Ziv, MDL |
| Matrices | centered covariance, uncentered moments, sample/feature Gram, correlation, precision, cross-covariance, Frobenius/spectral/nuclear/Schatten, trace/det/logdet, numerical/stable/effective rank, participation ratio, eigen/singular spectra, signed curvature, gap, entropy, condition, offdiag energy, symmetry, coherence, commutator, eigenvector IPR, spectral moments/resolvent |
| Estimators | Welford (hard/weighted), online sufficient stats, EMA/decay, shrinkage/Ledoit–Wolf, robust covariance, diagonal/block/shared/low-rank, sparse precision, quantile KLL/t-digest, reservoir, Count-Min, random-feature means |
| Geometry | centroid, radius, diameter, within/between scatter, compactness, directional resultant/concentration, anisotropy, hull, kNN/LOF/local density, hubness, neighbor overlap, intrinsic dimension, tangent space, geodesic |
| Graph/topology | degree, connectivity, motifs, communities, modularity, graph Laplacian, heat diffusion, Betti/Euler, persistence diagrams/landscapes/images, persistence entropy |
| Temporal | sliding/expanding/EMA, first/second difference, ACF/PACF, covariance, FFT/PSD/bands, bispectrum/trispectrum, wavelet/coherence, phase, ADF/KPSS/PP, Hurst/DFA, volatility, Markov transitions, recurrence, local dynamics, Allan/multiscale, Granger predictability, innovations, event timing |
| Recursion | statistic-of-statistic, cross-layer profiles, divergence-of-divergences, spectral entropy of covariance, temporal variance of layer means, joint gradient/loss distribution, profile comparison and conditional recursion |

Validate high-order moments and mutual-information estimates on known synthetic laws (including parity with unchanged marginals/pairs). Select estimators and finite sample rules explicitly; e.g. use histogram MI for discrete states, appropriate kNN/kernel estimators for projected continuous values, not arbitrary dense KDE on 4,608D. Small components use pooled/prior regularization or unavailable status. Frozen-bin histograms and projected dimensions must be fit from permissible data, not future stream samples. Use absolute/signed spectra for indefinite matrices rather than normalizing negative eigenvalues as probabilities. Matrix-rank comparisons must state tolerance and normalization.

## 10. Mathematical representations and dimensionality reduction

| Type | Implementation candidates |
|---|---|
| Vector/feature | flatten/pool on explicit axes, weighted fusion, L2, robust reference standardization, signed/positive transforms where justified |
| Empirical measure | bounded sample reservoir, weighted support, histogram/PMF, ECDF, quantile/survival |
| Density | Gaussian/Student/vMF, KDE, mixture, flow, density ratio, posterior predictive, score function |
| Transform | characteristic function, Laplace/MGF where finite, moment/cumulant profile, Fourier/wavelet, kernel mean embedding |
| Matrix/tensor | covariance/Gram/correlation/precision, Jacobian/Hessian summaries, interaction tensor, CP/Tucker/tensor-train |
| Subspace | PCA/incremental PCA, SVD, ICA, factor model, sparse dictionary, random projection, CountSketch |
| Manifold/graph | kNN/affinity graph, coactivation graph, multiplex graph, diffusion map, Isomap/UMAP offline comparator, hypergraph |
| Topology | persistence diagrams, Betti curves, Euler, landscape/image |
| Temporal/function | lag blocks, trajectories, transition matrix, functional depth profiles, spectral measures |
| Dependence | copula, conditional density/regression residual, joint kernel embedding |

Test 128/256/512/1024/4608 dimensions where appropriate; fixed projection seed and normalization. Full covariance at d=4608 costs roughly 85 MB per float32 component; 3,500 components would require about 297 GB just for covariance. Diagonal/shared/low-rank models are defaults; full covariance only on small dimensions with support and resource checks. Incremental PCA is an option only when historical state alignment is explicitly handled. No UMAP/t-SNE trained on future/test data in primary online branch. An offline visualization is allowed but not fed back into training.

## 11. Divergence library — explicit mathematical compatibility

Implement a shared dispatcher that knows whether a measure accepts vectors, probabilities, densities, empirical sets, SPD, PSD, indefinite, paired matrices, subspaces, graphs, sequences or persistence diagrams. Never normalize an arbitrary signed activation vector into a probability by accident. Probability bins/support must align; smoothing and log base documented. For density divergences record direction and estimator. Two distributions with continuous disjoint empirical support may yield trivial empirical TV; use appropriate smoothing/sample-based metric. For unbiased MMD² negative estimates are allowed; use a separately defined nonnegative statistic for distance-based clustering. Dissimilarity is not necessarily metric, and similarity/kernel is not necessarily PSD. Check algorithm requirements.

| Family | Full planned comparison registry |
|---|---|
| Probability/information | forward/reverse KL, Jeffreys, JS/sqrt(JS), Rényi, Tsallis, Hellinger/Hellinger², Bhattacharyya coefficient/distance, Chernoff, TV, Pearson/Neyman chi-square, triangular discrimination, Cressie–Read, Amari alpha, beta/density-power, gamma/alpha-beta (explicit convention), Bregman, Itakura–Saito, Cauchy–Schwarz, Fisher divergence, KSD, PSI/CSI, histogram intersection, generalized f-divergence |
| Optimal transport | W1/W2/Wp, sliced/max/generalized sliced, entropic OT/Sinkhorn divergence, partial/unbalanced, Gromov/fused GW, Bures/Gaussian W2/FID-style, Wasserstein–Fisher–Rao, barycenter costs |
| Kernels/IPM | linear/RBF/polynomial/Laplacian/Matern/RQ and valid graph/sequence kernels, MMD (biased/unbiased), multi-kernel/deep/local/conditional MMD, energy, bounded-Lipschitz/Dudley, Fisher/Sobolev/neural IPM, classifier two-sample, density ratio |
| CDF/quantile | KS, Kuiper, CvM, Anderson–Darling, Levy/Prokhorov, integrated/weighted/max quantile, survival/hazard, characteristic/Laplace/MGF transform, cumulant profiles, empirical copula/rank comparisons |
| Point geometry | L1/L2/L2²/Lp/Linf, angular/cosine, standardized Euclidean, Mahalanobis, Canberra, Bray–Curtis, Aitchison (positive composition), rank/correlation, Hamming/Jaccard/Dice, footrule/Kendall/rank overlap, Hausdorff/Chamfer, neighborhood/geodesic/diffusion, kernel-induced, prototype–exemplar |
| Matrix/subspace | Frobenius/spectral/nuclear/Schatten, affine-invariant SPD, log-Euclidean SPD, Bures PSD, Stein/LogDet/Burg, von Neumann with domain conditions, spectral Wasserstein, principal angle/Grassmann/chordal/projector, Procrustes (paired), CCA/SVCCA/PWCCA/CKA/RV (paired) |
| Graph/topology | graph edit, aligned edge, adjacency/Laplacian spectra, heat-kernel/NetLSD/DeltaCon-style, WL/graphlet/motif kernels, community partitions, persistence bottleneck/Wasserstein, landscapes/images, Betti/Euler curves |
| Temporal/function | DTW/soft/derivative DTW, Frechet curve, edit/Levenshtein, functional Lp/Sobolev, spectral/cross-spectrum, transition-matrix, ACF distances |

Implementation priority: L2/cosine/L1/angular/diagonal Mahalanobis, JS/Hellinger/TV/KL on histograms, W1/sliced W, energy/MMD, covariance Frobenius/Bures, principal angles, DTW; then add remaining families as optional research extensions. Analytic Gaussian KL and Gaussian W2 use regularized covariance and stable linear algebra (solve/Cholesky, avoid explicit inverse); vMF normalizer must be stable in high dimensions. Test identities, symmetry only when promised, nonnegative where promised, known examples and support mismatch. Deduplicate monotonic equivalents (e.g., Hellinger vs Bhattacharyya for same BC, KL/PSI variants, cosine vs squared Euclidean on normalized vectors) when counting independent evidence; preserve named methods for reproducibility and compare estimator differences separately.

## 12. Clustering algorithm registry — planned inventory and run modes

The following registry is an implementation target, not a declaration of completed code. Distinguish native online, explicit causal adaptation, offline baseline and experimental approximation. Use established libraries where reasonable; write the novel Engram logic and simple streaming algorithms directly. Do not claim an online method by repeatedly fitting an offline algorithm over all future/all past data without accounting for retained data and multiple passes. Refitting a bounded past buffer is allowed as a separate online approximation.

| Family | Algorithms |
|---|---|
| Prototype/centroid | K-means, mini-batch/online K-means, spherical K-means, K-medians, K-medoids/PAM/CLARA/CLARANS, fuzzy/possibilistic C-means, kernel K-means, Bregman clustering, K-center, vector quantization, SOM/growing SOM, growing neural gas, competitive Hebbian, ART, DP-means/spherical DP-means, hybrid Engram |
| Bayesian/probabilistic | fixed GMM/online GMM, Bayesian GMM, DP-GMM, Student-t/DP-t mixture, vMF/DP-vMF, mixture factor analyzers, mixture PPCA, DP factor models, Pitman–Yor, HDP, dependent DP, distance-dependent CRP, IBP latent features, HMM/HDP-HMM/sticky HDP-HMM, infinite HSMM, split-merge Bayesian inference, SUGS, streaming variational, SMC |
| Density/stream | DBSCAN/HDBSCAN/OPTICS, mean shift, density peaks, KDE modes/DENCLUE, DenStream, D-Stream, DBSTREAM, CluStream, StreamKM++, ClusTree, adaptive density |
| Hierarchical | single/complete/average/weighted/centroid/median/Ward linkage, divisive, BIRCH, CURE, ROCK, CHAMELEON, Bayesian hierarchy, online hierarchy, micro–macro hierarchy |
| Spectral/graph | spectral/Ng–Jordan–Weiss, normalized/ratio cuts, affinity propagation, Markov clustering, Louvain/Leiden, unsupervised graph label propagation (community labels), stochastic/degree-corrected/nonparametric block models, diffusion clustering, shared-neighbor, hypergraph/multiplex, incremental community detection |
| Subspace/manifold/deep | K-subspaces, sparse/low-rank/spectral subspace, PROCLUS/CLIQUE/SUBCLU, PCA/ICA/NMF/dictionary clustering, diffusion map/Isomap/UMAP, DEC/IDEC, DeepCluster, SwAV, IIC, SCAN, VaDE |
| Multi-view | early/intermediate/late fusion, multi-view K-means/mixture, multiple kernel clustering, co-regularized spectral, multi-view graph, consensus/coassociation/evidence accumulation, product/mixture of experts, multiobjective, adaptive view selection, hierarchical multi-view |
| Distribution/trajectory | distribution-valued medoids/barycenters, kernel clustering of sample sets, Gaussian covariance clustering, graph/topology clustering, DTW/soft-DTW medoids, temporal regime mixtures |

Algorithm compatibility examples: K-means and Ward use squared Euclidean objective; do not pass arbitrary KL or DTW into standard K-means. K-medoids can use declared dissimilarity subject to implementation. Kernel K-means requires PSD kernel or explicitly documented indefinite approximation. DBSCAN needs a well-defined neighborhood dissimilarity and compatible implementation; triangle-inequality acceleration only for true metrics. Bayesian mixtures require actual likelihood and prior predictive; distance alone is not posterior probability. Fixed-K baseline may use evaluator-known K only as an oracle-labelled variant. IBP is overlapping latent-feature discovery, not exclusive partition; evaluate accordingly. Deep and spectral offline methods require explicit batch access and are not causal competitors without justified adaptations. SUGS/variational/SMC are inference methods, not interchangeable mixture likelihoods. Separate clustering family, inference engine, structural policy and representation in the configuration.

## 13. Bayesian and geometric core implementation details

Implement three minimally complex cold-start families before broad sweeps.

**A. Dynamic geometric Engram / online DP-means.** Start empty. For unit z, compute centroid distance (normalize centroid only if directional variant) and nearest available exemplar distance. Hybrid score S_k=(1-w)||z-mu_k||²+w min_e ||z-e||². Original w=.15 is a comparison, not assumed optimal. With no exemplars use explicitly configured centroid-only policy. Choose best component using current state. DP-means baseline creates a component when min squared Euclidean distance exceeds lambda; adaptive Engram uses a regularized radius/quantile and optional pending candidates. Maintain counts, exact incremental mean or configured EMA, Welford M2, residual statistics and exemplars. Do not claim standard batch DP-means convergence for sequential heuristic. Compare w=0, .05, .10, .15, .25, .50, 1 on development; test with equal memory where possible.

**B. Online DP-GMM with conjugate predictive.** Implement diagonal independent normal–inverse-gamma or low-dimensional normal–inverse-Wishart as separate modes. For a hard-assignment SUGS baseline, maintain n, sum and centered scatter/M2 (or equivalent conjugate posterior). Existing component log weight = log(n_k)+log p(z|D_k), new = log(alpha)+log p(z|G0). Normalize with logsumexp and select MAP or seeded sample (separate config). The collapsed predictive is Student-t under proper conjugate priors. Prior means, scales, degrees of freedom/shape parameters must be explicit, proper and based on independent/past-only data; start with regularized fixed prior, not full-data fitted mean. For diagonal NIG, define kappa_n=kappa0+n, m_n=(kappa0*m0+n*xbar)/kappa_n, a_n=a0+n/2, b_n=b0+M2/2+kappa0*n*(xbar-m0)^2/(2*kappa_n). Predictive df=2a_n and scale²=b_n*(kappa_n+1)/(a_n*kappa_n) coordinatewise. New predictive uses n=0 prior. Sum coordinate log densities for independent model; verify with numerical tests. Empty state implies new component. Exact CRP prior expected occupied count is sum_{i=1}^N alpha/(alpha+i-1), not a target K. Greedy assignments are an approximation, not exact posterior sampling. Soft variational and SMC later; decayed/tempered support is a separate nonstationary extension, not ordinary DP. Avoid overconfidence from high-dimensional independence with projected dimensions/controlled likelihood scaling as separate model changes.

**C. Online DP-vMF.** For unit z, use directional likelihood C_d(kappa) exp(kappa*m·z). Track n and resultant vector s=sum z; direction m=s/||s|| when nonzero. R=||s||/n, estimate concentration with regularization (e.g. R(d-R²)/(1-R²) approximation; cap/small-n shrinkage), use stable log Bessel/normalizer or verified approximation. Initial branch may fix kappa and put a uniform/conjugate directional prior on direction. In d dimensions the normalized uniform-sphere predictive is constant; with a vMF prior on direction and fixed concentration, derive the integrated posterior predictive from normalizer ratios using resultant vector (document formula and validate numerically). For fixed kappa and prior resultant v0, posterior direction density proportional to exp((v0+kappa*s)·m); predictive = C_d(kappa)*C_d(||v0+kappa*s||)/C_d(||v0+kappa*s+kappa*z||). A new component uses s=0. Plug-in fitted concentration is a distinct empirical-Bayes approximation; label it. Same CRP allocation, no K. Compare Gaussian vs directional with matched features and compute accounting. A diagonal Gaussian on unit vectors is a model approximation; test goodness of fit.

**Hybrid Bayesian extensions.** Initially keep Bayesian posterior and exemplar geometry separate: use exact posterior scores as primary, optionally use exemplars for candidate retrieval, or as independent acceptance/confirmation gate. Compare against pure posterior and pure hybrid distance. If retrieval prunes components, include the new-component option and audit recall against full enumeration; approximate posterior normalization is labelled. Later fit a normalized mixture of directional prototype kernel and exemplar kernels, or a calibrated separate view score. Never add unscaled negative log likelihood and Euclidean distance and call it exact Bayes. Product of experts assumes a declared model and normalization; correlated neural views can double-count evidence. Test simple standardized weighted sums first.

## 14. Engram state and structural policies

State fields: immutable ID, birth time, lineage (parents/children), status candidate/active/dormant/retired, lifetime/effective support, mean/resultant, M2 or posterior params, predictive distribution, mixture weight, concentration, residual quantile sketch/robust scale, acceptance radius, exemplar list, reliability and last-seen/activation count, per-view statistics, pending evidence, resource bytes. Maintain separate global time/index, candidate manager and budget. Do not store entire history unless explicitly a bounded baseline. Candidate and archive state included in bytes. Every accepted observation has deterministic ownership in hard mode; soft mode stores responsibilities and fractional mass consistently. Track unassigned/rejected observations, not magically lost.

**Prediction then update:** compute view features with prior transforms; score active and permitted dormant components; log current prediction/novelty/uncertainty BEFORE mutation; resolve update/creation/candidate policy; update sufficient stats/exemplars; periodically check structural policies; enforce budget; log events and time; checkpoint/evaluate through independent snapshots. A first sample creates candidate or component per configured policy. Cold start cannot estimate covariance/quantile from one sample; use proper prior, shared scale, or defer until support. Candidate creation vs permanent birth vs promotion recorded separately.

**Birth options:** (1) immediate DP posterior MAP; (2) DP-means penalty; (3) adaptive residual quantile; (4) MAD standardized score; (5) predictive tail/novelty; (6) temporal confirmed evidence and local density. Candidate holds bounded representative points plus stats, is assigned using compatible geometry, and promotes only after configured minimum support, consistency, separation, persistence and evidence. Expiry/time-to-live with deterministic reassignment/unknown handling. Do not require density confirmation for every Bayesian baseline; isolate effects. Quantile estimates from pre-update residuals, not current self-fit; use bounded independent/past reference to reduce selective-acceptance bias. For thresholds calibrate stable-stream false birth rate and report delay. A posterior new-component probability is not the same as low maximum existing likelihood or high entropy; test separately.

**Reinforce:** exact hard/soft sufficient-stat updates; configurable fixed EMA or adaptive decay based on residual, confidence, support and drift. EMA is a separate recency model, not identical to exact posterior statistics. Keep lifetime and effective counts separate. Compare frozen/no-update, exact accumulation and adaptation; track prototype movement, support and predictive change. Prevent outlier corruption with rejected/candidate path; measure coverage loss.

**Merge:** periodically find likely redundant neighbors using nearest prototype or index, then apply a full compatible distribution comparison (symmetrized KL, Bures, vMF overlap, exemplar cross-coverage, predictive fit). Require practical equivalence/penalized predictive improvement on available held-out/past buffer, not failure to reject. Combine n, sum, M2 exactly for compatible sufficient stats: M2_comb=M2_a+M2_b+n_a*n_b/(n_a+n_b)*(mu_a-mu_b)^2 coordinatewise (outer product for covariance). Combine exemplars with central/diverse selection and update lineage. Preserve old ID mapping through merge alias. Do not merge by semantic label.

**Split:** trigger on sustained residuals, multimodality, broad variance or density; fit local two-component proposal using bounded representative buffer; compare held-out predictive gain/MDL/Bayesian evidence, penalize complexity. A five-exemplar bank cannot reliably reconstruct whole-history subgroups. If past assignment sufficient stats cannot be exactly partitioned, mark approximate split, use retained data to rebuild and quantify loss; preserve parent lineage, no invented support. Split changes identities: external evaluation uses lineage-aware metrics. No split when insufficient support. BIC for mixtures is heuristic under regularity limitations.

**Dormancy/recurrence/retirement:** inactivity makes dormant, not automatically deleted. Score dormant via same representation or index, permit reactivation without new ID. Measure reactivation delay, redundancy and forgetting. Archive uses actual charged bytes, not free unlimited storage. Under budget pressure compress low-utility/duplicate state, then merge/evict according to declared label-free policy (support, recency, diversity, predictive contribution); retain tombstone IDs only if charged. Log capacity rejects. Do not guarantee retention after deletion. A hard cap is resource-based, not known semantic K.

**Memory:** compare no exemplars, central medoid/nearest centroid, reservoir, random, farthest-first, k-center, density/boundary selection; sizes 1/3/5/10/20 subject to global bytes. Candidate memory shares total cap. Include prototypes, M2/posteriors, exemplars, sketches, indices, pending, buffers, model adaptation/optimizer state if present; report frozen encoder separately plus peak RAM/VRAM, disk cache and wall time. At fixed bytes, models may differ in component count; report both. No semantic quota. Unit tests assert count/byte invariants after every event and exact merge on synthetic data.

## 15. Temporal monitoring and statistical evidence

Support sample, minibatch, rolling/tumbling/expanding/EMA/adaptive windows, multiple lags/scales and fixed+rolling reference. Window lengths/stride/hazard are config parameters. No future lookahead; if a window ends at t, decision applies at t and is not retroactive. Reference may be global, cluster-specific, or previously active regime; distinguish sample novelty, component compatibility and process drift. Compare simple residual and likelihood monitoring before higher-order windows.

Registry: CUSUM, EWMA, Page–Hinkley, MOSUM, SPRT, GLR, Shiryaev/Shiryaev–Roberts, BOCPD, ADWIN, KSWIN, Hotelling T², MCUSUM/MEWMA, kernel/graph/energy change-point, state-space innovations, HMM/sticky HDP states, sequential e-processes/confidence sequences only with valid null construction. DDM/EDDM/HDDM require true error labels and are supervised diagnostic-only. Methods need explicit false-alarm target, reset, refractory and reference policy, warm-up/minimum support, and delay metric. CUSUM and BOCPD are alternative evidence accumulators; their alarms are not automatically permanent cluster births.

Tests library: Z/t/Welch/paired, sign/Mood, Mann–Whitney/Wilcoxon/Brunner–Munzel/Kruskal–Wallis, F/Bartlett/Levene/Brown–Forsythe/Fligner, Hotelling/MANOVA/regularized high-dimensional mean and covariance (Box M when assumptions hold), Pearson chi-square/G/Fisher exact/multinomial, KS/CvM/AD, dip/Silverman, Mardia/Henze–Zirkler/BHEP, correlation/HSIC/distance covariance, conditional independence/randomization, permutation/bootstrap/block bootstrap, AIC/BIC/MDL/Bayes factor/held-out likelihood, practical equivalence. Define null, alternative, assumptions, effect size and support. Overlapping windows require dependency-aware calibration. Test non-rejection cannot justify merging by itself. For sequential use calibrate entire decision policy on held-out stable streams (including view selection, scales, repeated decisions); report false alarms per time/observations, average run length, detection probability/delay, uncertainty. No universal PSI threshold or p-value used as distance. Multiple comparison correction (Holm/Bonferroni, appropriate FDR) and independent confirmation; do not treat a billion correlated tests as independent.

## 16. Multi-view fusion

Represent each view j independently, with its own type, transforms, cluster sufficient stats and compatible metric. Candidate k receives score d_jk. Scale via reference median/MAD or empirical quantile on permissible past stable observations; avoid using the same candidate point to normalize itself. Save calibration reference and uncertainty, missing status. Compare early standardized concatenation, equal/weighted distance sum, rank sum, median/max, consensus votes, coassociation/multiple kernel, independent likelihood/mixture, product of experts under assumptions, Bayesian averaging, copula fusion, Pareto selection, adaptive reliability. When a view is missing or underpowered, use explicit renormalized weights or abstention; log effective weights. Static weights first. Adaptive weights use prequential prediction/stability improvement, cross-view consistency, reliability/sample support and cost only; no labels. Freeze selection during final testing. Calibrate fused evidence jointly; correlated views are not independent. If scores from different probability models lack comparable likelihood units, compare common downstream label-free predictive targets or use explicitly standardized geometry, not raw NLL sums. Local view specialization (per-Engram) is a research hypothesis, with equal-weight and single-view ablations. Costs include all used views and any triggered diagnostic computation.

## 17. Combinatorial search engine and experiment staging

The statistical report's grammar becomes a typed configuration of `(model, observable, scope, objective, interaction, conditioning, statistic chain, representation, divergence, temporal window, clustering family, inference, fusion, update, structural policy, memory)`. Enumerate every valid combination within a declared finite registry and budget, not literally infinite recursive compositions or continuous hyperparameters. The report's illustrative 54 trillion combinations are nominal, not unique/valid trials. Log planned, rejected (reason), deduplicated, unavailable, queued, running, completed, failed, pruned and promoted counts. Save each resolved config and hash. Equal aliases and mathematically redundant compositions share cache or equivalence family, not automatically independent scientific tests.

Example search configuration skeleton (the actual registry names resolve through list/validate):

```json
{
  "base": "configs/baseline.json",
  "grid": {
    "observable": ["embedding", "activation", "preactivation", "gradient"],
    "scope": ["early", "middle", "late", "all_profile"],
    "interaction_order": [1, 2, 3],
    "statistic": ["identity", "norm", "quantiles", "covariance", "spectral_entropy"],
    "representation": ["vector", "empirical_set", "spd", "subspace"],
    "divergence": ["cosine", "mahalanobis", "mmd", "wasserstein1", "bures"],
    "cluster": ["online_dp_means", "online_dp_gmm", "online_dp_vmf", "engram_hybrid"]
  },
  "search": {"mode": "typed_grid", "max_recursive_depth": 2,
             "max_interaction_order": 3, "max_trials": 2000,
             "seeds": [42, 43, 44], "budget_bytes": 268435456,
             "promotion": "pareto_successive_halving"}
}
```

This is an illustrative finite grid and limit, not a selected budget. Generate canonical AST/config with itertools, lazy iterator not materialized massive list; validate input types, sample unit/axes, label permissions, streaming capability, prior fit, minimum support, optional package, metric assumption and estimated resource budget. Mark equivalent operations (commutative sort; identity simplification; normalized L2/cosine). Log invalid reason. Estimate cost before extracting: sample count, layer shape, forward/backward passes, n² comparisons, covariance dimensions, component count/budget, cache size. Dry-run prints feasible candidates and cost bounds, user chooses run limit. No arbitrary hard claim that all feasible candidates can run.

Stage A: deterministic numerical and synthetic tests of all operators. Stage B: representation screen (historical fused feature, single views, early/mid/late, pooling and projection). Stage C: single-view statistics and compatible distances/clustering; cheap-to-expensive. Stage D: pair interactions, then triple/quad/higher and recursion with explicit finite caps. Stage E: distribution/matrix/subspace/graph/temporal comparison; sample vs window kept separate. Stage F: multi-view fusion with single-view controls. Stage G: structural policies, adaptive memory and temporal monitoring on nonstationary streams. Stage H: full causal runs on held-out stream families and multiple seeds; lock finalists. Stage I: independent semantic calibration and final test. A broad factorial screen, fractional factorial/random/Sobol/Latin hypercube, then successive halving/Hyperband or Bayesian optimization/evolutionary/beam where useful. Run search over new configurations only, never final-test-driven. Short screening prefixes can miss late emergence/recurrence; use representative short development streams containing all intended events, not just truncation. Compare finalists at matched full budgets and report pruned methods as screened only. Choose common label-free criteria (held-out/prequential predictive error under common target, structural stability, fragmentation, retention, resource cost); heterogeneous likelihoods not directly comparable. Maintain Pareto frontier rather than optimizing silhouette alone. Semantic development metrics can be secondary in a separate label-informed study.

## 18. Runner execution, checkpoints and output

`run.py` parses command and delegates to experiments.py. For each resolved run: set seeds (Python/NumPy/Torch/augmentation/projection/stream separately), record device, model revision, git commit/diff status, config hash, package versions, data split hashes, deterministic settings; prepare unlabeled reader; initialize encoder and selected registry ops; initialize zero components (or explicitly baseline init); consume stream; predict before update; record events; independent snapshot evaluation at fixed schedule; enforce budget; save checkpoint atomically; finalize raw results and summary. `resume` restores learner, transform/reference states, RNG, pending buffers, stream cursor, event index and scheduler state; refuse hash mismatch unless intentionally starting a new run. A replayed next observation must not be updated twice. Atomic writes temp+rename. No pickled arbitrary external checkpoints; use trusted local state arrays + JSON or standard PyTorch weights with documented loading safety. No background daemons; local sequential loop by default; optional process pool for CPU independent runs or separate GPU assignments, fixed worker count, no concurrent mutation of shared state. Each run has own output directory and cache reads. Failed run logs stacktrace and status; one failure does not erase entire sweep; no silent NaN success.

```text
runs/<study>/<run_id>/
  config.json            # fully resolved, immutable
  manifest.json          # model/data/code/RNG/device/deps
  status.json            # started/completed/failed/resumed
  events.jsonl           # birth/merge/split/retire/alarm + evidence
  prequential.csv        # time, scores, predicted ID, latency, unknown (no true labels)
  metrics.csv            # snapshot metrics with split/protocol
  resources.csv          # bytes, peak RAM/VRAM, forward/backward counts, runtime
  checkpoints/           # state arrays + metadata and cursor
  calibration/           # labeled mapping separated from learner checkpoint
  figures/               # optional plots
  summary.json           # final aggregate
```

Report per-run metrics and across-run paired summaries; retain raw data with schema version. Store expensive per-sample vectors only if explicitly configured. `report` generates CSV tables, accuracy/retention vs time, K(t), occupancy, novelty and false births, latency/memory, confusion, per-view cost and Pareto plot. Keep output simple and reproducible. For historic reproduction, note missing details and protocol deviations beside numbers.

## 19. Calibration and evaluation (strictly separate)

Freeze Engram state and all fitted transformations before calibration. Learn hard or soft many-to-one mapping on a separate labeled partition only. Counts C_kc from hard assignments or sum of posterior responsibilities; with prior beta, P(c|k)=(C_kc+beta_c)/(sum_c C_kc+sum_c beta_c). Aggregate P(c|x)=sum_k P(c|k) P(k|x) for normalized probabilistic model. For geometric hard membership use lookup; a softmax of distances is a calibrated heuristic only if fitted/defined explicitly. Handle unseen/unmapped components by abstention or declared prior/backoff (report separately); do not use test labels to fill mappings. Thousands of clusters vs small calibration set leads to sparse support: report coverage, samples/component, abstention, fragmentation, mapping sensitivity to calibration budget; compare different label budgets (including no semantic readout). Do not tune discovery on final calibration. Hungarian one-to-one mapping only historical fixed-K control. No semantic labels for cluster births, merges or weights. True unknown class cannot be named without supervision; cluster discovery and semantic classification separate.

**Intrinsic:** silhouette, Davies–Bouldin, Calinski–Harabasz where valid, Dunn, quantization/coverage error, held-out predictive NLL where comparable, assignment entropy, occupied/effective K, singleton fraction, occupancy distribution, stability, drift, resource and latency. Avoid interpreting low quantization error from singletons as success; evaluate with complexity and held-out fit. Approximate expensive indices on fixed sampled points with seed.

**External clustering (evaluator only):** ARI, NMI, AMI, homogeneity, completeness, V-measure, B-cubed, purity, per-class component fragmentation/mapping distribution, discovery precision/recall and coverage. Purity favors fragmentation; ARI/completeness may penalize useful within-class modes. Report jointly, not one metric optimized. For overlapping latent features use compatible metrics rather than exclusive partition scores.

**Semantic:** held-out test accuracy, balanced accuracy, macro/micro F1, per-class recall, weakest and weakest-three, confusion, coverage/abstention, selective risk, calibration support; separate calibration performance from test. Test split locked until selection final. No test labels in learner, no test predictions used to choose hyperparameters. If repeated test inspection occurs label exploratory and obtain new held-out evaluation.

**Continual:** fixed independent probe sets for previously seen distributions at checkpoints; predict before update on stream; record acquisition speed, detection delay, missed/false births, recurrence reuse vs rediscovery, component identity survival/lineage, adaptation, average/worst forgetting and BWT. For class c, forgetting=max_{s<=t}A_sc-A_tc after first exposure; define BWT from first learned checkpoint to current. A fixed readout vs fresh per-checkpoint semantic mapping estimate different quantities; report separately. For unseen labels, use unlabeled predictive retention and evaluator-only clustering measures. Test whether adaptation actually matters via frozen initial state/no updates and matched encoder+memory baselines. A stationary IID stream and high final accuracy alone are not continual-learning proof.

**Statistics and comparisons:** at least three independent paired seeds for screening; more (e.g. 5–10 as resources permit, chosen based on variance and power) for confirmatory comparisons. Report mean/SD, paired differences, confidence intervals, effect size, seed-level outcomes; bootstrap/permutation at independent-run or dependence-aware block level, not individual correlated images as independent replicates. Compare fixed memory and compute/resource tradeoff, including all learner state and extraction cost. For large search, selection bias controlled by independent confirmation and predeclared hypotheses. Report all major controls, failures and deviations; no claim of novelty from combination alone. Main scientific contrasts: no update vs online, fixed K vs autonomous, pure geometry vs exemplars, plain DP-GMM/vMF vs structural policy, immediate vs confirmed birth, merge/split on/off, dormancy vs retirement, single view vs fusion, cheap vs expensive views, first-order vs higher-order, fixed vs adaptive encoder, common metric vs new divergence. Add close prior art before any publication novelty claim.

## 20. Testing and acceptance criteria

Use `python run.py test` as the one entry. Unit tests numerical, synthetic and protocol-level. Test known exact values and edge cases: zero vectors, NaN/Inf, empty cluster, singleton, zero variance, singular covariance, support mismatch, degenerate spectra, missing view, mismatched sample IDs, invalid signed probability, nonmetric kernel, optional dependency missing, budget exhaustion. Verify L2²=2(1-cos) for unit vectors, identical distributions zero where applicable, MMD unbiased may be negative, KS/W1 known examples, analytic Gaussian KL/W2, vMF normalization/predictive numerical checks in small dimensions, DP prior scores and logsumexp, Welford vs batch, weighted updates, exact merge scatter, stable quantile sketch tolerance. Verify synthetic unknown-K clustering and posterior growth, split/merge lineage, dormant reactivation, outlier rejection and cap enforcement.

Causal tests: permute true labels with same stream observations and assert identical learner states; change suffix after time t and assert prefix predictions/state unchanged; alter final test file and assert training/cache/selection unchanged; assert no ground-truth fields passed to learner; simulate checkpoint/resume and compare predictions/events/state to uninterrupted run; verify no future fit/cache access, frozen weights/optimizer unchanged, calibration cannot mutate checkpoint; test sample vs batch axes, per-example gradient vs batch average, paired CKA fails for mismatched IDs. Synthetic tests can include identical marginal but changed covariance/XOR/temporal dependence, prior-only shift, recurrence, transient anomalies; no claim detection universal. Smoke test CPU tiny dataset, no external weights needed. Integration test a tiny frozen encoder plus all basic modules; GPU test optional. Each implemented method moves to tested only after numerical/domain tests; validated only after independent experiment evidence. Maintain a METHOD coverage table with implementation/tests/causal status and cost. Unavailable does not mean failed scientifically.

## 21. Phased work plan with exit gates

| Phase | Deliverable | Exit gate |
|---|---|---|
| 0 | Minimal repo, runner, JSON validation, registry, synthetic smoke, logging | one CPU command runs; invalid config fails clearly |
| 1 | Data/split/stream manifests, frozen DINOv2 extraction/cache and historical baseline | disjoint split and causality tests; exact recipe where known; deviations documented |
| 2 | Online K-means, DP-means, DP-GMM conjugate/SUGS, DP-vMF, zero-cluster state | known synthetic mixture/recurrence checks, stable posterior, no supplied K |
| 3 | Engram hybrid geometry, sufficient stats, memory, many-to-one evaluator | exact update/byte invariants, pure and hybrid baselines, calibration isolation |
| 4 | Core forward/gradient/loss probes, basic stats/representations/distances | validated axes/label-free objective; per-sample derivative tests; cache equivalence |
| 5 | Broad first-order statistical/divergence and clustering registry | every method has status, formula/type/cost; primary families tested; offline controls tagged |
| 6 | Pair/higher-order/recursive stats, matrix/graph/subspace/transport/topology | synthetic dependence tests and estimator stability; valid typed compositions |
| 7 | Temporal windows, birth confirmation, merge/split, recurrence, adaptive updates | event lineage, memory and null false-alarm tests; separate structural ablations |
| 8 | Multi-view fusion, optional additional model architectures, advanced inference | standardized/normalized fusion verified; independent views and costs accounted |
| 9 | Search engine, factorial screen, Pareto/halving, resume | dry-run produces finite valid plan, no test access, resume reproducible |
| 10 | Full matched experiments across IID, emergence, recurrence, drift, overlap | time-resolved acquisition/retention, resource comparison, independent seeds |
| 11 | Locked confirmatory runs, separate calibration and test, reports | independent evidence and confidence intervals; failed/null findings disclosed |

Every phase leaves a runnable repo. Don't implement 100 expensive algorithms before the simple DP and hybrid baselines work. Add operators in batches by type, with tests, then register. The catalog remains exhaustive relative to a versioned list; planned methods may not be feasible under a particular hardware budget. The main run never requires optional graph/topology/OT dependencies. No code has been created or modified by this plan.

## 22. Open decisions and explicit limitations

1. Hardware, runtime and memory budgets have not been supplied; example byte/seed/trial values are provisional, not measured capacity. Validate with dry-run and short benchmarks.
2. Exact expanded Bayesian-mixture configuration and cluster/test outcomes are unrecovered. Do not attribute 95.87%/95.53% to it.
3. DINOv2 layer scopes, auxiliary objective/head and pretraining provenance must be pinned before comparing gradient probes. No assumption that gradients improve semantic clustering.
4. Cold-start priors, concentration/penalty, adaptive thresholds, candidate confirmation, merge/split evidence, decay, dormancy and adaptive weights are hyperparameters/hypotheses, not predetermined scientifically justified rules.
5. The attached report addresses distribution-shift detection; this plan extends it to clustering. Its named methods are established/statistical probes, not validated EngramStream contributions. Exhaustive coverage means the finite registered catalog and compatible configured subsets, not all possible mathematics. The actual number of valid configurations is unknown until enumeration.
6. Deterministic neural transformations cannot create information about unobserved labels or pure conditional shift not present in inputs. Multiple observables may improve finite-sample detection but are correlated and sometimes algebraically redundant.
7. Treat complex methods such as PID, conditional divergence, nonparametric temporal Bayesian inference, graph/topology, deep clustering and higher derivatives as optional staged implementations; their estimator/inference definitions need explicit validation, not placeholder approximations called by established names.
8. Publication novelty, performance and continual-learning benefits remain to be established by matched experiments and literature review. Avoid conflating static calibration accuracy with causal discovery and retention.

## Source basis

- *Proposed Novel Methods: Complete Evidence-Based Research Record*, 2026-11-17, sections 1.1–1.8 and 3: historical EngramStream representation, assignment, experimental results, limitations and unresolved expanded mixture. Supplied Markdown.
- *Statistical Detection of Distribution Shift in Deep Learning Data Streams*, November 2026, 42 pages, chapters 1–30: observables (2–10), interactions/statistics/representations (11–18), divergences/tests/temporal evidence (19–25), typed grammar and research safeguards (26–29). Supplied PDF. The report explicitly notes its taxonomy is extensive but not mathematically exhaustive. 
- Prior EngramStream 2.0/3.0 discussion: proposed dynamic clustering, structural policies, multi-view fusion, and broad clustering catalog. Repository layout, CLI, interfaces, priors, tests, resource policies and phased implementation are new planning decisions, not recovered source code or completed experimental results.
