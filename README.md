# ENGRAM — EngramStream research

Task-free, label-blind streaming statistical clustering. Cold start with zero components; no semantic count in the learner. A compact Python research implementation, not a validated paper result.

## Quickstart

    python -m pip install -r requirements.txt
    python run.py test
    python run.py list
    python run.py validate --config configs/smoke.json
    python run.py train --config configs/smoke.json
    python run.py train --config configs/nonparametric.json
    python run.py sweep --config configs/combinatorial.json --dry-run
    python run.py sweep --config configs/combinatorial.json
    python run.py report

Synthetic runs are offline-network-free. For CIFAR, explicitly configure dataset download and a pinned DINOv2 revision. Current runner computes pointwise features on demand; no future-data fitting. Never use semantic evaluation labels for discovery.

## Current scope

The online runner supports cold-start DP-means, prototype/exemplar hybrid, diagonal NIG collapsed DP-GMM (greedy MAP), fixed-concentration directional DP-vMF, multi-view medoids, fuzzy ART, decayed microclusters and fixed-K online controls. It logs pre-update predictions, structural events, state estimates, checkpoint state and separate development metrics. Calibration maps many components to one label using a disjoint split. Official test evaluation requires explicit run locking.

See METHODS.md for status and outstanding work. The broad research design is not equivalent to implemented coverage. Tests are included; no full CIFAR or publication experiment has been executed. Dependencies in requirements-extra.txt are optional.


## Multi-view experiments and final evaluation

    python run.py train --config configs/multiview.json
    python run.py ablate --config configs/ablation.json --dry-run

For CIFAR use configs/cifar10.json or configs/cifar10_multiview.json as templates. Replace the revision placeholder with a verified immutable DINOv2 git SHA, provision datasets, explicitly permit weight download, and review parameters before running. These configurations are not claimed to be validated defaults.

    python run.py extract --config configs/cifar10.json --split stream
    python run.py train --config configs/cifar10.json
    python run.py calibrate --run runs/<study>/<id>
    python run.py evaluate --run runs/<study>/<id> --split development
    python run.py lock --run runs/<study>/<id>
    python run.py evaluate --run runs/<study>/<id> --split test

Only lock after choosing the final configuration independently of the official test. Do not use final test results to select new hyperparameters. Readout calibration is supervised; clustering updates are not. CPU CI does not exercise DINO weights or CIFAR downloads.


## Statistical sweep and continual probes

    python run.py sweep --config configs/statistics.json --dry-run
    python run.py train --config configs/continual.json
    python run.py regime --config configs/regime.json

The typed view search enumerates compatible finite expression/distance pairs and bounded subsets, not every imaginable statistic. Regime clustering uses trailing windows and produces its own event output, not semantic image accuracy. Checkpoint probe metrics separate refitted readouts from the fixed initial readout; probe labels are evaluator-only and never feed component updates.


## Historical and offline controls

    python run.py reproduce --config configs/reproduction_smoke.json
    python run.py offline --config configs/smoke.json --algorithm kmeans --params '{"n_clusters":5,"random_state":42}'

Historical CIFAR reconstruction uses configs/reproduction.json after pinning the encoder. It includes 5,000-example initialization, fixed K=10 and stream-label Hungarian mapping for historical evaluation only. Missing historical source and boundary/exemplar details remain explicit reconstruction deviations. Offline comparators are transductive and never described as continual learners.

See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the complete original plan and [METHODS.md](METHODS.md) for actual implementation status. Planned entries are not executable algorithms. Use the Actions tab for CPU test results.

## Bayesian posterior and detector experiments

    python run.py train --config configs/full_covariance.json
    python run.py particles --config configs/particles.json
    python run.py detect --config configs/detector.json

Particle mixtures report marginal predictive density, ESS, resampling and posterior component count, not a fictitious global ID across differently partitioned particles. Sequential detectors use independently generated null paths for finite-horizon threshold calibration.

## Label-free comparison

    python run.py sweep --config configs/selection_sweep.json --skip-completed
    python run.py rank

Ranking uses a common raw-input prediction proxy, calibration coverage, estimated persistent state and recorded stream latency. It compares identical data/split manifests only and does not read semantic accuracy or official test results. It is not a guarantee that the best proxy is the best semantic clustering.

## Pinned CIFAR experiment setup

CIFAR-10, CIFAR-100 and historical reproduction configs now pin upstream DINOv2 commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`. For a GPU machine, explicitly authorize data/model downloads:

    python run.py extract --config configs/cifar10.json --split stream --allow-download
    python run.py extract --config configs/cifar10.json --split calibration --allow-download
    python run.py extract --config configs/cifar10.json --split development --allow-download
    python run.py train --config configs/cifar10.json --allow-download

Use the same flags for the corresponding training config. The cache is external to the learner; it only exposes requested per-image features. Vector embedding extraction supports fixed batches; multi-view and derivative probes stay at batch size one. The pinned source revision is verified upstream, but this repository has not yet verified a real DINOv2 GPU run. Download permission is explicit; do not interpret this as a reproduced benchmark.

## Experimental design and promotion

    python run.py train --config configs/shifted.json
    python run.py promote --config configs/promotion.json --dry-run
    python run.py promote --config configs/promotion.json

Promotion uses complete independent development rungs and label-free common-target metrics. It is not standard Hyperband continuation. Dry-run reports shape-level resource estimates.

## Local encoder and deep clustering controls

Local `resnet_ssl` or `vit_ssl` model configurations require `checkpoint`, `sha256`, `provenance` and an architecture matching the exported state dictionary with identity classifier. They never download weights. For an offline control:

    python run.py offline --config configs/smoke.json --algorithm dec --params '{"k":5,"pretrain_epochs":2,"epochs":2}'

DEC/IDEC are transductive, not continual learning methods.

## Temporal and multi-view Bayesian experiments

    python run.py train --config configs/sticky_franchise.json
    python run.py train --config configs/bayesian_views.json

The temporal branch is a single-path approximation, not a full HDP-HMM inference implementation. Shared Bayesian views require vector observations and a declared independent likelihood model.

## Adaptive finite-space optimization

    python run.py optimize --config configs/optimization.json --dry-run
    python run.py optimize --config configs/optimization.json

The search uses only common-target development scores, with declared resource/coverage penalties. Set `method` to `bayesian_optimization`, `beam_search` or `evolutionary_search`.

## Robust and low-rank mixture controls

    python run.py offline --config configs/smoke.json --algorithm student_t_mixture --params '{"k":5}'
    python run.py offline --config configs/smoke.json --algorithm mixture_factor_analyzers --params '{"k":5,"rank":2}'
    python run.py offline --config configs/smoke.json --algorithm mixture_ppca --params '{"k":5,"rank":2}'

## Method inventory

    python run.py coverage
    python run.py list --status planned

Counts are method identifiers, not distinct algorithms or evidence of scientific validation.

## Additional causal density and memory controls

    python run.py train --config configs/grid_stream.json
    python run.py train --config configs/shared_density.json
    python run.py train --config configs/recency_dp.json
    python run.py train --config configs/memory_policy.json

The density-grid/shared-density methods are documented streaming variants. Recency-weighted Gaussian allocation is distinct from exact dependent-DP inference.

For a bounded vectorized diagonal Bayesian scoring control:

    python run.py train --config configs/vectorized_dp.json

Additional fusion control: `python run.py train --config configs/rank_fusion.json` (relative ranking with an absolute novelty gate).

Optional indexed geometric Engram: `python run.py train --config configs/indexed_engram.json`. Audit records compare approximate assignments with exact enumeration; novelty falls back to full search when needed.

Robust online mixture control: `python run.py train --config configs/robust_dp.json` (fixed-scale Student-t emissions and assumed-density inference).

Weighted stream-summary control: `python run.py train --config configs/merge_reduce.json`.

Additional optional PyTorch offline controls:

    python run.py offline --config configs/smoke.json --algorithm iic_vectors --params '{"k":5,"epochs":5}'
    python run.py offline --config configs/smoke.json --algorithm scan_vectors --params '{"k":5,"epochs":5}'
    python run.py offline --config configs/smoke.json --algorithm deepcluster_vectors --params '{"k":5,"epochs":5}'

These train small neural heads on the selected stream feature matrix and report transductive metrics only.

Adaptive downstream encoder control: `python run.py train --config configs/adaptive_encoder.json`. Set `cluster.train_encoder` false for the matched frozen random encoder comparison.

Independent-rung bracket search and local scheduling:

    python run.py hyperband --config configs/hyperband.json --dry-run
    python run.py parallel --config configs/parallel.json --dry-run

Remove `--dry-run` to execute. GPU slots must be explicitly configured as `cuda:<physical index>`; each isolated worker sees one device. Use a separate output/config for independent repetitions.

Structural-policy null-path calibration: `python run.py calibrate-structure --config configs/structure_calibration.json --dry-run`. Use independent synthetic null paths, report the attainable confidence bound, and do not transfer a simulated guarantee to real streams without verification.

Overlapping latent-feature control: `python run.py latent --config configs/latent_features.json --params '{"sweeps":10}'`.

Overlapping subspace enumeration: `python run.py subspace --config configs/latent_features.json --params '{"max_order":2,"min_samples":2}'`. Results are catalogs of subspaces and memberships, not exclusive semantic partitions.

Local auxiliary models: `python run.py train-auxiliary --config <spec.json>` accepts `model` (`id`, `input_dim`, `hidden`, `latent`), `training_matrix` (local numeric .npy), `provenance`, `output` (.pt), and `training` (`epochs`, `batch_size`, `lr`, `seed`, `device`). Use the emitted model configuration in the central runner. Generative models are frozen during clustering; no official test split is used by auxiliary training.

Checkpoint-continuation search: `python run.py successive-halving --config configs/successive_halving.json --dry-run`. Remove `--dry-run` to train on fixed stream prefixes, resume promoted candidates, and finish full-length finalists. Do not confuse prefix resource allocation with independent complete-stream promotion.

## Adaptive density, growing SOM, and manifold windows

    python run.py train --config configs/adaptive_density.json
    python run.py train --config configs/growing_som.json
    python run.py regime --config configs/manifold_regime.json

See METHODS.md for the exact scoped mathematical definitions and limitations.

    python run.py train --config configs/d_stream.json
    python run.py train --config configs/streamkmpp.json
    python run.py train --config configs/online_hierarchy.json

These finite-domain, coreset-tree and persistent CF controls have explicit scope notes in METHODS.md.

## Image-domain deep clustering

    python run.py deep-image --config configs/deep_image_smoke.json --algorithm deepcluster
    python run.py deep-image --config configs/deep_image_cifar10.json --algorithm swav --allow-download

The other choices are `iic`, `scan`, and `vade`. These train image encoders from scratch on the selected training split and are offline controls, not continual discovery runs. The CIFAR example is a proposed GPU configuration, not a reported result.

    python run.py train --config configs/streaming_variational.json
    python run.py train --config configs/truncation_free_variational.json

These are coordinate-optimized streaming variational controls, the latter using adaptive represented support and an explicit approximate remainder factor.

    python run.py offline --config configs/temporal_slice_smoke.json --algorithm hdp_hmm --params '{"sweeps":2,"alpha":8,"gamma":0.3}'
    python run.py offline --config configs/temporal_slice_smoke.json --algorithm sticky_hdp_hmm --params '{"sweeps":2,"alpha":8,"gamma":0.3}'
    python run.py offline --config configs/temporal_slice_smoke.json --algorithm infinite_hsmm --params '{"sweeps":2,"alpha":8,"gamma":0.3,"duration_max":4}'

These sample ordered offline paths using retrospective slice expansion and fail on resource-cap exhaustion.

    python run.py train --config configs/incremental_community.json
    python run.py train --config configs/spectral_online.json
    python run.py train --config configs/optics_stream.json

These use finite rolling graph state and explicit incremental update/maintenance contracts.

- `configs/clustree.json`: bounded anytime CF tree; deterministic visit budgets, buffered insertions and idle refinement (not wall-clock original scheduler).

- `configs/adaptive_view_selection.json`: causal anchor plus cost-budgeted optional view acquisition; unselected stream expressions are not evaluated. Relative acquisition costs are declared; evaluator extraction is independent. Periodic exploration and past anchor-agreement margins guide selection, with masked per-component banks and no label feedback.

### Additional visual benchmark

Provision the CORe50 RGB dataset locally at data/core50_128x128 (https://vlomonaco.github.io/core50/), then inspect configs/core50_session.json and use the central train command. Development and calibration use distinct complete training sessions; official held-out sessions are accessed only through locked evaluation. The configuration is an ENGRAM-specific session stream, not official scenario reproduction. No automatic CORe50 download is performed.

### Finite persistent campaign ledger

    python run.py plan-campaign --config configs/specification_campaign.json --out runs/campaign
    python run.py execute-campaign --ledger runs/campaign --max-jobs 5

The ledger explicitly counts nominal, scanned, unscanned, rejected, unavailable, syntactically deduplicated and queued jobs. Execution records isolated attempts, logs and completed/failed states; --retry starts a new attempt for a failed/interrupted job. The supplied campaign is a finite screening example, not exhaustive enumeration of all research possibilities, and has no final-test command.

### Cross-configuration protocol audit

    python run.py audit-protocols --out runs/protocol_audit.json --strict

Checks the available synthetic identity-model sample-stream configs for pure repeated predictions, numeric state budgets and exact checkpoint continuation on a declared short prefix. External model/data configs and separate runners are explicitly not exercised. The full-dependency CI records the audit results, separately from unit tests.

### Master research campaign

See [campaign/README.md](campaign/README.md) and the committed job ledger. Use `python run.py master-campaign --action plan` to generate the runtime ledger, then `--action run` to execute it with explicit real-data and final-test gates.

The default master campaign is now the [focused hypothesis-driven suite](campaign/FOCUSED_README.md). The previous exhaustive suite is available with `--suite exhaustive`.

The default campaign is now [ultra-focused](campaign/ULTRA_README.md), with deferred replication and event-complete diagnostics. Select `--suite focused` or `--suite exhaustive` for the larger campaigns.
