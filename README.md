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

The online vector runner supports DP-means, prototype/exemplar hybrid, diagonal NIG collapsed DP-GMM (greedy MAP) and fixed-concentration directional DP-vMF (uniform prior on direction). It logs pre-update predictions, capacity rejection, checkpoint state and separate development metrics. Calibration maps many components to one label using a disjoint split. Official test is deliberately not evaluated by this initial runner.

See METHODS.md for status and outstanding work. The broad research design is not equivalent to implemented coverage. Tests are included; no full CIFAR or publication experiment has been executed. Dependencies in requirements-extra.txt are optional.
