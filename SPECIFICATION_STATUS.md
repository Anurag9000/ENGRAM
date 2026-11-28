# EngramStream specification traceability

This is a scoped implementation record, not a declaration of scientific completeness. The authoritative research specification is RESEARCH_PLAN.md. Registry coverage counts identifiers, including variants and aliases; it is not a completeness measure for the whole plan. All evidence below must be interpreted with METHODS.md's scope declarations.

| Plan sections | Operational source / test entry | Remaining boundary |
|---|---|---|
| 1–3 causal objective, runner | experiments.py, run.py, test_protocol.py | Strict checks cover sample-stream paths; broader config contracts and all alternate runners require separate audits. |
| 4–5 contracts | observation_contract.py, views.py, registry.py, test_observation_contract.py | Unknown per-method metadata remains null; typed numeric arrays do not cover arbitrary structured outputs. |
| 6 data | data.py, streams.py, core50.py, test_core50_streams.py | Real CORe50 and DINO data/weights not provisioned in CI; custom session protocol is not official NI/NC/NIC reproduction. |
| 7–8 probes/interactions | models.py, parameter_geometry.py, views.py, neural and full-dependency tests | Exact full-network geometry is intentionally excluded; sketch fidelity and architecture-specific real-data coverage require experiments. |
| 9–12 numerical library and clusters | registry.py, METHODS.md, individual numerical tests | No planned registry names; full per-operator accuracy, domain and integration evidence not established. |
| 13 core Bayesian and geometric | engrams.py, mixtures.py, bayesian_full.py, test_bayesian_full.py | Priors, dimensionality, concentration and allocation require matched sensitivity studies. |
| 14 lifecycle | view_engrams.py, structural_evidence.py, test_structure.py, test_structural_evidence.py | Retained-bank checks are heuristic; approximate splits report unsupported history; policies are not universal across all learners. |
| 15 sequential evidence | detector_experiment.py, structural_calibration.py | Finite synthetic null calibration, not universal false-alarm guarantees or complete real-stream joint calibration. |
| 16 fusion | bayesian_views.py, predictive_fusion.py, adaptive_view_selection.py | Copula marginal updates are approximate; adaptive acquisition and model averaging need resource-matched scientific validation. |
| 10,16 adaptive coordinates | streaming_pca_engram.py, adaptive_encoder.py | Low-rank discarded scatter is explicit; raw banks preserve consistency, not full history. |
| 17 finite search | search.py, design.py, campaign.py, continuation_search.py | Exact counts only for declared finite campaigns; mathematical-equivalence enumeration and heterogeneous GPU packing remain limited. |
| 18 execution and reporting | provenance.py, experiments.py, research_report.py, test_provenance_report.py | Version-2 checkpoint compatibility; peak process memory is not exact learner heap. Detailed report covers development only. |
| 19 calibration/evaluation | calibration.py, evaluation.py, stream_evaluation.py, continual_metrics.py | Semantic novelty proxies are not true local-mode discovery, and explicit lineage support differs by learner. |
| 20 tests | run.py test; run.py audit-protocols | Finite tests and short prefix audits do not establish full scientific fidelity. |
| 21–22 scientific gates | configs/reproduction.json, configs/cifar10.json, configs/core50_session.json | Historical exact reconstruction, real GPU experiments, matched full-scale screening and locked independent confirmation are outstanding. |

Commands:

    python run.py coverage
    python run.py test
    python run.py audit-protocols --out runs/protocol_audit.json --strict
    python run.py plan-campaign --config configs/specification_campaign.json --out runs/campaign
    python run.py report --group runs --out reports/development

No claim is made that all possible combinations or all research experiments have been executed.
