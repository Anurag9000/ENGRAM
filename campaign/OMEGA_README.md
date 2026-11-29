# Omega campaign (opt-in)
Omega retains the immutable Ultra scientific ledger, all deferred replication rows, original gates and original child IDs.

    python run.py master-campaign --suite omega --action plan
    python run.py master-campaign --suite omega --action run --allow-real --allow-download
    python run.py master-campaign --suite omega --action report
    python run.py master-campaign --suite omega --action replication-plan

Omega uses runs/master_omega by default. Ultra remains the overall default. Inspect omega_bundles.json, omega_evidence.json, omega_runtime.json, original job_ledger.csv and per-job outputs. Synthetic identity offline and multiview jobs reuse exact preprocessed inputs in a bounded persistent CPU worker; RNG transitions are replayed and consumers receive private arrays. Original dependency order and approval gates remain unchanged. Frozen DINO CLS, patch and register token probes with exact plain source specifications share one no-grad forward tuple in the existing observation bank. Reviewed deterministic view-expression trees share common subexpressions within the current observation only; arbitrary registry operators and adaptive states are not memoized. Observation bank metrics record descriptor-specific hits and misses. Other rows retain isolated subprocess execution and existing caches. No final-test or confirmation gate is bypassed.

## Outstanding work
Global multi-learner state vectorization, exact checkpoint branching, universal sufficient-statistic and algebraic equivalence engine, GPU-resident workers, cross-family multi-fidelity continuation, sequential stopping, interaction design and automatic minimum evidence selection are not certified or implemented by these changes. Candidate bundles are planning metadata, not independent launches. The ten blockers and unmapped fixtures remain visible. Run full tests and matched parity benchmarks before claiming speedups.

## Execute a subset of runtime bundles
Run plan first. Use IDs from the generated omega_bundles.json, not the static candidate index.

    python run.py master-campaign --suite omega --action run --bundle O0001 --bundle O0002

Original job identities, canonical dependencies, preflight rows and approval gates are retained. A full run still executes all rows in original dependency order. omega_bundle_status.json tracks each bundle's original row statuses; omega_invocations records per-invocation persistent calls and subprocess launches.

## Reviewed evidence planning
Copy OMEGA_EVIDENCE_TEMPLATE.json and fill every requirement with adequate alternative sets of original scientific IDs (including matched controls, distinct replicates and required evidence). Supply positive cost estimates or measured costs for every incomplete nonalias dependency, mandatory IDs and a review note. Do not use hypothesis tags alone as sufficiency. Then run:

    python run.py master-campaign --suite omega --action evidence-plan --selection reviewed_evidence.json

The solver proposes a minimum additional-cost dependency-closed selection within the supplied requirements, with bounded branch-and-bound and explicit optimality status. It never prunes or launches the original jobs, never counts blocked or final-test rows as evidence, and refuses unresolved requirements. It does not prove sufficiency of human-reviewed alternatives. Replication and final-test gates remain separate. No automatic statistical stopping policy is installed.

## Verification and exact expression reuse
Reviewed deterministic builtin expressions can also reuse complete typed numerical results across jobs using the independently frozen content-addressed observation bank. Only existing bank-eligible observations can enter the cross-job cache, and local expression memoization has a 32 MiB array cap per observation. Tests compare ordinary and persistent offline assignments and summaries on identical data, test the runtime plan and dependency closure, and compare plain DINO token values and forward counts using a tiny mock model. Real-model numerical parity and measured cold/warm runtime are still separate requirements.
