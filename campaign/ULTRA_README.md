# Ultra-focused master campaign (default)

512 explicit entries plus batched fixtures. 706 deferred rows retain the exact earlier focused candidates and seeds. All previously focused candidate configurations retain at least one feasibility run; mandatory references, integrated lifecycle ablations, real controls and event-complete comparisons keep paired seeds. One-seed outcomes are NOT scientific comparative claims. No algorithm removed.

    python run.py master-campaign --action plan
    python run.py master-campaign --action run --allow-real --allow-download
    python run.py master-campaign --action report
    python run.py master-campaign --action replication-plan

Review replication_candidates.json, including failures, underexplored mechanisms and objective-specific evidence. Select group IDs in {"groups":["G0001", ...]} (use actual IDs from the report). Include matched controls and theoretically distinctive or unresolved mechanisms, not only top scores.

    python run.py master-campaign --action replicate --selection groups.json --followup-ledger runs/replication
    python run.py master-campaign --suite replication --ledger runs/replication --action run --allow-real --allow-download
    python run.py master-campaign --suite replication --ledger runs/replication --action propose

Replication ledger carries completed artifacts by reference; preserve the source ledger. It runs only selected missing seeds and dependency closure. Use the focused promotion instructions for intermediate/full confirmation. Final-test gates remain separate.

The event-complete stream has controlled initial/birth/drift/split/absence/return/merge/rare-outlier phases and evaluator-only local mode truth. It supplements, not replaces, isolated-event controls; phase metrics do not prove exact lifecycle-event attribution. All 16 hypothesis groups and ten outstanding implementation blockers remain visible.

Optional legacy modes: --suite focused --ledger runs/master_focused; --suite exhaustive --ledger runs/master_exhaustive. Use separate ledgers; old manifests cannot be reused after code changes.
