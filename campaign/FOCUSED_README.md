# Focused ENGRAM research campaign

Default master campaign now uses FOCUSED_JOBS.jsonl (1200 explicit entries) with integrated train/freeze/calibrate/development evaluation. The original exhaustive suite is preserved with --suite exhaustive and its own separate ledger. No methods were removed. All 16 scientific hypotheses have traceability, and all 10 implementation blockers remain visible. Method fixtures are batched in groups of 32, with individual records. The focused diagnostic suite uses matched known-regime windows and includes weak-view parity/XOR controls. Diagnostic AUC is distinct from continual clustering metrics.

    python run.py master-campaign --action plan --ledger runs/master_focused
    python run.py master-campaign --action run --ledger runs/master_focused --allow-real --allow-download
    python run.py master-campaign --action report --ledger runs/master_focused

Use --suite exhaustive --ledger runs/master_exhaustive for the original expanded suite. A different suite or code revision needs a separate ledger. Screening uses three paired seeds; real screens are shortened and not full-scale confirmation. Confirmation should follow evidence from the initial screen, not a fixed provisional Cartesian grid. Numerical fixtures and short synthetic runs are not scientific validation. Unselected experiments are retained in MASTER_JOBS.jsonl and the optional typed generator. No automatic test access.

## Evidence-driven promotion (no preallocated confirmation grid)

After screening, run `python run.py master-campaign --action propose --ledger runs/master_focused`.
Review promotion_candidates.json: complete 3-seed groups, matched provenance, four label-free objectives and Pareto status. Preserve weak-view synergy and mandatory controls; select at least two candidates including a reference per matched group. A selection JSON contains {"candidates":["<candidate hash>","<matched reference hash>"]}. No test result is read.

    python run.py master-campaign --action promote --ledger runs/master_focused --selection selection.json --followup-ledger runs/intermediate --fidelity intermediate
    python run.py master-campaign --suite followup --ledger runs/intermediate --action status
    python run.py master-campaign --suite followup --ledger runs/intermediate --action run --allow-real --approvals approvals.json

Use fresh seed groups 51–53 for intermediate screens and 101–105 for full confirmation. Use --suite followup --ledger runs/intermediate --action propose to select full-scale candidates after intermediate results. Create full ledger with --action promote --fidelity full and a new --followup-ledger. Approvals are {"job_ids":["P00001", ...]} reviewed separately; final lock/test IDs require separate approval. Real seed variation does not make overlapping training data a new independent dataset; historical CIFAR test exposure remains explicitly exploratory. Confirmation and numerical fidelity must be established by results, not planned counts. Targeted additional experiments can be selected from the preserved exhaustive suite when a hypothesis remains unresolved. Reports include evidence_ledger.json with actual statuses, not automatic scientific acceptance.
