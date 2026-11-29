# Focused ENGRAM research campaign

Default master campaign now uses FOCUSED_JOBS.jsonl (1200 explicit entries) with integrated train/freeze/calibrate/development evaluation. The original exhaustive suite is preserved with --suite exhaustive and its own separate ledger. No methods were removed. All 16 scientific hypotheses have traceability, and all 10 implementation blockers remain visible. Method fixtures are batched in groups of 32, with individual records. The focused diagnostic suite uses matched known-regime windows and includes weak-view parity/XOR controls. Diagnostic AUC is distinct from continual clustering metrics.

    python run.py master-campaign --action plan --ledger runs/master_focused
    python run.py master-campaign --action run --ledger runs/master_focused --allow-real --allow-download
    python run.py master-campaign --action report --ledger runs/master_focused

Use --suite exhaustive --ledger runs/master_exhaustive for the original expanded suite. A different suite or code revision needs a separate ledger. Screening uses three paired seeds; real screens are shortened and not full-scale confirmation. Confirmation should follow evidence from the initial screen, not a fixed provisional Cartesian grid. Numerical fixtures and short synthetic runs are not scientific validation. Unselected experiments are retained in MASTER_JOBS.jsonl and the optional typed generator. No automatic test access.
