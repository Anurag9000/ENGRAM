Default: [ultra-focused campaign](ULTRA_README.md). Focused and exhaustive modes remain available.

**Default changed:** see [FOCUSED_README.md](FOCUSED_README.md). The remainder of this document describes the optional exhaustive campaign; pass `--suite exhaustive` consistently and use a separate ledger.

# Master ENGRAM research campaign

The tracked MASTER_JOBS.jsonl contains 10747 explicit outer jobs, generated against all 76 existing JSON configs, with paired screening seeds 42/43/44 and provisional confirmatory seeds 101–105. MASTER_SCOPE.json records counts. It includes training, frozen calibration/inference, historical reconstruction, sample/window/particle/detector runs, fixed-K/offline controls, structure and resource ablations, auxiliary training/inference, and existing search runners. Offline controls use bounded subsamples, not full-dataset results. Auxiliary training uses independent synthetic matrices, not claimed real pretrained-model training.

Run from repository root:

    python run.py master-campaign --action plan --ledger runs/master_campaign
    python run.py master-campaign --action run --ledger runs/master_campaign --max-jobs 10
    python run.py master-campaign --action run --ledger runs/master_campaign --allow-real --allow-download
    python run.py master-campaign --action status --ledger runs/master_campaign

Planning adds typed single-view candidates and all 1–4-view combinations from the finite existing statistics grammar, a full registry inventory and rejection log. Use --static-only consistently with a separate ledger to omit that expansion. This is not all mathematically possible recursive compositions. Runtime domain incompatibilities and missing resources fail with logs; unfinished integration is represented by blocked rows. Nested search jobs have their own child outputs and are not counted as individual inner jobs in the outer total. Existing broad sweep configurations are kept as separate search jobs, not assumed scientifically independent of overlapping explicit jobs.

Use --stage to isolate a phase and --retry to retry failed or interrupted jobs in new directories. A stale writer.lock after a killed process must be manually removed only after verifying no executor is active. No multi-writer or distributed scheduler is claimed. A code change requires a new ledger. Use --device cpu or --device cuda:0 to override where supported. CORe50 requires locally provisioned files. Real-data jobs are disabled until --allow-real, downloads until --allow-download.

Confirmatory and final-test rows require explicit job IDs in a separately reviewed JSON approval file with a job_ids array, passed via --approvals along with --allow-real. Approve the training, calibration and development rows for selected confirmatory runs after screening; approve lock and final evaluation rows only after selection is frozen. Provisional confirmatory grid is not a claim that these candidates are winners. Official test is never used for promotion. The original expanded mixture, new independent holdout, full architecture/operator fidelity and unsupported composition work are explicit blocked items.

Raw artifacts and per-attempt logs are under the runtime ledger; they are not tracked in Git. job_ledger.csv and progress.json reflect actual execution, not fabricated results. Each command writes its own outputs; report aggregates development metrics only. Training jobs already evaluate internally; separate calibration/development jobs intentionally test frozen inference independently. No large jobs have been launched merely by committing this plan.

The expanded ledger also includes dataset preparation/extraction, bounded real DINO source and parameter geometry screens, per-auxiliary-encoder observable/fusion comparisons, and independent synthetic confirmatory candidates. Every typed training candidate receives separate frozen inference jobs. Registry fixture jobs are generated only for compatible numerical contracts; registry_ledger.csv identifies IDs without a supported fixture, not an implementation failure. Numeric fixture status does not certify method fidelity.

    python run.py master-campaign --action report --ledger runs/master_campaign
    python run.py master-campaign --action report --ledger runs/master_campaign --include-final-results

The report indexes completed sample, offline, latent, temporal, detector, neural and search results, emits protocol-specific metric records and matched paired development contrasts, and keeps locked final results in a separate file. A retry of a failed or interrupted train attempts checkpoint continuation if a unique incomplete checkpoint is present. New attempts retain their own logs. Confirmatory synthetic jobs require approved IDs but no real-data flag.

The final expansion adds a finite recursive algebra grammar over four equal-width pointwise views, and an aligned trailing-window grammar across four projected sample matrices, explicit columns, discrete matrices and covariance representations. Directional arguments are preserved. Window inference remains a separate task. Matched configured stream variants and real bounded offline comparators plus full-stream fixed-K oracle controls are included. Planning checks configured constructor/type/signature contracts and optional dependencies without loading real assets, writes rejected/unavailable states, and links registry IDs to concrete job examples. A successful preflight is not execution or fidelity certification; dependency-blocked descendants remain pending until their parents complete. The finite grammar and parameter grids are scope choices, not a count of all mathematically possible compositions.
