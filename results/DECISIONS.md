# Decisions, assumptions and open items

Shared log: LTQE-1 (core) writes the first entries; LTQE-2 / LTQE-3 / D append below.

## LTQE-1 — S0 + S1 core (2026-12-17)

| # | Topic | Decision | Status |
|---|---|---|---|
| D1 | `max_fallback_depth` is null in config/lab.json | No cap enforced; every receipt carries `release_gate: ["max_fallback_depth_unset"]`, so no output is release-approved until a business number is set | decided by frank; number still OPEN |
| D2 | T-09 / T-10 / T-14 scope | Core variant must PASS here; `model` / `gram` variants stay NOT_RUN, owner LTQE-3 | decided by frank |
| D3 | pyarrow | Network installs are blocked in this session; the uv cache holds pyarrow 26.0.0 for cp313 only as an unpacked archive, so it was repacked as a local wheel in the task temp folder and installed offline (26.0.0, satisfies `>=14`; requirements-dev resolves 26.0.1, not cached). Core uses Polars only. Version recorded in results/core/run_manifest.json | decided by frank; done |
| P2 | Full snapshot whose manifest time is legal but some rows carry a later `available_time` | Late rows are dropped and counted (`late_rows_dropped`); the partition stays ready | provisional, approved |
| P3 | Revision seen by later windows | As-of the current DI cutoff (r1 once known) for new outputs; committed outputs are never rewritten | provisional, approved |
| P4 | Fallback target itself QUARANTINED / not FRESH | Requested day is UNAVAILABLE with note `fallback_target_not_fresh`; a quarantined value is never carried | provisional, approved |
| P5 | Sparse source event missing after its expected availability | Still an as-of carry-in, no schedule-based fallback in S1. A known but corrupt event does cause a fallback (`corrupt_partition`); the carry-in reads up to the source's shifted file day | provisional, approved |
| P6 | Intent `task` placeholder | Written as `LTQE-1-s1-temporal-core` | decided by frank |
| P7 | results/ ownership | A creates results/DECISIONS.md and owns results/core/; B, C, D append here | approved |
| P8 | `.gitignore` edit makes its line in MANIFEST.sha256 stale | Not regenerated (seed file; no-hash rule); flagged only | approved |
| P9 | Python / venv | `.venv` in the worktree (gitignored), Python 3.13.18 via uv, installed offline from the uv cache | approved |
| P10 | Repo check | `pyproject.toml` makes `python -m pytest` run tests/ + checks/; it must be run with `.venv/bin/python` (system python3 is 3.15 without numpy) | approved |
| P11 | Corrupt partition | Detected in preflight (footer unreadable or row count differs from manifest) → `corrupt_partition`, handled like a missing partition (fallback), not quarantine | assumption |
| P12 | Parent quarantined at runtime | Child falls back with `parent_degraded` exactly like a planned parent degradation: the chain continues (depth + 1) through earlier fallbacks; UNAVAILABLE only if there is no legal predecessor | assumption |
| P13 | Training day whose L1 feature day is not FRESH (fallback, unavailable or quarantined) | `EXCLUDED` / `feature_degraded`; every required L1 is checked, the list is mandatory; the calendar slot stays, no row is reused | follows lab.json `training_fallback_policy` |
| P14 | Snapshot label and idempotency | The snapshot label defaults to the fixture folder name and must be unique per frozen manifest within one store; a committed receipt is reused only with the same operator version (else `content_conflict`) | assumption |
| P15 | Engine cache | A day computed to confirm its status is kept in memory until committed; fine at tiny/dev, to be bounded before realistic scale (D) | open for D |
| P16 | Effective vs manifest-level plans | `resolve_day` / a bare `Planner` give manifest-level plans; only `Engine.planner` confirms FRESH days by content (quarantine, runtime parent degradation) and marks plans `effective`. `resolve_training_day` refuses non-effective feature plans | assumption |
| P17 | Label absent at fit cutoff | `label_not_mature` only when a committed label exists but is not yet available; missing/corrupt keep their own reason so a fit can refuse on a data fault | assumption |
| P18 | Receipt lookup cost | `OutputStore.receipt()` re-reads receipts.jsonl on every call; fine at tiny, to be indexed before realistic scale (D) | open for D |

## LTQE-2 — S2 Barra residualization (2026-12-17)

| # | Topic | Decision | Status |
|---|---|---|---|
| B1 | Language / dependencies | Pure Python: NumPy, SciPy, Polars, Dask, pyarrow, mpmath (80-digit route), PyYAML (configs). No Rust, C/C++ or Cython extensions; Numba only for a hot loop where a measurement shows it helps (none used) | decided by frank |
| B2 | Parameters | Every run parameter comes from one YAML file (`configs/barra/{tiny,dev}.yaml`) validated by `quant_engine.barra.config.load_config`; pipeline functions take that config object. No CLI framework here: LTQE-4 owns `quant_engine/cli.py`; the acceptance `--case barra` stays | decided by frank |
| B3 | Core edit: union axis | `AlphaSpec.anchor` may be a tuple → axis = union of those sources' ids (each still refused on duplicate ids). Needed because the basis uses the full risk axis while the output keeps alpha ids. T-01…T-14 still PASS | approved core change (task rule) |
| B4 | Core edit: stage timings | `Engine.stage_ms` records load / kernel / commit wall ms; no behaviour change. T-01…T-14 still PASS | approved core change (task rule) |
| B5 | Numerical failure scope | A column that no route can certify quarantines the whole output group (fail closed, group semantics, LT-002); the receipt lists the columns and reasons. Reason code reuses `invalid_input` with `numeric` evidence (no new core reason) | provisional |
| B6 | Certificates | A-posteriori forward bound from Q_Iᵀr recomputed directly, a certified sigma_min floor and a sqrt(n)·eps rounding model; publish at ≤ 0.1 × budget (1e-8 weighted and raw). Not the interval-arithmetic certificate of the 12-04 contract; documented as research-grade | provisional |
| B7 | Rank band | Float64 settles a rank only if no sigma ratio is in [rcond/100, 1e-4); otherwise 80-digit SVD of the stored matrix within the MVP cap (size ≤ 13000, cols ≤ 16), else QUARANTINE. At dev (1000×30) the `near_threshold` basis exceeds the cap → all 60 days QUARANTINED (`basis_rank_unsettled`), reported, not hidden | provisional |
| B8 | Gram route gate | Normal equations only if certified lambda_min ≥ 1e-8 · lambda_max (sigma ratio ≥ 1e-4); never a Gram pseudo-inverse | provisional |
| B9 | Output rows | Output rows = ids in the alpha file; ids outside the legal risk axis (no exposure/weight, w = 0) are NaN; empty committed alpha snapshot = FRESH with 0 rows | assumption |
| B10 | Basis persistence | The basis is built once per (use_day, exposure version, weight version, axis, policy) and held in process; not persisted as an artifact (one alpha group in S2). D may persist it if several groups share a day | open for D |
| B11 | B3 vs B2 speed | At dev (N=1000, p=30, 8 masks, 95 %) B3 dense GEMM is not faster than B2 compact groups (final run: P50 660 vs 635 ms per 60 days, sequential, 1 BLAS thread; B1 1035, B0 1682; B4 8 workers × 1-day shards 198); default path for the Engine is B3 for coverage routing, measured trade-off reported, not tuned | measured |
| B12 | Bitwise | B3 sequential vs incremental, restart and Dask (1/4/8 workers, 1/20/60 day shards) is bitwise equal on this Mac backend with 1 BLAS thread; paths B0/B1/B2 vs B3 agree to ≤ 2e-14 abs, not bitwise. Strict production approval is not given (O2) | measured |
| B13 | Error tables | `errors_summary.csv` (per variant × path × route) is committed for every profile; the per-column `errors.csv` is committed only when ≤ 20 000 rows (tiny); the dev detail (≈160 k rows, 36 MB) is rebuilt in the gitignored work_dir | decided (large-file rule) |
| B14 | Raw SX_I reference on near-threshold data | Rank contracts differ (Q_I vs raw SX_I threshold); raw-WLS agreement is gated only where ranks agree, rank agreement is reported per column | follows ACCEPTANCE §A |
| B15 | Tiny positive weights | The raw certificate divides by min sqrt(w_I); one row with w ≈ 1e-22 makes e = r / s uncertifiable and quarantines the whole group (fail closed). Computing e = y − Xβ on such rows is a possible later route; not done in S2 | provisional, found in review |
| B16 | Cache identity and bounds (review fix) | Basis identity now includes the input snapshot label and the exact (repr) policy label; a cached basis is reused only if axis ids, exposures and weights are equal in content, else `content_conflict`. Bases ≤ 8, factors ≤ 256 per process | fixed with regression tests |
| B17 | Route record persistence (review fix) | `run_days` commits per-column routes as a `barra_route` artifact (put_artifact, idempotent); the numeric gate in run_manifest counts mask mismatches and raw-WLS misses where ranks agree | fixed with regression tests |

## LTQE-3 — S3 Rolling / Expanding WLS Ridge (2026-12-17)

| # | Topic | Decision | Status |
|---|---|---|---|
| R1 | Language and libraries | Pure Python: NumPy, SciPy, Polars, Dask, pyarrow (+ PyYAML for configs). No Rust, C/C++ or Cython extensions; Numba only for hot loops where measured to help (none used: J_t is one BLAS GEMM per day) | decided by frank |
| R2 | Parameters | Every ridge run parameter comes from one YAML (`configs/ridge/tiny.yaml`, `dev.yaml`) validated by `quant_engine.ridge.load_config`; pipeline entry points are plain functions taking that object. The user CLI is LTQE-4's (`quant_engine/cli.py`); the acceptance case keeps its `--case ridge` flag. A test keeps the YAML profiles equal to `config/lab.json` | decided by frank |
| R3 | Fit blocked by a data fault | A window day whose label/weight is missing, not yet available, corrupt, or whose J_t is refused (negative weight, inf) blocks the fit: no candidate, attempt recorded BLOCKED with reasons, retried at each following DI until the next anchor. Days whose L1 feature day is not FRESH are EXCLUDED (slot kept, not blocking). A label/weight fault outranks feature exclusion (the training resolver checks label first): tiny timing blocks the anchor 2020-01-13 fit for two DIs on sample day 2020-01-08, whose features fell back anyway | provisional |
| R4 | Infer while a refit is pending | From the anchor until the fit completes, the L2 group falls back (`model_not_ready`, previous legal L2 carried with its model id) instead of serving the older pin; before the first anchor it is UNAVAILABLE | provisional |
| R5 | Pin effective day | A fit for anchor a that completes at DI x (fit cutoff = cutoff(x)) pins its model from use_day x; `actual_publish_time` = cutoff(x) (simulated clock, no wall time) | provisional |
| R6 | Rolling window shorter than L at the start | No rolling fit until L sessions of history exist since T0 (attempt BLOCKED `history_window_incomplete`); the window is never shortened | provisional |
| R7 | L3 operator | L3 = declared equal-weight mean of the L2 series (expanding, rolling) at the same use_day; NaN if any input is NaN. A trained L3 would need L2 history longer than the tiny/dev fixtures | provisional |
| R8 | L1 operator | L1 = passthrough of the declared raw columns (`ridge/raw/pv` alpha_000..split-1, `ridge/raw/alt` the rest) through the core PIT path | provisional |
| R9 | Contribution identity | Key = sample day + label revision + weight revision, grouped under a readable feature-spec id (profile, k, split, first..last feature); the full feature order, label/weight datasets and mask policy are stored with every J_t and checked on each cache read. Limitation: rows of one revision with row-level `available_time` after an earlier fit cutoff would give a different J_t under the same key; the mock never does this | assumption |
| R10 | Canonical reduction | Fits always solve the canonical S (days ascending within a calendar month, months ascending; month packs only when their key list matches); the incremental enter/leave S is checked against it (atol 1e-8, rtol 1e-10). This is why full / incremental / restart / Dask shards are bitwise equal on this machine; still no strict production approval (O2) | decided |
| R11 | Infer tolerance | atol = rtol = 1e-9 vs oracle features × reference β, reported as provisional (O1) | per O1 |
| R12 | Core change: receipts index | `OutputStore.receipts()` parses only newly appended lines and `receipt()` is a dict lookup; dev scale was quadratic (closes P18 for the store side) | done, T-01..T-14 green |
| R13 | Core change: operator provenance and `MODEL_NOT_READY` | An operator may return `(ids, values, provenance)`; `provenance["model_ref"]` is written to the receipt (fallbacks carry the resolved day's model id). `Reason.MODEL_NOT_READY` from an operator is a runtime whole-group fallback like `PARENT_DEGRADED` | done, T-01..T-14 green |
| R14 | Core change: long fallback chains | `Planner.fallback` resolves unmemoised predecessors oldest-first; 512 warm-up days of `model_not_ready` exceeded Python's recursion limit at dev. Cost: a fresh engine whose first day falls back walks back to the calendar start (or the first memoised day), confirming each earlier day from its receipt or by computing it. Measured at dev: a 20-day L2/L3 block from use-day 520 with no earlier L2 committed took 1.05 s (57 kernel runs, the block's own); the same block inside warm-up 0.26 s. Also applies to Barra shards; bounding the walk at the first committed receipt is open for D | done, T-01..T-14 green; cost open for D |
| R15 | Dask | Thread and process schedulers (`dask.compute`), workers 1/4/8; `distributed.LocalCluster` also starts on this Mac but is not needed for these sizes | decided |
| R16 | Scale | Tiny and dev only; realistic/full_scale (3000 × 100 × 2520) belong to stage D (O3) | per roadmap |
