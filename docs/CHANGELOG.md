# Changelog of design / plan documents

Edits here never change the business contract, acceptance thresholds or reference/; each line gives the reason.

## 2026-12-17 — LTQE-2 (S2 Barra)
- IMPLEMENTATION_PLAN.md §3: added an implementation note (where the Barra code lives, pure-Python dependency rule,
  YAML configs, acceptance command). Reason: frank's instructions of 2026-12-17 (pure Python; every parameter from
  YAML; docs match code). No contract, threshold or reference change.
- quant_engine/README.md: `AlphaSpec.anchor` may be a tuple (union axis) and `Engine.stage_ms` records per-day
  stage timings. Reason: the Barra basis needs the full risk axis while output keeps alpha ids; paired stage timings.

## 2026-12-17 — LTQE-3 (S3 Ridge)
- AGENTS.md: new section 实现约束 (pure Python; one CLI + YAML parameters; docs change with code). Reason: frank's
  instructions of 2026-12-17 govern every later implementation. No contract, threshold or reference change.
- docs/LT-TC02 §5.1: added how the listed assets map to the store's artifact kinds (fit-attempt commit marker,
  receipt `model_ref`). Reason: the schema is now implemented; readers need the real names.
- docs/LT-TC02 §10: replaced the planned `mock.generate_daily` / `benchmark_ridge.py` commands with the implemented
  ones and marked the lab/ tree as a draft. Reason: the old commands never existed.
- IMPLEMENTATION_PLAN.md §4: implementation note (module, YAML configs, acceptance command, evidence folder).
- quant_engine/README.md: operator provenance → receipt `model_ref`, `Reason.MODEL_NOT_READY` runtime fallback,
  incremental receipts index, oldest-first fallback chains, `--case ridge`. Reason: core changes made for S3.

## 2026-12-18 — LTQE-6 (LT-003 Data Access Engine)
- docs/LT-003_Data_Access_Engine.md: added the offline copy of frank's LT-003 page (v0.2). Reason: LT-003 is the
  new top-priority design for data access (frank); the DevKit must work without Notion.
- AGENTS.md: reading-order item 0 says LT-003 ranks above the other DevKit documents and that alphas read through
  Data Families and ctx. Reason: frank's priority rule of 2026-12-18. No contract, threshold or reference change.
- README.md, mock/README.md, IMPLEMENTATION_PLAN.md §4b, quant_engine/README.md, quant_engine/barra/README.md,
  quant_engine/ridge/README.md: describe the access layer (configs/families, alphas/, mock/tc03.py, ctx reads of
  Barra and Ridge, `--case access`). Reason: code changed in the same commit (frank's docs-with-code rule).
- acceptance/test_matrix.csv: added the Access rows A01..A13 and LT003-S5 (TC03 as registered in LT-003 §9).
  Reason: TC03 is new acceptance scope; no existing row, threshold or reference changed.
- quant_engine/README.md: sparse as-of windows that start before the calendar are history_window_incomplete.
  Reason: the access layer reads sparse windows of several rows; the core planner checked only the latest day.
- quant_engine/access/README.md, quant_engine/ridge/README.md, configs/ridge/*.yaml: review fixes — daily
  runner shared scan, exact event keys, re-align from observations, fill marks across commits, declared parent
  fields, window-wide anchors, Ridge `inputs.sample_policy` / `feature_fill`, evidence-judged acceptance rows,
  `mock/tc03.py --example`. Reason: reviewer findings of 2026-12-18; no business contract or threshold changed.
- quant_engine/access/README.md, quant_engine/ridge/README.md: second review — tolerant day prefetch,
  `<output>__absent` marks, re-align of computed series, one Ridge root per sample spec, parity pass rule.
  Reason: reviewer findings of 2026-12-18; no contract, threshold or reference change.
- quant_engine/access/README.md: per-field structural absence masks. Reason: third review (2026-12-18).
- quant_engine/access/README.md: per-cell absence in arithmetic and `series.field(name)`. Reason: fourth review
  (2026-12-18); no contract, threshold or reference change.

## 2026-12-18 — LTQE-4 (S4 combined chain, CLI, benchmarks)
- docs/LT-001 §技术选型 and the kernel notes: "Numba/Rust/C++" → pure Python (NumPy/SciPy + BLAS; Numba only when
  measured to help). Reason: frank's pure-Python rule (AGENTS.md 实现约束). Architecture and contracts unchanged.
- docs/LT-TC01 本地交付: the planned `lab/` tree and `generate_mock.py` / `benchmark_barra.py` commands (never built)
  replaced by the implemented modules and CLI commands. Reason: docs must state the delivered state.
- docs/LT-TC02 §10: `benchmark_ridge.py` → `quant_engine/ridge/bench.py`; example commands now use the CLI
  (`ridge fit|infer|run`, `pipeline`). Reason: the CLI exists.
- AGENTS.md 实现约束: the CLI line names the delivered entry point instead of the owning task. README.md: new
  section 引擎 CLI. IMPLEMENTATION_PLAN.md §5: implementation note. quant_engine/README.md, barra/ridge READMEs:
  CLI, S4 modules, stage ledger, read cache, acceptance flow. No contract, threshold or reference change.
- quant_engine/README.md: `sweep` command, `--out` scope, large-profile B / R suites (sampled oracle checks).
  configs/barra/realistic.yaml gets `days: 300` (frank's brief) and `reference_every`; configs/ridge/realistic.yaml
  `reference_sample`. Reason: frank's acceptance check of 2026-12-18 (K sweep, B / R items at large scale, `--out`).
  No contract, threshold or reference change.
- README.md, quant_engine/README.md: ownership guard (`.quant_engine_owned`), matrix-derived mandatory counts (removed
  hardcoded "40"), separate research tolerance (`parity_ok`) vs strict same-path bitwise (`bitwise_ok`) release gates,
  CLI exit-code normalization, rebased `--out` / `results:` paths and fresh evidence isolation. Reason: LTQE-7 final
  review findings #1, #16-#19, #21, #23. No business contract, threshold or reference change.

## 2026-12-18 — LTQE-9 (Barra review criticals #11-#14, #20)
- quant_engine/barra/README.md: document pre-publication raw exposure certification and lost-direction quarantine (#11),
  pre-coverage rejection of visible negative weights (#12), content-checked fixture reuse with sibling snapshot
  allocation (#13), identity-filtered `barra dump` with `(use_day, instrument_id)` uniqueness enforcement (#14), and
  B0 branching before basis construction (#20). Reason: LTQE-7 final review findings; no business contract, threshold or
  reference change.

## 2026-12-19 — LTQE-8 (Core, Ridge and Data Access)
- Updated the engine and Ridge READMEs for LTQE-7 #2–#9, #12 (Ridge) and #22. Documented row visibility,
  immutable receipt compatibility, empty and unsafe fits, range fallback, ID alignment and timestamp decoding.
  The migration comparison now distinguishes new binding metadata from the original receipt schema.
  The reference implementations and acceptance thresholds are unchanged.

## 2026-12-19 — LTQE-11 (Storage, Ring Retention & Block Preloading Performance)
- Updated `quant_engine/README.md`, `quant_engine/access/README.md`, `quant_engine/barra/README.md` and
  `quant_engine/ridge/README.md` for O(1) incremental `receipts.jsonl` indexing (tail-only crash recovery,
  multi-writer O(1)-appended disposable `.receipts.idx` offset cache, single-lock `commit_batch` with one
  log `fsync`), bounded `Planner` predecessor lookup and `Ring` / day-axis retention, Parquet metadata
  chunk/byte accounting on block scans, and Polars `scan_parquet` calendar-month / YAML-configured
  `block_days` preloading with day-by-day PIT stepping.
  Reason: LTQE-7 Major #2 & #3 and GitHub issue #1; no business contract, acceptance threshold or reference changed.

## 2026-12-19 — LTQE-12 (package boundaries)

- Added [the layer guide](ARCHITECTURE_LAYERS.md) and updated the READMEs to show where to add
  a model without duplicating the timing, exclusion and pin rules. Shared helpers now live in
  `utils/`, training and inference in `lifecycle/`, implementations in `operators/` and `models/`,
  and case harnesses in `eval/`. The Alpha clock, numerical policies and acceptance gates are unchanged.
- Review follow-up for LTQE-12 documents the committed L1 requirement on partial runs, checks
  fit-only families before inference and explains how the guard resolves literal dynamic imports.
- The AST guard now distinguishes the two dynamic import signatures. Relative `__import__`
  calls can specify a different package in their globals dictionary, including through importlib aliases.

## 2026-12-19 — LTQE-20 (M4 multi-output emit, xs helpers & compute-side inf->NaN)
- Updated `quant_engine/access/README.md` and `alphas/README.md` with `AlignedSeries.with_values()`,
  `last()`, `observed()`, `xs_demean`/`xs_rank`/`xs_zscore`, native multi-field `ctx.emit(series)`,
  compute-side `±inf -> NaN` sanitization with per-column receipt diagnostics, and column-named raw-input
  refusal evidence. Upstream raw-input `±inf` quarantine, PIT contracts, and acceptance thresholds are unchanged.

## 2026-12-19 — LTQE-21 (M5)
- Registered post-compute projection in Layer 0 so research consumers can read committed
  outputs without importing evaluation code. The live context also uses the backbone.
- Documented the Layer 3 alpha check, diagnostic denominators and working-set estimate in
  quant_engine/README.md. The check reuses the Engine and keeps its three runs isolated.

## 2026-12-20 — repository cleanup (docs)
- Removed obsolete delivery files (`MANIFEST.sha256`, `START_ASTRA.md`, `QA_REPORT.md`,
  `IMPLEMENTATION_PLAN.md`) and the internal `docs/intent/` YAMLs. Moved the historical math contracts
  from `references/` to `docs/archive/references/`, so only `reference/oracles.py` keeps that name.
- Updated LT-003 status, TC01 / TC02 module paths and CLI examples, the open-items summary in
  `results/DECISIONS.md`, and the sub-directory READMEs for the `operators/`, `models/`, `lifecycle/` and
  `eval/` layout. Reason: stale paths and prose; no business contract, threshold or reference changed.
