# LongTable Quant Engine — Agent Context Map

Realized pure-Python daily long-table quant engine under `quant_engine/` (not a skeleton DevKit):
Daily Parquet -> PIT/Alignment (`quant_engine/access/`) -> Fast Kernel -> Dask -> Parquet.
Covers LT-TC01 Barra Residualization, LT-TC02 Rolling/Expanding WLS Ridge, TC04 multi-value, LT-003 Data Access, M4 multi-output/xs helpers, and M5 `alpha check` / `open_context` / `project_panel`.

## 4-Layer Architecture (`docs/ARCHITECTURE_LAYERS.md`)

Imports point from higher to lower layers. Alpha flow (`L1 -> L2 -> L3`) is independent of package layers.

| Layer | Owns | May Import |
|---|---|---|
| 0 · Backbone | `__init__`, `access`, `alignment`, `api`, `catalog`, `owned`, `planner`, `profiling`, `projection`, `records`, `runtime`, `segmented`, `storage`, `temporal`, `utils` | Backbone only |
| 1 · Lifecycle | `lifecycle` (sample selection, refits, candidates, pins, inference order) | Backbone, Lifecycle |
| 2 · Operators | `operators/barra`, `operators/multivalue` | Backbone + own package (no `lifecycle`, no siblings) |
| 2 · Models | `models/ridge` (and future models) | Backbone, Lifecycle + own package (no siblings) |
| 3 · Assembly | `__main__`, `acceptance`, `benchmark`, `book`, `chain`, `cli`, `config`, `eval`, `evidence`, `registry`, `report`, `scale` | All layers |

Guard: `python -m pytest -q tests/test_architecture_layers.py` (new top-level modules must be assigned a layer; `utils/fallback_logging.py` is Layer 0; `access.bench.__main__` and `access.parity.__main__` are Layer 3 entry points).

## CLI Single Entry Point (15 Live Commands, 35 Call Paths)

Run `python -m quant_engine <command> [<action>] -c <yaml> [--dry-run]` (exit `0` ok, `1` failed/parity, `2` invalid config/refusal).
`guide` is read-only. It and `alpha submit`, `alpha promote` and `registry sync` take flags without `-c`. `guide configs` lists 28 runnable YAMLs plus 3 region declarations. YAML jobs validate strictly, print a JSON summary and write `<work_dir>/runs/*.json` (`data/runs/` for fixture `mock` / `access grid`).

| Command | Actions / Flags | Config / Topic |
|---|---|---|
| `guide` | `commands` \| `configs` \| `regions` \| `specs` \| `dictionary` \| `layers` \| `sizing` | read-only JSON index, specs, sizing and dictionary (`--store` or `--registry`, optional `--tag`) |
| `alpha` | `check` \| `run` \| `submit` \| `promote` | `configs/alpha/check_tiny.yaml` for fixtures or `configs/alpha/workspace_tiny.yaml` with `--dataset` and `--alpha-dir`. See [submission gates](examples/README.md) for the flag-only actions |
| `registry` | `sync` | `--backend` one or more region directories and `--registry` the unified JSON file |
| `prod` | `plan [--allow-staged]` \| `daily --date D` \| `backfill [--start D --end D]` | `configs/prod/tiny_jp.yaml` after generating the JP mock dataset |
| `mock` | optional `dataset` | `configs/mock/tiny.yaml` for fixtures or `configs/mock/dataset_tiny.yaml` for a regional base |
| `barra` | `residualize` \| `dump` \| `evaluate` | `configs/barra/*.yaml` |
| `ridge` | `fit` \| `infer` \| `run` | `configs/ridge/*.yaml` |
| `pipeline` | — | `configs/pipeline/*.yaml` (Barra + Ridge L1 -> L2 -> L3) |
| `daily` | `--date YYYY-MM-DD` | `configs/pipeline/*.yaml` (single-day incremental) |
| `backfill` | `--start D --end D` | `configs/pipeline/*.yaml` (`topology=contiguous`) |
| `benchmark` | — | `configs/benchmark/*.yaml` |
| `sweep` | — | `configs/sweep/*.yaml` (Ridge K sweep) |
| `acceptance` | — | `configs/acceptance/*.yaml` (61/61 mandatory IDs) |
| `access` | `grid` \| `workload` | `configs/access/grid*.yaml` \| `workload_*.yaml` (TC-B1..B6) |
| `multivalue` | `prepare` \| `run` \| `daily --date D` \| `latency` | `configs/multivalue/*.yaml` (TC04 analyst EPS) |

Quick compression commands:
- `python -m quant_engine guide commands`
- `python -m quant_engine guide regions`
- `python -m quant_engine guide specs --store data/pipeline/tiny/store/alpha`
- `python -m quant_engine guide dictionary --store data/pipeline/tiny/store/alpha --tag data_source_type=price_volume`
- `python -m quant_engine guide dictionary --registry examples/registry_index.json --tag economic_driver=short_interest`
- `python -m quant_engine guide layers`
- `python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32`
- `python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run`

## Skill & Spec Routing

- **Unified Operations Hub**: `.agents/skills/longtable-ops/SKILL.md` — single entry point for running backfills, daily production, authoring M4 alphas, M5 `project_panel`/modeling, engine maintenance, and CLI lookup. Load only 1–2 matching `references/*.md` sub-spaces.
- **Cross-harness wiring**: `CLAUDE.md` imports `@AGENTS.md`; `.claude/skills` is a relative symlink to `../.agents/skills`.
- **Spec precedence**:
  0. `docs/LT-003_Data_Access_Engine.md` (highest priority for data access & `ctx`)
  1. `docs/LT-002_Temporal_Contract.md` (mandatory temporal & PIT contract)
  2. `docs/ARCHITECTURE_LAYERS.md`, `acceptance/ACCEPTANCE.md`, `configs/lab.json`
  3. `docs/LT-001_Architecture.md`, `docs/LT-TC01_Barra_Residualization.md`, `docs/LT-TC02_Rolling_WLS_Ridge.md`
  4. `docs/archive/references/` (offline historical math contracts only; 1–3 win on conflict)
- **Live GitHub Wiki (supplementary Chinese docs; code + specs 0–3 win on conflict)**: `https://github.com/phantex94/longtable/wiki` — `User-YAML-Configs` (25 YAMLs), `User-CLI-Operations-Map` (13 commands / 24 paths), `Developer-*`, `Researcher-*` (Wiki lags PR #17 fallback logging).

## Non-Negotiable Invariants

- **Client workspace** — [Generate a base and run the JP pair](alphas/README.md). Open the read-only `--dataset` with `load_dataset(path)`. Its relative calendar, partition manifest and typed families bind the clock, ordered Barra model and source tags. Pass the parent `alphas` directory to `--alpha-dir`. Each `<REGION>/<name>.json` inherits the folder region or must match it. Keep the paired Python files trusted and the writable `work_dir` separate.
- **Regional backends** — [Run the JP chain](examples/README.md). Keep one Git checkout per region and a shared `registry_index.json`. Submit trusted modules in dependency order. Keep `owner__name/version` immutable and record external evaluation separately. Use `alpha promote` for `staged → approved → deprecated`. After a metadata-only retag, sync and replay.
- **Production** — Resolve input and output paths relative to the manifest. Pin exact registered versions and declared fields. Only `prod plan` accepts `--allow-staged`. Inspect `<store_root>/<production_id>/prod_state.json` for the resolved Barra modes, field graph and sleeves. Use a new production ID for a shadow run. Commit each level before projecting its fields for the next.
- **Region binding** — `configs/regions/` pairs JP (63), TW (61) and CN (47) with one Barra model and decision clock each. Bind templates with `region` in `alpha check` or `AlphaMeta.bind_region`. Parents, children, named families, runner and Engine must agree. Check ordered factor columns before projection. Use `region_store_root(store, region)` for `store/<region>/alpha` and join fallback events to receipts within that store. Synthetic `DEFAULT` keeps `store/alpha` and positional factors.
- **Alpha identity** — `alpha_id` combines region, group, semantic version and the effective Barra L2 mode. Select `decomp_mode` in `OutputStore.receipt` or `project_panel` when modes coexist. B2/B3 and execution settings do not change the contract. Preserve `specs.jsonl` with `receipts.jsonl`. Each `spec_ref` identifies one immutable contract. Use `OutputStore` to expand windows, follow `parent_refs` and read older inline bindings. Missing or changed contracts fail with `CONTENT_CONFLICT`.
- **PIT triple gate**: Output by `use_day=DI`. `alpha_offset=1`; per raw source `file_day = prev_td(prev_td(DI, 1), di_shift_back_days)`. Calendar, `available_time <= cutoff(DI)`, and committed manifest are three independent gates — never infer PIT from file existence or filenames.
- **Column dictionary** — Preserve `alpha_dictionary.json` beside both ledgers. Declare output names or structured columns. Keep tags from `configs/taxonomy/tags.yaml` out of immutable contracts. Project only declared parent fields and their marks after checking the full footer.
- **Data access**: Every alpha reads through the Data Family registry and `ctx.read` / `ctx.read_multi` / `ctx.align` / `ctx.emit`. No manual path joining, no ad-hoc joins, no silent zero-fill.
- **DAG & fallback**: L2 consumes same `use_day` L1; L3 consumes L2 (no second `alpha_offset`). Missing/uncommitted/late required partition triggers whole-group fallback to previous legal trading day preserving provenance (`requested_di`, `resolved_di`, depth, reason, `model_ref`). Sparse scheduled-no-update sources carry in normally. Training fallback days are `EXCLUDED`. Numerical failure quarantines; compute-side `±inf` sanitizes to `NaN` with receipt diagnostics (`inf_sanitized`).
- **Fallback observability (`quant_engine/utils/fallback_logging.py`)**: each newly committed alpha `FALLBACK` emits one isolated Loguru `WARNING` on stderr and appends one UTF-8 JSON line to `fallback.jsonl` beside `receipts.jsonl` (`<work_dir>/store/alpha/fallback.jsonl` for `pipeline`/`daily`/`backfill`). Replay emits one `FALLBACK reuse count=N` summary on stderr and appends nothing. Diagnose requested-day `trigger` vs carried output (`resolved_di`, `source_file_days`, `model_ref`), joining to `receipts.jsonl` via `commit_seq`. `receipts.jsonl` remains authoritative (crashes/audit write errors leave gaps; replay never reconstructs them); see `quant_engine/README.md` for `jq` recipes.
- **Barra & Ridge**: Barra masks per alpha column, uses positive weights on valid cross-section, computes `G0=Q^T Q`, never hides rank loss with ill-conditioned Gram pseudoinverse. Ridge uses common valid rows, sum-loss, no intercept, `lambda` added once at solve, 5d label, clock gap 6, 512d warmup, quarterly refit; `infer` never reads labels, training weights, or Gram, and requires effective model pin.
- **Parallelism hard lines**: Always keep `tasks == P` (`P <= floor(avail_ram_gb / 2.0)`), `processes=True`, `threads=1` (`OMP/OPENBLAS/MKL/POLARS_MAX_THREADS=1`), and call `release_engine` after every task. Never use cold small shards for long backfills or `1-alpha/task` for daily batches.
- **Parity vs strict release**: Report `parity_ok` (research tolerance) and `bitwise_ok` (strict bitwise) separately. Never treat `allclose` as bitwise. Production strict remains `NOT_APPROVED` until formal release gates close.
- **Hygiene & verification**: Pure Python stack (NumPy/SciPy/Polars/Dask/pyarrow/PyYAML/Loguru via `requirements-dev.txt`, `loguru>=0.7,<0.9`); all params in YAML; docs change with code; never write into unowned non-empty directories (`.quant_engine_owned`); never modify seeds, reference oracles, or acceptance thresholds; never fabricate benchmarks, hashes, or commit local absolute paths / `results/REPORT.md` overwrites.

## Status Vocabulary (`LT-002`)

| Status | Meaning |
|---|---|
| `FRESH` | Computed from legal inputs for this `use_day` (0-row committed snapshot allowed) |
| `FALLBACK` | Missing/late/uncommitted required input or `model_not_ready`; carries previous legal day |
| `UNAVAILABLE` | No legal predecessor exists |
| `QUARANTINED` | Invalid input (duplicate key, raw-partition `±inf`, operator refusal) |
| `EXCLUDED` | Training sample day unusable (immature label, degraded feature) |

## Standard Verification

- Isolated venv setup: `python -m pip install -r requirements-dev.txt` (includes `loguru>=0.7,<0.9`)
- Fast development suite: `python -m pytest -q -m "not slow"`. All tests live under `tests/`, including mock generator and Parquet checks in `tests/core/test_mock_generator.py`.
- Full suite including slow end-to-end and multiprocess tests: `python -m pytest -q` (must pass `test_architecture_layers.py`, `test_cli.py`, `test_docs_cli.py`, `test_agent_ops.py`) and `python -m pytest -q tests/test_cli.py -k timing_fallback`
- `python -m quant_engine acceptance -c configs/acceptance/tiny.yaml` (61/61 mandatory IDs; run in a disposable checkout or restore `results/REPORT.md` if only verifying)
- `python -m pytest -q tests/test_alpha_registry.py tests/test_production.py` covers the submission gates, projected scans, status and shadow runs.
- Every engine CLI literal in `.md` / `.yaml` files is executed with `--dry-run` by `tests/test_docs_cli.py`.
