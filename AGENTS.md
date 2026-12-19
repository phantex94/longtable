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

Guard: `python -m pytest -q tests/test_architecture_layers.py` (new top-level modules must be assigned a layer).

## CLI Single Entry Point (13 Live Commands)

Run `python -m quant_engine <command> [<action>] -c <yaml> [--dry-run]` (exit `0` ok, `1` failed/parity, `2` invalid config/refusal).
`guide` is read-only and needs no `-c`. Every other command validates YAML strictly and writes `<work_dir>/runs/*.json`.

| Command | Actions / Flags | Config / Topic |
|---|---|---|
| `guide` | `commands` \| `configs` \| `layers` \| `sizing` | read-only JSON index & SOP sizing (`--ram-gb`, `--days`, `--alphas`, ...) |
| `alpha` | `check` | `configs/alpha/check_tiny.yaml` (PIT, parity, quality, cache budget) |
| `mock` | — | `configs/mock/tiny.yaml` |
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
- `python -m quant_engine guide layers`
- `python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32`
- `python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run`

## Skill & Spec Routing

- **Unified Operations Hub**: `.agents/skills/longtable-ops/SKILL.md` — single entry point for running backfills, daily production, authoring M4 alphas, M5 `project_panel`/modeling, engine maintenance, and CLI lookup. Load only 1–2 matching `references/*.md` sub-spaces.
- **Cross-harness wiring**: `CLAUDE.md` imports `@AGENTS.md`; `.claude/skills` is a relative symlink to `../.agents/skills`.
- **Spec precedence**:
  0. `docs/LT-003_Data_Access_Engine.md` (highest priority for data access & `ctx`)
  1. `docs/LT-002_Temporal_Contract.md` (mandatory temporal & PIT contract)
  2. `docs/ARCHITECTURE_LAYERS.md`, `IMPLEMENTATION_PLAN.md`, `acceptance/ACCEPTANCE.md`, `config/lab.json`
  3. `docs/LT-001_Architecture.md`, `docs/LT-TC01_Barra_Residualization.md`, `docs/LT-TC02_Rolling_WLS_Ridge.md`
  4. `references/` (offline historical math contracts only; 1–3 win on conflict)

## Non-Negotiable Invariants

- **PIT triple gate**: Output by `use_day=DI`. `alpha_offset=1`; per raw source `file_day = prev_td(prev_td(DI, 1), di_shift_back_days)`. Calendar, `available_time <= cutoff(DI)`, and committed manifest are three independent gates — never infer PIT from file existence or filenames.
- **Data access**: Every alpha reads through the Data Family registry and `ctx.read` / `ctx.read_multi` / `ctx.align` / `ctx.emit`. No manual path joining, no ad-hoc joins, no silent zero-fill.
- **DAG & fallback**: L2 consumes same `use_day` L1; L3 consumes L2 (no second `alpha_offset`). Missing/uncommitted/late required partition triggers whole-group fallback to previous legal trading day preserving provenance (`requested_di`, `resolved_di`, depth, reason, `model_ref`). Sparse scheduled-no-update sources carry in normally. Training fallback days are `EXCLUDED`. Numerical failure quarantines; compute-side `±inf` sanitizes to `NaN` with receipt diagnostics (`inf_sanitized`).
- **Barra & Ridge**: Barra masks per alpha column, uses positive weights on valid cross-section, computes `G0=Q^T Q`, never hides rank loss with ill-conditioned Gram pseudoinverse. Ridge uses common valid rows, sum-loss, no intercept, `lambda` added once at solve, 5d label, clock gap 6, 512d warmup, quarterly refit; `infer` never reads labels, training weights, or Gram, and requires effective model pin.
- **Parallelism hard lines**: Always keep `tasks == P` (`P <= floor(avail_ram_gb / 2.0)`), `processes=True`, `threads=1` (`OMP/OPENBLAS/MKL/POLARS_MAX_THREADS=1`), and call `release_engine` after every task. Never use cold small shards for long backfills or `1-alpha/task` for daily batches.
- **Parity vs strict release**: Report `parity_ok` (research tolerance) and `bitwise_ok` (strict bitwise) separately. Never treat `allclose` as bitwise. Production strict remains `NOT_APPROVED` until formal release gates close.
- **Hygiene & verification**: Pure Python stack (NumPy/SciPy/Polars/Dask/pyarrow/PyYAML); all params in YAML; docs change with code; never write into unowned non-empty directories (`.quant_engine_owned`); never modify seeds, reference oracles, or acceptance thresholds; never fabricate benchmarks, hashes, or commit local absolute paths / `results/REPORT.md` overwrites.

## Status Vocabulary (`LT-002`)

| Status | Meaning |
|---|---|
| `FRESH` | Computed from legal inputs for this `use_day` (0-row committed snapshot allowed) |
| `FALLBACK` | Missing/late/uncommitted required input or `model_not_ready`; carries previous legal day |
| `UNAVAILABLE` | No legal predecessor exists |
| `QUARANTINED` | Invalid input (duplicate key, raw-partition `±inf`, operator refusal) |
| `EXCLUDED` | Training sample day unusable (immature label, degraded feature) |

## Standard Verification

- `python -m pytest -q` (must pass `test_architecture_layers.py`, `test_cli.py`, `test_docs_cli.py`, `test_agent_ops.py`)
- `python -m quant_engine acceptance -c configs/acceptance/tiny.yaml` (61/61 mandatory IDs; restore `results/REPORT.md` if only verifying)
- Every engine CLI literal in `.md` / `.yaml` files is executed with `--dry-run` by `tests/test_docs_cli.py`.
