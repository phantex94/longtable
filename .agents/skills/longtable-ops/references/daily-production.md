# Sub-Space 2: Daily Production (Scenario 2 — Alpha-Parallel vs Single-Process)

Use for daily incremental updates or short windows (`T = 1–5d`) across **many independent alphas** (`A = 50–500`).

## Routing Decision: Heavy vs Light

| Sub-Scenario | Condition | Recommended Execution | Read Mode |
|---|---|---|---|
| **2A · Heavy Daily** | `K >= 5 ms/alpha-day` (e.g. `30–80+ ms/alpha-day`) and `A >= 2` | **Alpha-Parallel**: group co-reading alphas first, then `run_groups_dask(client, factory, groups, days, chunks=P, read_mode="shared_day")` | `shared_day` |
| **2B · Light Daily** | `K < 5 ms/alpha-day` (or tiny/single-alpha short run) | **Single-Process**: `run_groups(eng, groups, day, read_mode="shared_day")` | `shared_day` |

## Shared Rules

- **Worker cap**: `P = min(cpu_physical_cores, max(1, floor(avail_ram_gb / 2.0)))`.
- **Chunk granularity**: **`tasks == P`** (`chunks=P` via `partition_groups(groups, P)` in `quant_engine/utils/execution.py`).
- **Thread pinning**: `processes=True` with `threads=1` (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`).
- **Memory hygiene**: `run_groups_dask` automatically calls `release_engine(eng)` in each worker task's `finally` block.
- **PIT & batch commit**: `run_groups` runs `eng.prepare_day(day)` once, stages all groups, and commits via `eng.store.commit_batch(staged_items)` (single log `fsync` per batch).

## Measured Baseline (`TC-B6`, 50 heavy alphas, `N=5,000, W=120`)

| Execution Strategy | 1-Day Wall Time | 5-Day Wall Time | Notes |
|---|---|---|---|
| **Alpha-Parallel (`chunks=P`, `shared_day`)** | **`2.47s`** | **`10.55s`** | Optimal: coarse `P` tasks, shared day scan per chunk |
| **`1-alpha/task` anti-pattern** | **`11.12s`** | **`25.40s`** | **`50x` I/O amplification**; slower than single-process (`2.24x`) and far slower than chunked `P` |

## Python API (`quant_engine/utils/execution.py`)

```python
from quant_engine.utils.execution import run_groups, run_groups_dask

# Scenario 2A: heavy daily/short-window batch (tasks == P)
summary = run_groups_dask(
    client,
    engine_factory,       # picklable factory() or factory(chunk)
    groups,
    days,                 # single date or short sequence of dates
    chunks=P,
    read_mode="shared_day",
)

# Scenario 2B: lightweight single-process day update
summary = run_groups(eng, groups, day, read_mode="shared_day")
```

## Incremental Dump & Daily Production Recipes

Use these CLI entries for single-day updates, AMS production runs, and Parquet exports (all validated with `--dry-run`):

```bash
# Combined Barra + Ridge chain single-day incremental update
python -m quant_engine daily -c configs/pipeline/tiny.yaml --date 2020-01-10 --dry-run

# AMS regional production: validate manifest against registry_index.json, update prod_state.json, run L1 -> L2 -> L3
python -m quant_engine prod plan -c configs/prod/jp_tiny.yaml --dry-run
python -m quant_engine prod daily -c configs/prod/jp_tiny.yaml --date 2020-01-06 --dry-run

# Incremental Barra store export (requested output_group, snapshot, operator_version; checks key uniqueness)
python -m quant_engine barra dump -c configs/barra/tiny.yaml --dry-run

# TC04 analyst EPS multi-value single-day incremental update
python -m quant_engine multivalue daily -c configs/multivalue/tiny.yaml --date 2020-01-10 --dry-run
```

- **`prod_state.json`**: written atomically to `<work_dir>/prod_state.json` on every `prod plan|daily|backfill` call; records `region`, `manifest`, `registry_index`, `store`, resolved `alphas`, `status`, `last_action`, `last_days`, and `status_counts`.
- **Store isolation**: AMS production writes into `region_store_root(<work_dir>/store, region)` (`store/<region>/alpha`), so receipts and `fallback.jsonl` never mix across markets.

## CLI Commands

```bash
python -m quant_engine guide sizing --tickers 5000 --days 1 --backdays 120 --alphas 50 --kernel-ms 80 --ram-gb 32
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```

## Fallback Observability & Triage

Each newly committed alpha `FALLBACK` emits one isolated stdlib `logging` `WARNING` on the committing process's stderr (`quant_engine.fallback`, `quant_engine/utils/fallback_logging.py`) and appends one UTF-8 JSON line to `fallback.jsonl` beside `receipts.jsonl` (`<work_dir>/store/alpha/fallback.jsonl` for `pipeline`/`daily`/`backfill`). CLI stdout stays JSON. Replay/reuse emits one `FALLBACK reuse count=N` summary (`INFO` on stderr) and appends nothing; planning and ordinary sparse carry-in are silent.

```bash
events="$work_dir/store/alpha/fallback.jsonl"
jq -c 'select(.requested_di == "2020-01-09") | [.output_group,.fallback_reason,.resolved_di]' "$events"
jq -c 'select(.output_group == "l1_pv") | [.requested_di,.trigger,.source_file_days]' "$events"
```

- **Separate cause vs carried output**: `trigger` describes the **requested day's** failed sources (`dataset`, `file_days`, `failed_file_day` when known, `reason`), non-`FRESH` `parents`, or pending `model` (`model_not_ready`); direct store writes without a plan have `trigger: null`. `resolved_di`, `origin_data_day`, `source_file_days`, `source_snapshots`, `model_ref`, and `parents` describe the **carried** output.
- **Authoritative join**: match `commit_seq` (or `(output_group, requested_di, snapshot)`) to `receipts.jsonl` in the same store. Only `receipts.jsonl` establishes visibility — crashes or audit write errors (logged to stderr) can leave gaps, and replay never reconstructs missing events.
- **More recipes & check**: see `quant_engine/README.md` ("Inspect a fallback") and run `python -m pytest -q tests/test_cli.py -k timing_fallback`.

## Anti-Patterns (Prohibited)

- **`1-alpha/task` Dask submission**: destroys `shared_day` scan fusion and `RollingDailyPanel` reuse (`50x` I/O amplification; `11.12s` vs `2.47s` for 1d, `25.40s` vs `10.55s` for 5d).
- **Spawning a Dask process pool for lightweight (`< 5 ms/alpha-day`) daily jobs**: worker startup, scheduling, and serialization overhead dominate actual compute.
- **Unconsolidated co-reading variants**: merge alphas that read the exact same Data Families into multi-output groups *before* partitioning into `P` chunks.
- **Cross-day warm-ring assumptions on fresh daily cron processes**: a fresh process still shares I/O *within* the DI via `shared_day`, but cross-day ring reuse requires a long-lived worker or contiguous date span.

## Supplementary Wiki

Chinese walkthroughs (code + specs remain authoritative; Wiki lags PR #17 fallback logging): `https://github.com/phantex94/longtable/wiki` (`User-Operations-and-Troubleshooting`, `Researcher-Dask-Scheduling`).
