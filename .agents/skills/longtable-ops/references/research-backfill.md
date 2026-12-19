# Sub-Space 1: Research Backfill (Scenario 1 — Time-Parallel)

Use for historical backtests, backfills, and rebuilds with **long windows** (`T = 20d–300d–10y`) and **1 or few alphas** (or correlated variants sharing the same Data Families).

## Recommended Preset

| Parameter | Value / Formula | Reason |
|---|---|---|
| Topology | `topology="contiguous"` | One contiguous date span per worker; warms `RollingDailyPanel` once per shard |
| Shards / Tasks | `shards = P` (`tasks == P`) | `P = min(cpu_physical_cores, max(1, floor(avail_ram_gb / 2.0)))` |
| Block preload | `block_days = 20~30` | Balanced Polars `scan_parquet` preload chunks without spiking RSS |
| Read mode | `read_mode="shared_day"` | Single fused scan + shared PIT day axis across all groups of the DI |
| Execution | `processes=True`, `threads=1` | Pin `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `POLARS_MAX_THREADS=1` |
| Raw budget | `raw_budget_mb >= max(256, ceil(2 * W * N * C * 8 / 1e6 * 1.35))` | Holds two rolling windows plus mask/raw headroom (`512–1024 MB` for heterogeneous sets) |
| Cleanup | `release_engine(eng)` | Drops rings/panels and breaks `Engine <-> Planner` reference cycles between shards |

## Multi-Output Consolidation (`1xK`)

When backfilling `K` correlated alpha variants (`1x10..1x20`) that read the same Data Families, consolidate them into **one multi-output `Alpha`** using `ctx.emit(series.with_values(out, fields=self.meta.outputs))` instead of running `K` separate backfills.
This keeps scan opens, layout checks, and gather maps at `1x` cost while outputting all `K` columns in a single partition write.

## Measured Baseline (M5 on `N=5,000, W=120, 300d, 5 heterogeneous datasets`)

| Arm | Measured Wall Time | Notes |
|---|---|---|
| `TC-B1` (1x1 rolling, contiguous) | `6.73s` | Contiguous halo `2.06x` (vs cold small shards `11.25x`) |
| `TC-B3` (multi-output `1xK`, channel views) | `7.45s` | Minimal incremental cost over single-output `TC-B1` |
| `TC-B5_heavy` (compute-heavy 5-dataset rolling) | `17.34s` | Worker peak RSS `1.76 GB` -> reserve `2.0 GB`/worker |

## Commands

Size the job first, then validate and run:

```bash
python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32
python -m quant_engine backfill -c configs/pipeline/tiny.yaml --start 2020-01-02 --end 2020-01-09 --dry-run
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```

For full realistic benchmark runs (`TC-B1..B6`), use `configs/access/workload_realistic.yaml` only on hardware with sufficient RAM/disk (`raw_budget_mb: 1024`, `workers: 4`).
For backfill `FALLBACK` triage, inspect `<work_dir>/store/alpha/fallback.jsonl` beside `receipts.jsonl` (see [daily-production.md](daily-production.md) and `quant_engine/README.md`).

## Anti-Patterns (Prohibited)

- **Cold small shards** (e.g., 10-day shards across many tasks): triggers **`11.25x` halo amplification** because every shard re-pays the full `W`-day lookback warmup before producing useful days.
- **Splitting correlated variants into `K` separate backfills**: multiplies Parquet scans, alignment maps, and receipts by `K`.
- **Unpinned BLAS/Polars threads inside Dask processes**: causes CPU oversubscription and degrades wall time.
- **Omitting `release_engine(eng)`**: retains `DataAccess` rings and `Engine <-> Planner` cycles inside worker processes, causing RSS creep across arms/shards.
- **Ignoring `parity_ok` vs `bitwise_ok`**: contiguous sharded runs must verify semantic + mask exactness separately from strict bitwise equality.

## Supplementary Wiki (Researcher Path)

Human-oriented Chinese deep dives (code + specs remain authoritative): `https://github.com/phantex94/longtable/wiki` (`Researcher-Dask-Scheduling`, `Researcher-TC-B1-B6-Benchmarks`).
