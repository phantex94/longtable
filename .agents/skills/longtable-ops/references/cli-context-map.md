# Sub-Space 6: CLI Context-Compression Map (13 Live Commands)

Use the CLI itself as the cheapest, always-current source of schema and routing truth — avoid reading large Python modules (`config.py`, `benchmark.py`, `workload.py`) to guess flags.

## 1. Zero-Cost Context-Compression Commands

```bash
python -m quant_engine guide commands
python -m quant_engine guide configs
python -m quant_engine guide layers
python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32
python -m quant_engine guide sizing --tickers 5000 --days 1 --backdays 120 --alphas 50 --kernel-ms 80 --ram-gb 32
```

`guide` is read-only, requires no `-c` YAML, writes no run record, and exits `0` (`2` on invalid sizing args).
Every command supports `--help` (with concise agent epilogue) and `--dry-run` (validates YAML/args with zero side effects).

## 2. Complete Live CLI Index (13 Top-Level Commands)

| Command | Actions / Key Flags | `configs/` Directory | Purpose |
|---|---|---|---|
| `guide` | `commands` \| `configs` \| `layers` \| `sizing` | none (read-only) | Compact JSON index of commands, configs, layers, and SOP sizing |
| `alpha` | `check` | `configs/alpha/` | M5 PIT ledger, 3-path parity, quality diagnostics, `raw_budget_mb` |
| `mock` | — | `configs/mock/` | Generate listed mock fixtures via `mock/generate.py` |
| `barra` | `residualize` \| `dump` \| `evaluate` | `configs/barra/` | LT-TC01 Barra case (store / Parquet dump / B0..B4 eval) |
| `ridge` | `fit` \| `infer` \| `run` | `configs/ridge/` | LT-TC02 Rolling/Expanding WLS Ridge |
| `pipeline` | — | `configs/pipeline/` | Combined chain: Barra + Ridge L1 -> L2 -> L3 |
| `daily` | `--date YYYY-MM-DD` | `configs/pipeline/` | Single-day incremental update + stage ledger |
| `backfill` | `--start D --end D` | `configs/pipeline/` | Contiguous date-range backfill (`run.topology=contiguous`) |
| `benchmark` | — | `configs/benchmark/` | Daily-update latency and Dask scaling benchmark |
| `sweep` | — | `configs/sweep/` | Ridge `K` sweep: single-process vs Dask threads/processes |
| `acceptance` | — | `configs/acceptance/` | Mandatory `acceptance/test_matrix.csv` items (61/61 on tiny) |
| `access` | `grid` \| `workload` | `configs/access/` | LT-003 A13 scale grid (`grid`) and TC-B1..B6 workload (`workload`) |
| `multivalue` | `prepare` \| `run` \| `daily --date D` \| `latency` | `configs/multivalue/` | TC04 analyst EPS multi-value case |

## 3. Config Map (`configs/<case>/<profile>.yaml`)

| Folder | Profiles | Command |
|---|---|---|
| `configs/acceptance/` | `tiny`, `dev`, `realistic` | `acceptance` |
| `configs/access/` | `grid_smoke`, `grid`, `workload_tiny`, `workload_realistic` | `access grid` / `access workload` |
| `configs/alpha/` | `check_tiny` | `alpha check` |
| `configs/barra/` | `tiny`, `dev`, `realistic` | `barra residualize\|dump\|evaluate` |
| `configs/benchmark/` | `tiny`, `dev`, `realistic` | `benchmark` |
| `configs/mock/` | `tiny` | `mock` |
| `configs/multivalue/` | `tiny`, `dev`, `realistic` | `multivalue prepare\|run\|daily\|latency` |
| `configs/pipeline/` | `tiny`, `dev` | `pipeline`, `daily`, `backfill` |
| `configs/ridge/` | `tiny`, `dev`, `realistic` | `ridge fit\|infer\|run` |
| `configs/sweep/` | `tiny`, `realistic` | `sweep` |

## 4. Run Records & Exit Codes

- **Stdout**: JSON summary including key verdicts (`all_pass`, `parity_ok`, `numeric_tolerance_pass`, `status_counts`, `stages_ms`) and `"run_record": "<work_dir>/runs/<cmd>-<ts>-pid<pid>.json"`.
- **Run record**: stores full `argv`, `started`, `finished`, `config_file`, raw `config_text` YAML, and `summary`.
- **Exit codes**:
  - `0`: success (all checks/parity passed; or `--dry-run` valid)
  - `1`: run failed, acceptance row failed, parity/numeric check failed, or grid timeout/failure
  - `2`: invalid YAML config (`<file>: <dotted.field>`), invalid request, or unowned directory refusal (`NotOwned`)

## 5. Safe Validation Examples

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml --dry-run
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```
