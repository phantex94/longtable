# Sub-Space 6: CLI Context-Compression Map (14 Live Commands, 30 Call Paths)

`guide configs` includes job profiles and region declarations. Shared settings and seed metadata live in `configs/lab.json` and `configs/datasets.json`, with Data Families under `configs/families/`.

Use the CLI itself as the cheapest, always-current source of schema and routing truth — avoid reading large Python modules (`config.py`, `benchmark.py`, `workload.py`) to guess flags.

## 1. Zero-Cost Context-Compression Commands

```bash
python -m quant_engine guide commands
python -m quant_engine guide configs
python -m quant_engine guide regions
python -m quant_engine guide layers
python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32
python -m quant_engine guide sizing --tickers 5000 --days 1 --backdays 120 --alphas 50 --kernel-ms 80 --ram-gb 32
```

`guide` is read-only, requires no `-c` YAML, writes no run record, and exits `0` (`2` on invalid sizing args).
Every command supports `--help` (with concise agent epilogue) and `--dry-run` (validates YAML/args with zero side effects).

## 2. Complete Live CLI Index (14 Top-Level Commands)

| Command | Actions / Key Flags | `configs/` Directory | Purpose |
|---|---|---|---|
| `guide` | `commands` \| `configs` \| `regions` \| `layers` \| `sizing` | none (read-only) | Compact JSON index of commands, configs, regions, layers and SOP sizing |
| `alpha` | `check` \| `submit` | `configs/alpha/` | M5 PIT ledger, 3-path parity, quality diagnostics, `raw_budget_mb` \| AMS backend submission & `registry_index.json` sync |
| `mock` | `[dataset]` | `configs/mock/` | Generate listed mock fixtures (`-c`) \| regional `dataset.json` + DI-2 `barra/basis` (`mock dataset`) |
| `prod` | `plan` \| `daily --date D` \| `backfill [--start D --end D]` | `configs/prod/` | AMS manifest validation against `registry_index.json`, `prod_state.json`, L1 -> L2 -> L3 execution |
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

## 3. Config Map (30 YAMLs: 26 Job Profiles, 3 Region Declarations, 1 Taxonomy)

Set a top-level `region: JP` in the alpha check YAML to bind the target and upstream templates. Use `--dry-run` to detect region conflicts. Check `region`, `model_id`, `factor_count` and each column's `active_pct`, `zero_pct` and `finite_pct` in `alpha_check.json`.

`configs/access/` hosts two distinct config families: `access grid` (no `case:` field) and `access workload` (`case: access_workload`).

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
| `configs/prod/` | `jp_tiny` | `prod plan\|daily\|backfill` |
| `configs/regions/` | `JP`, `TW`, `CN` | `guide regions` reads these declarations without `-c` |
| `configs/ridge/` | `tiny`, `dev`, `realistic` | `ridge fit\|infer\|run` |
| `configs/sweep/` | `tiny`, `realistic` | `sweep` |
| `configs/taxonomy/` | `tags` | controlled 4-facet tag taxonomy for `alpha_dictionary.json` |

## 4. Stdout, Stderr, Audit Logs, Run Records & Exit Codes

- **Stdout**: JSON summary including key verdicts (`all_pass`, `parity_ok`, `numeric_tolerance_pass`, `status_counts`, `stages_ms`) and `"run_record": "<work_dir>/runs/<cmd>-<ts>-pid<pid>.json"` (`data/runs/` for `mock` and `access grid`).
- **Stderr & fallback audit log (`quant_engine/utils/fallback_logging.py`)**: each newly committed alpha `FALLBACK` writes one isolated stdlib `logging` `WARNING` (`quant_engine.fallback`) to stderr and appends one UTF-8 JSON line to `fallback.jsonl` beside `receipts.jsonl` (`<work_dir>/store/alpha/fallback.jsonl` for `pipeline`/`daily`/`backfill`). Replay writes one `FALLBACK reuse count=N` summary (`INFO` on stderr) and appends nothing. `receipts.jsonl` remains authoritative; join via `commit_seq`. See `quant_engine/README.md` for `jq` recipes.
- **Run record**: stores full `argv`, `started`, `finished`, `config_file`, raw `config_text` YAML, and `summary`.
- **Exit codes**:
  - `0`: success (all checks/parity passed; or `--dry-run` valid)
  - `1`: run failed, acceptance row failed, parity/numeric check failed, or grid timeout/failure
  - `2`: invalid YAML config (`<file>: <dotted.field>`), invalid request, or unowned directory refusal (`NotOwned`)

## 5. Supplementary Wiki (User Path)

Published Chinese manuals (code + `guide` remain authoritative; Wiki lags PR #17 fallback logging and AMS `prod` / `tags.yaml`):
- `https://github.com/phantex94/longtable/wiki/User-YAML-Configs` — historical snapshot of 25 YAMLs across 11 config families
- `https://github.com/phantex94/longtable/wiki/User-CLI-Operations-Map` — historical snapshot of 13 commands / 24 call paths
- `https://github.com/phantex94/longtable/wiki/User-Operations-and-Troubleshooting` — single-case demos and troubleshooting

## 6. Safe Validation Examples

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine prod plan -c configs/prod/jp_tiny.yaml --dry-run
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml --dry-run
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```
