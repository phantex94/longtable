---
name: longtable-ops
description: Unified Scenario Analyzer and Router for LongTable Quant Engine operations. Use when running backfills or daily production batches, authoring or refactoring M4 alphas, projecting panels or modeling (Barra/Ridge/Tree/MLP), modifying engine layers or running acceptance checks, or looking up CLI commands and YAML configs.
---

# LongTable Operations Hub (`longtable-ops`)

Single unified entry point for all `quant_engine` workflows.
**Do NOT load every reference file.** Extract the intake signals below, apply the sizing formulas, and load **ONLY 1–2 matching sub-spaces** under `references/`.

## 0. Quick Operation Playbooks

| Workflow | Load Sub-Space | Primary Entry / Artifacts |
|---|---|---|
| **Incremental Dump / Daily Update** | [references/daily-production.md](references/daily-production.md) | `daily --date D`, `prod daily --date D`, `barra dump`, `multivalue daily --date D`, `prod_state.json` |
| **Write, Tag & Submit Alpha** | [references/alpha-authoring.md](references/alpha-authoring.md) | `Alpha` + `ReadDecl`, structured `outputs`, `configs/taxonomy/tags.yaml`, `alpha_dictionary.json`, projected L2 `scan_parquet`, `examples/mock_backend_JP/`, `alpha check`, `alpha submit` |
| **Combine Alphas with Ridge** | [references/matrix-projection-and-modeling.md](references/matrix-projection-and-modeling.md) | `ridge fit` / `infer` / `run`, expanding/rolling FIFO Gram, quarterly refit (`calendar_quarter_end`), multi-`lambda` `SeriesSpec`, `ModelPin` |
| **Barra Decomposition** | [references/matrix-projection-and-modeling.md](references/matrix-projection-and-modeling.md) | Stage 0 persisted `DI-2` basis (`precompute_bases`), regional binding (`JP=63`, `TW=61`, `CN=47`), `decomp_mode` (`finite`/`nonzero`/`padding`), `bundle_mask`, `barra residualize` / `dump` / `evaluate` |
| **Long Backfill / AMS Prod** | [references/research-backfill.md](references/research-backfill.md) | `backfill`, `mock dataset`, `dataset.json`, `registry_index.json`, `prod plan` / `daily` / `backfill`, `prod_state.json` |

## 1. Quick Intake Signals (Extract Before Routing)

Capture these 5 signals from the user request (ask only if an omitted signal changes the topology):

1. **Task verb**: backfill / daily production / author alpha / project panel or model / modify engine or accept / inspect CLI or config
2. **Window length `T`**: short (`1–5d`) vs long (`20d`–`300d`–`10y`)
3. **Alpha count `A` & co-reading**: `1` or correlated variants vs `50–500` independent alphas
4. **Per-alpha-day compute `K`**: lightweight (`< 5 ms/alpha-day`) vs heavy (`30–80+ ms/alpha-day`)
5. **Hardware budget**: physical CPU cores and available RAM `R` (GB)

## 2. Global Golden Rules & Sizing Formulas

- **Region** — Check `python -m quant_engine guide regions` for JP (63), TW (61) or CN (47). Bind one template per market with `region` in `alpha check`. Keep the DAG, named families, Barra model and Engine in that market. Use `region_store_root(store, region)` for isolated receipts and warnings. Synthetic `DEFAULT` keeps `store/alpha`.
Compute parameters explicitly — never guess:

- **Worker cap `P`**:
  `P = min(cpu_physical_cores, max(1, floor(avail_ram_gb / 2.0)))`
  (Measured `B5_heavy` worker peak RSS is `1.76 GB`; reserve `2.0 GB`/worker.)
- **Raw ring cache budget**:
  `raw_budget_mb = max(256, ceil(2 * backdays * tickers * daily_fields * 8 / 1e6 * 1.35))`
  (At `N=5000, W=120, C=10`, minimum is `256 MB`; `512–1024 MB` recommended for heterogeneous multi-dataset workloads.)
- **Task granularity**: **`tasks == P`** — never slice finer than the shared context.
- **Process & thread pinning**: `processes=True`, **`threads=1`** in every worker:
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`.
- **Memory hygiene**: always call `release_engine(eng)` after each shard/task to clear rings and break `Engine <-> Planner` cycles.

Dynamic sizing helper (no config file required):

```bash
python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32
python -m quant_engine guide sizing --tickers 5000 --days 1 --backdays 120 --alphas 50 --kernel-ms 80 --ram-gb 32
```

## 3. Scenario Router (Load ONLY 1–2 Sub-Spaces)

| Intent / Signals | Load Sub-Space | Primary Mode / Live Entry | Measured Anchor / Anti-Pattern |
|---|---|---|---|
| Backtest, backfill, history rebuild (`T >= 20d`, `1` or few alphas / correlated variants) | [references/research-backfill.md](references/research-backfill.md) | Scenario 1 Time-Parallel (`topology="contiguous"`, `shards=P`, `block_days=20~30`, `1xK` multi-output) | `TC-B1` `6.73s` / `B3` `7.45s` / `B5_heavy` `17.34s` (`1.76 GB` RSS); avoid cold small shards (`11.25x` halo) |
| Daily update or short window (`T = 1–5d`, `50–500` alphas), or runtime `FALLBACK` / `fallback.jsonl` triage | [references/daily-production.md](references/daily-production.md) | Scenario 2A Alpha-Parallel (`chunks=P`, `read_mode="shared_day"`) if `K >= 5 ms`; Scenario 2B single-process `shared_day` if `K < 5 ms`; `fallback.jsonl` beside `receipts.jsonl` | `2.47s` 1d / `10.55s` 5d vs `11.12s` / `25.40s` `1-alpha/task` (`50x` I/O) |
| Write/refactor Alpha, `ReadDecl`, `with_values`, `xs_*`, `±inf` handling | [references/alpha-authoring.md](references/alpha-authoring.md) | Live M4 Pit-of-Success API (`ctx.read`, `ctx.align`, `ctx.emit(series.with_values(...))`, `inf_sanitized`) | Avoid `ctx.emit_rows` and wasteful `np.concatenate` 3D copies |
| Export `[T, N, C]` / `memmap`, run `alpha check`, `open_context`, Barra, Ridge, Tree/MLP | [references/matrix-projection-and-modeling.md](references/matrix-projection-and-modeling.md) | Live M5 `project_panel(...)`, `alpha check`, `open_context`, Layer 2 Barra/Ridge & `Trainer`/`Predictor` | `project_panel` `110.7 ms` (`300x5000x10`); zero PIT leakage |
| Modify `quant_engine/`, add module/operator/model, touch `fallback_logging.py`, run acceptance | [references/engine-maintenance.md](references/engine-maintenance.md) | 4-layer AST guard, sibling isolation, `fallback_logging.py`, `test_lifecycle.py`, `test_docs_cli.py`, `configs/acceptance/tiny.yaml` | 61/61 mandatory IDs; no upward/sibling imports |
| Unknown command, YAML schema, `--dry-run`, JSON run record, stderr vs stdout, exit codes | [references/cli-context-map.md](references/cli-context-map.md) | 14 live CLI commands (30 paths), `guide`, 30 YAMLs (`configs/prod/jp_tiny.yaml`, `configs/taxonomy/tags.yaml`, 3 regions), `--help` epilogues | Use CLI `--dry-run` before reading large modules |

### Common Cross-Scenario Pairings (Max 2 Files)
- "Write a 120d rolling alpha and backfill 3 years" -> `alpha-authoring.md` + `research-backfill.md`
- "Run `alpha check` then project 10 outputs into a NumPy panel" -> `matrix-projection-and-modeling.md` + `cli-context-map.md`
- "Add a new Layer 2 model and verify acceptance" -> `engine-maintenance.md` + `matrix-projection-and-modeling.md`
- "Optimize a 50-alpha daily job and check flags" -> `daily-production.md` + `cli-context-map.md`

## 4. Fast Context-Compression Loop

Before reading large source files (`config.py`, `benchmark.py`, `workload.py`), query the CLI:

1. `python -m quant_engine guide commands` — live list of all 14 commands (including `prod`, `alpha submit`, `mock dataset`) and example configs.
2. `python -m quant_engine guide configs` — all 30 shipped YAMLs under `configs/` grouped by command.
3. `python -m quant_engine guide layers` — 4-layer dependency rules and sibling isolation.
4. `python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run` — zero-side-effect YAML check (`exit 2` names `<file>: <dotted.field>`).

## 5. Hard Stop Guardrails

Stop and correct course immediately if any of the following is proposed:

- **Never** submit `1-alpha/task` Dask jobs on shared daily data (measured `50x` I/O amplification; `2.24x` slower than single-process).
- **Never** split long rolling backfills into cold small shards (measured `11.25x` halo amplification vs `2.06x` contiguous).
- **Never** bypass the Data Family registry or hand-join Parquet paths / ignore PIT triple gates (`calendar`, `available_time <= cutoff(DI)`, committed manifest).
- **Never** import upward across layers, import `lifecycle` from `operators/`, or cross-import sibling `operators/*` or `models/*`.
- **Never** use `ctx.emit_rows` when `ctx.emit(series.with_values(...))` preserves domain and `__filled`/`__absent` masks.
- **Never** treat `bitwise_equal` / `bitwise_ok` as a cross-machine release gate (`O2` closed: unified equivalence = exact semantic/key/status/mask + numeric tolerance + cross-sectional Pearson `>= 0.999999`; `bitwise_equal` is diagnostic-only; production release stays gated on `D1`).
- **Never** exceed the lean code budget (`<= 300` net `quant_engine/` LOC, `<= 150` net `tests/` LOC per typical PR), build multi-file mini-frameworks, or add speculative crash-recovery suites / legacy dual-format shims / redundant parallel ledgers unless asked.
- **Never** put controlled tags (`configs/taxonomy/tags.yaml`, `alpha_dictionary.json`) into math conflict keys (`specs.json` / `Receipt.key`), copy flat per-day arrays or `origin_inputs` into `receipts.jsonl`, or materialize unrequested L1 columns on L2/L3 `scan_parquet` reads.
- **Never** run full slow suites or 3-minute `acceptance tiny` on ordinary PRs when targeted `pytest -q -m "not slow"` + `test_architecture_layers.py` / `test_docs_cli.py` / `test_agent_ops.py` suffices (reserve full suites for Layer 0 PIT/storage core changes or milestone releases).
- **Never** treat `fallback.jsonl` as visibility authority — `receipts.jsonl` is authoritative; fallback logging uses stdlib `logging` (`quant_engine.fallback`, not Loguru), and replay logs `FALLBACK reuse count=N` without reconstructing missing audit lines.
- **Never** overwrite `results/REPORT.md`, modify seed data / reference oracles / acceptance thresholds, or commit local paths, hostnames, internal IDs, or hashes.

## 6. Authoritative Deep Specs & Supplementary Wiki

Read authoritative specs only when disputes arise (code + specs 0–3 win over Wiki):

0. `docs/LT-003_Data_Access_Engine.md`
1. `docs/LT-002_Temporal_Contract.md`
2. `docs/ARCHITECTURE_LAYERS.md`
3. `quant_engine/README.md` (includes `fallback.jsonl` `jq` query recipes) and `quant_engine/access/README.md`
4. **Live GitHub Wiki (supplementary Chinese docs; lags PR #17 fallback logging)**: `https://github.com/phantex94/longtable/wiki` (`User-YAML-Configs`, `User-CLI-Operations-Map`, `Developer-*`, `Researcher-*`)
