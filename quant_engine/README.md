# quant_engine — temporal / PIT / fallback / IO core (S0 + S1)

The shared core that Barra (LTQE-2), Ridge (LTQE-3) and the Dask/benchmark stage
build on. Import only from `quant_engine.api`; that interface is frozen. Pure Python (NumPy, SciPy, Polars, Dask,
pyarrow; Numba only where measured to help); no compiled extensions. Run parameters of the cases come from
YAML (`configs/<case>/*.yaml`); the Ridge case lives in `quant_engine/ridge/` (see its README).

## Flow for one output group and one use_day (DI)

```python
from quant_engine.api import *

catalog  = Catalog(fixture_root, FamilyRegistry.load("config/families"))   # quant_engine.access
calendar = Calendar.from_json(fixture_root / "calendar.json")
engine   = Engine(catalog, calendar, Dag((l1, l2, l3)), OutputStore(out_root))

plan    = engine.planner.resolve("l1", di)                 # effective plan; resolve_day() = manifest-level only
block   = load_aligned_day(plan, l1, catalog)              # PIT reads + exact gather map
result  = run_operator(block, l1.operator, dict(l1.params))
receipt = engine.run("l1", di)                             # validate_and_commit (or carry / unavailable)
receipts = run_use_day(engine, di)                         # all groups, L1 -> L2 -> L3
```

| Name | Role |
|---|---|
| `Calendar` | declared sessions, `prev_td`/`next_td`, `cutoff(DI)` = DI 08:30 in the calendar timezone |
| `DatasetRegistry`, `Catalog` | source specs (shift is *additional* to alpha_offset), manifest, PIT version choice, integrity preflight; `access.FamilyRegistry` (one JSON per Data Family) is the drop-in registry every case uses, the legacy `config/datasets.json` stays for the seed generator and the core probe tests |
| `Operator.context`, `Engine(access=)` | an operator with `context` (an `access.AlphaMeta`) gets an LT-003 `ctx` instead of an `AlignedBlock`; the engine holds one `DataAccess` (rings) per run / shard / worker — see `quant_engine/access/README.md` |
| `Dag`, `Planner`, `resolve_day`, `resolve_window` | per-day decision before the day's output is written; memoised. A day FRESH by manifest is confirmed by its committed receipt or one cached computation (quarantine, runtime parent degradation), so every run order decides the same |
| `resolve_training_day` | label/weight of a `sample_data_day` as known at a fit cutoff; `feature_plans` (every required L1 at use_day next_td(t), from `Engine.planner`, required) — any non-FRESH → `EXCLUDED`; absent label keeps its reason (`label_not_mature` only if not yet available) |
| `load_aligned_day`, `gather_map`, `gather` | dense float64 block `[W, N, C]` per source on one sorted id axis (`AlphaSpec.anchor`: one source, or a tuple → union of their ids); `-1` = absent → NaN |
| `run_operator` | kernel slot: `Operator(name, version, fn(block, params) -> (ids, values[N, outputs][, provenance]))`; `provenance["model_ref"]` becomes the receipt's `model_ref` (a fallback keeps the carried day's model) |
| `Engine.run`, `validate_and_commit`, `OutputStore` | stage → verify → single-writer commit; receipts.jsonl is the only visibility; `Engine.stage_ms` records load / kernel / commit wall ms per day |
| `OutputStore.put_artifact` | commit non-LongTable artifacts (daily stats, candidate models, pins) by readable key; `receipts()` parses only the lines appended since the last call and `receipt()` is a key lookup |
| `frames_identical` | exact content comparison (float bits, one canonical NaN) for bitwise parity |

## Time rules (LT-002)
- L1: `data_day = prev_td(DI, 1)`; per source `file_day = prev_td(data_day, di_shift_back_days)`.
- A version is usable only if committed, `available_time <= cutoff(DI)` and complete (footer row count = manifest);
  among those the latest `(available_time, revision_id)` wins. Rows whose own `available_time` is later are dropped.
- L2 reads L1, L3 reads L2, at the same use_day, `alpha_offset = 0`, no raw sources (the `Dag` refuses anything else).
- Sparse sources (`grain: sparse_event`) are an as-of carry-in up to their shifted file day; a missing or not-yet-known event never triggers a fallback, a known but corrupt one does. An as-of window of `lookback_sessions` rows that starts before the calendar is `history_window_incomplete`.

## Status vocabulary
| Status | Meaning | Rows |
|---|---|---|
| `FRESH` | computed from this DI's legal inputs | kernel output (may be 0 rows for a committed empty snapshot) |
| `FALLBACK` | a required latest/window partition or parent was not legal, or the operator refused with `model_not_ready` (pinned model pending); whole group carries the previous legal day | resolved day's rows under the requested use_day; `resolved_di`, `fallback_depth`, `fallback_reason`, `origin_data_day` |
| `UNAVAILABLE` | no legal predecessor (previous day UNAVAILABLE or QUARANTINED; `diagnostics.note` says which) | none |
| `QUARANTINED` | invalid input (duplicate keys, inf, operator refusal) | none; evidence in `diagnostics` |
| `EXCLUDED` | training sample day not usable (label not mature, feature degraded) | — |

Every receipt carries `release_gate: ["max_fallback_depth_unset"]` while `max_fallback_depth` is null (decision D1).

## How B and C plug in
- Barra/Ridge kernels are `Operator`s; numeric refusals raise `Refusal(Reason.INVALID_INPUT, ...)` → `QUARANTINED`;
  `Refusal(Reason.MODEL_NOT_READY)` (no effective model pin) → whole-group fallback like a degraded parent.
- Long fallback chains are resolved oldest-first (`Planner._warm_chain`), so recursion depth does not grow
  with the number of consecutive degraded days.
- Ridge daily contributions use `resolve_training_day(...).contribution_key` (day + label/weight revisions) as the
  artifact key; `put_artifact` makes retries no-ops and keeps superseded versions.
- Full / incremental / restart / shuffled runs share this one path; T-12 checks their parity.
- A store holds one snapshot label per frozen manifest (`Catalog(snapshot=...)`, default: fixture folder name);
  a committed receipt is reused only with the same operator version, otherwise `CONTENT_CONFLICT`.

## Data Access (LTQE-6)
`quant_engine/access/` — see its README: Data Family registry, dated symbol master, fused projected scan with
measured bytes, Raw / Layout / Map / Block rings, `ctx.read` / `ctx.align` / `ctx.emit`, base `Alpha` class +
JSON metadata (`alphas/`). Barra and Ridge read through it; `load_aligned_day` remains for the core probe
operators of the T tests. `python -m quant_engine.acceptance --case access --profile tiny`.

## Ridge (LTQE-3)
`quant_engine/ridge/` — see its README: L1 passthrough, daily J_t, expanding/rolling fits with candidate + pin,
L2 infer and L3 mean, YAML-driven pipeline functions (`configs/ridge/*.yaml`),
`python -m quant_engine.acceptance --profile tiny|dev --case ridge`.

## Barra (LTQE-2)
`quant_engine/barra/` — see its README: Barra L1 operator (paths B0..B3), B4 Dask date blocks, YAML-driven
pipeline functions (`configs/barra/*.yaml`), `python -m quant_engine.acceptance --profile tiny|dev --case barra`.

## Acceptance
`python -m quant_engine.acceptance --profile tiny` runs `pytest tests checks` and writes `results/core/`
(`correctness.csv`, `run_manifest.json`, `test_log.txt`, `parity.json`, `source_plan_sample.json`,
`fallback_receipt_sample.json`). Exit 0 = all core rows PASS, 1 = a failure, 2 = refused (unsupported profile).
`--case ridge --profile tiny|dev` runs the Ridge case instead (`quant_engine/ridge/README.md`) and writes
`results/ridge/<profile>/`.
