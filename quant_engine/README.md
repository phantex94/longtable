# quant_engine — LongTable engine: core, Barra, Ridge, combined chain, one CLI

The [four-layer architecture](../docs/ARCHITECTURE_LAYERS.md) separates the PIT and data access
backbone from the [training lifecycle](lifecycle/), [Barra](operators/barra/README.md),
[multivalue operators](operators/multivalue/README.md), [Ridge](models/ridge/README.md)
and the CLI and evaluation code. Import core interfaces from `quant_engine.api`.
The engine uses Python, NumPy, SciPy, Polars, Dask, pyarrow, PyYAML and Loguru.

## CLI entry point

```bash
python -m quant_engine <command> [<action>] -c <yaml> [--date D | --start D --end D] [--dry-run]
```

The [root README](../README.md) lists all 15 commands. `python -m quant_engine guide commands`
prints the live index from [registry.py](registry.py) and `guide configs` lists the shipped YAMLs.
YAML files are validated on load (unknown, missing or mistyped fields name the file and the dotted field; exit 2).
Every YAML job prints a JSON summary and writes a run record (argv, YAML text, summary) under the config's work
folder (`<work_dir>/runs/`, `data/runs/`). `--dry-run` validates only. Profiles: `configs/*/{tiny,dev}.yaml`
(+ `realistic` where run). Exit 1 means a run or gate failed (also for `benchmark`, `sweep`, `barra evaluate`
and `access grid`). `tests/test_docs_cli.py` checks every command shown in the docs and config comments.

## Submissions and production

Follow the [runnable regional example](../examples/README.md) for the on-disk layout,
operator gates and shadow runs. `alpha submit`, `alpha promote` and `registry sync`
take flags without `-c`. The registry uses `REGION/owner__name@version` for the
source version. `prod plan` resolves it to the engine identity, including the
effective Barra L2 mode. `guide dictionary` accepts either `--registry` for submissions
or `--store` for committed outputs.

Production jobs resolve paths relative to their manifest. The regional writer lives at
`<store_root>/<production_id>/store/<REGION>/alpha/`. Each level reads the previous
level's committed same-day partitions through the projected store API. Preserve the
production state, dictionary, ledgers, Parquet and any fallback audit together.
The runner passes `execution.raw_budget_mb` to `Engine` for every reader it creates,
including fresh readers in independent mode. The plan and the engine build the same
bindings, so each resolved `spec_ref` can be checked directly against `specs.jsonl`.

## Regional binding

`python -m quant_engine guide regions` validates and lists the [region registry](../configs/regions/)
without a run record. The three declarations also appear under `regions` in `guide configs`.
They describe markets. Supply a job YAML to `-c`.

| Region | Decision zone | Example model | Ordered factors |
|---|---|---|---:|
| JP | Asia/Tokyo | BARRA_JPE4 | 63 |
| TW | Asia/Taipei | BARRA_TWE | 61 |
| CN | Asia/Shanghai | BARRA_CNE | 47 |

The names are illustrative. Match the ordered list to the actual exposure feed before use.
`calendar` and `symbol_master` are fixture-relative. The sessions come from the calendar,
and `cutoff_time` is local to the declared IANA time zone. Keep one Engine and one output
store per region. `region_store_root(work_dir / "store", "JP")` yields `store/JP/alpha/`
under the work directory, with a separate writer lock and receipt sequence. Omit the region
for the synthetic `DEFAULT` profiles and the original `store/alpha/` layout.
See [Barra regional execution](operators/barra/README.md#regional-execution) for Stage 0 and L2.

## Inspect alpha identities and receipts

`python -m quant_engine guide specs` explains the format. After running the tiny pipeline,
inspect its contracts without opening a writer or creating a run record.

```bash
python -m quant_engine guide specs --store data/pipeline/tiny/store/alpha
```

Pass the directory containing `receipts.jsonl`. The command lists complete records in
`specs.jsonl`, including any unused contracts from interrupted writes. A legacy-only
store can have zero entries. Inspect daily outputs through `OutputStore`.

| Information | Where to look |
|---|---|
| Logical identity | `AlphaSpec.alpha_id` and `Receipt.alpha_id` combine region, group, semantic version and the effective Barra L2 mode, for example `JP/signal_neutral@1:nonzero`. Group names and the `DEFAULT` root stay unchanged. |
| Static contract | `specs.jsonl` stores ordered reads, outputs, parameters, fallback policy, regional model and parent spec references once. Join on `spec_ref`, for example `JP/signal_neutral@1:nonzero:rev1`. A semantic change under that identity raises `CONTENT_CONFLICT`. The writer never silently advances the revision. |
| Daily provenance | `receipts.jsonl` records the requested and resolved days, status, snapshot, cutoff, model pin, diagnostics and input provenance. A complete line establishes visibility. `commit_seq` is local to this directory. |
| Execution | `DayReport.path`, the Barra route artifact and run records identify the execution path. Switching between B2 and B3 or changing workers, topology, block size, read mode or raw cache budget leaves the contract unchanged. |

For short reads, the receipt keeps the date and snapshot lists. For longer reads,
`windows` holds each dataset's `first`, `last`, `count`, `default_rev` and `overrides`.
The default calendar pattern is weekdays. A null override omits a holiday and a
revision string adds a session or changes its revision. `daily` includes weekends,
`events` lists the event dates explicitly, and `lookbacks` restores shorter reads of
the same family. Opaque snapshots retain their exact order in a literal record.
These patterns encode the dates already selected by the PIT planner. Replay checks
the original calendar, cutoff and visible manifest versions.

For L2/L3, `parent_refs` records the parent group, use day, status and commit sequence.
A carry links to the computed origin and retains the requested day's parent statuses.
A parent calculated only in memory has a null sequence and carries compact input
windows when needed. The reader restores `source_file_days`, `source_snapshots` and
`diagnostics["binding"]` including `origin_inputs`. It also reads historical inline
bindings and full lists in the same log without rewriting them.

```python
from pathlib import Path
from quant_engine.api import OutputStore

store = OutputStore(Path("data/pipeline/tiny/store/alpha"))
first = store.receipts("alpha")[0]
print(first.alpha_id, first.spec_ref, first.source_file_days)
```

Back up both ledgers, `alpha_dictionary.json` and the referenced Parquet files together. Under the writer
lock, new specs are synced before any referring receipt. A restart ignores an
unterminated tail and reuses identical durable specs. Missing or inconsistent spec
and parent references fail closed. `.receipts.idx` is a disposable offset cache.
To roll back to a reader that only understands inline bindings, use the pre-upgrade
store or a separate output root.

Measure actual UTF-8 line sizes with `python -m pytest -q -s tests/barra/test_receipt_bytes.py`.
The test uses three 200-session reads, a revision and a persisted Barra basis. Each
daily L1 and L2 line must be more than 90% smaller than its expanded equivalent.

## Find fields by tag

Run the tiny pipeline first, then query the alpha directory for that region. Both queries
read one snapshot without opening a writer, scanning Parquet or creating a run record.

```bash
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml
python -m quant_engine guide dictionary --store data/pipeline/tiny/store/alpha
python -m quant_engine guide dictionary --store data/pipeline/tiny/store/alpha --tag data_source_type=price_volume
```

| Index in `alpha_dictionary.json` | Meaning |
|---|---|
| `groups[alpha_id]` | Producer, level, region, spec revision, layout and ordered columns. Each column records its declared type, meaning, unit, nullability and whether any partition contains marks. |
| `fields[alpha_id + "." + column]` | Group, field name, dtype, level, effective tags and direct parent field IDs. |
| `by_tag["facet:value"]` | Sorted group and field IDs. Pass `--tag facet=value` for the matching entries and their incident edges. |
| `field_lineage` | Each edge points from a parent field to a child field. New specs record the same edges. Older contracts supply the declared reads for reconstruction. |

`first_day` and `last_day` bound the committed `use_day` partitions, including carries and empty
snapshots. They stay null for ancestors computed only in memory and groups without a partition.
The layout describes the directory pattern. Use the receipt to locate a specific commit.

The writer replaces the dictionary atomically after syncing receipts. Its `commit_seq` tracks
the last indexed receipt. After an interrupted update or on an older store, the next alpha
commit or verified replay catches up from the ledger and Parquet footers. To update descriptions
or tags, replay a committed day with the revised [declarations](access/README.md#declare-output-columns).
That refreshes descendant tags without changing specs, receipts or Parquet. Retain the declarations
to restore mutable metadata if the dictionary is lost. A read-only query never repairs a store.

## Check an alpha and inspect its output

For a regional [base dataset](access/README.md#base-datasets), follow the
[external workspace example](../alphas/README.md). Both `alpha check` and `alpha run` accept
`--dataset` and `--alpha-dir` with an `alpha_workspace` YAML. The commands below use a standalone fixture.

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml
```

The [example](../configs/alpha/check_tiny.yaml) builds a synthetic fixture on first use.
To use an existing fixture, set `fixture` to its directory with `calendar.json`, `families/` and
the partition manifest. Supply an inclusive `start` and `end` and optionally a `snapshot`.
Use an importable `module`, `class` and inline `meta` as shown, or set `alpha` to the JSON path
of a trusted Alpha with a sibling Python file. Supply parent definitions in the `upstream`
list for L2/L3. Paths are relative to the repository root unless absolute.

Add `region: JP` at the top level of the example YAML to bind the same class and metadata
to Japan. The setting also applies to upstream templates. A conflicting explicit region on
an alpha, parent or Data Family fails validation. Families without a region remain shareable.
For interactive work use `load_alpha(path, region="JP")` or `open_context({"fixture": root, "region": "JP"}, path, day)`.

The CLI writes `work_dir/alpha_check.json` and prints a single JSON object with readable
`summary` lines and per-column counts. Pipe it to `jq -r '.summary[]'` for the table.
Each invocation uses fresh stores
under `store` (default `work_dir/stores`). The full run preloads date blocks. Incremental execution
opens a fresh engine each day. The independent run gives each group its own reads. The check
compares receipts, keys, masks, numerical differences, daily cross-sectional Spearman correlations
between runs and bit patterns. Any non-FRESH target day or failed research parity fails the check.
Bitwise parity is reported separately. A passing check does not authorize production release.

- The report includes `region`, `model_id`, `factor_count` and `stores` by execution mode.
  For each output, `active` counts finite nonzero values and `zero` counts finite zeros.
  Their sum is `finite`. The three `_pct` values use all emitted FRESH rows, including NaNs,
  as the denominator and are null when no rows were emitted.
- The PIT ledger counts late rows once per partition per decision cutoff. Timings in milliseconds
  cover incremental days, including projected reads and commits.
- Coverage is emitted rows divided by the day's PIT axis, pooled over fresh days. Observed means
  finite and neither filled nor structurally absent. Observed, filled, absent and NaN percentages
  use emitted rows. A filled cell can also be absent. Missing marks yield unknown rates.
- Outliers exceed five daily standard deviations among finite values. Lag-1 averages Pearson
  correlations on common finite instrument IDs across adjacent fresh sessions.
- The `raw_budget_mb` recommendation estimates two daily panel windows, masks, raw fields and
  decoded keys. It excludes sparse history, other caches and process overhead. A warning leaves
  the configured budget unchanged.

After running the Tiny example, inspect the same PIT window interactively.

```python
from pathlib import Path
from quant_engine.access import xs_demean
from quant_engine.api import open_context, project_panel
from quant_engine.eval.alpha_check import load_config
import json

cfg = load_config("configs/alpha/check_tiny.yaml")
with open_context(cfg, cfg.alpha, cfg.start) as ctx:
    close = ctx.read("mkt/ohlcv.close", lookback=20)
    pe = ctx.read("mkt/valuation.pe", lookback=20)
    prices, ratios = ctx.align(close, pe, coverage="intersection")
    print(xs_demean(prices).values.shape)

report = json.loads((cfg.work_dir / "alpha_check.json").read_text())
store = Path(report["store"]) / "full"
days = [row["day"] for row in report["pit"]]
panel = project_panel(store, cfg.alpha.meta.name, days, [5, 1, 9999],
                      fields=["sig_03", "sig_00"], include_masks=True)
print(panel.values.shape, panel.present.sum())
```

`open_context` also accepts a fixture directory and an Alpha JSON path. Call `ctx.close()` when
working outside a `with` block. L2/L3 contexts require a configuration whose `store` points to the
committed same-day parent store. A non-fresh input refuses the live context.

`project_panel` reads only committed FRESH scalar outputs. It accepts an OutputStore or its root.
Specify `snapshot` when a group has multiple snapshots. Pass `decomp_mode="finite"`,
`"nonzero"` or `"padding"` to `project_panel` and `OutputStore.receipt` when a group
has multiple Barra L2 modes. Ambiguous lookups fail. Caller order and repeated permanent IDs
are preserved. A future listing cannot enter a computed cross-section through this grid.
Missing rows and degraded days have NaN values, false presence and true absence. Unmarked
emitted rows carry false flags. The default result is a contiguous float64 array [T, N, C].
Pass `dtype` for another floating dtype, `mmap_path` for a new memory-mapped file, or `squeeze=True`
to drop the last values dimension for one field. With `include_masks=True`, the result also contains
`days`, `tickers`, `fields`, `present[T,N]`, `filled[T,N,C]` and `absent[T,N,C]`.

## Assembly modules (Layer 3)

| Module | Role |
|---|---|
| `cli.py`, `__main__.py`, `registry.py`, `config.py` | the CLI, YAML loaders of mock / pipeline / benchmark / acceptance configs using shared validation in `utils/config.py` |
| `profiling.py` | `Stopwatch`: exclusive wall ms per section; one per Engine, shared by catalog, planner and store (stage names in `utils.environment.STAGES`) |
| `owned.py` | ownership guard (`.quant_engine_owned`): refuses to clear or write into non-empty unowned folders |
| `scale.py` | scale fixture: one exposure/weight basis + many raw-alpha datasets from `mock/generate.py`'s own arrays, seed and manifest format; derived registry `datasets.json` in the fixture |
| `book.py` | alpha book: one Barra L1 output group per raw-alpha dataset on one Engine (shared basis cache); `daily_update`, `update_dask` (per-group or per-worker tasks), `backfill` (P contiguous date ranges by default, or cold shards) |
| `chain.py` | combined chain fixture (Barra + Ridge parts merged into one catalog root) and `run` / `daily` / `backfill` of one `PipelineConfig`; `extra_l1` supplies the Barra specs when building each DAG |
| `benchmark.py` | measured daily-update latency (history lengths, group layouts, global day request on/off, fresh process, Dask) and backfill scaling; parity of every mode |
| `evidence.py` | combined-chain checks: same planner (T-08), full / incremental / sharded parity (T-12), fault statuses vs manifest (T-03), ridge outputs unchanged by Barra |
| `report.py` | merges every profile's evidence into `results/{correctness.csv, timings.csv, run_manifest.json, REPORT.md}` |
| `eval/` | `alpha_check.py`, `guide.py`, `ams/` for regional submissions and production, and per-case pipelines, benchmarks and acceptance in `access/`, `barra/`, `multivalue/`, `ridge/` |

Shared helpers below every caller live in `utils/`: `environment.py` (`STAGES`, RSS, thread pins, run
metadata), `execution.py` (`run_groups`, `run_groups_dask`), `config.py`, `comparison.py` and
`fallback_logging.py`. Training order (full, incremental, backfill, sharded) lives in `lifecycle/execution.py`.

The alpha book and the chain read through the LT-003 access layer (`quant_engine/access/`): each partition is
opened once per engine (rings) and, with `read_mode: shared_day` (default), `Engine.prepare_day` runs one fused scan
and one axis for every L1 group of the day before the groups run. `shared_rings` skips the day-level scan;
`independent` gives every group a fresh access layer (its own reads and key joins); on a layout with one alpha per
group (e.g. 1000x1) that is the per-alpha baseline. The same `read_mode` drives the L1 lanes of the combined chain
(`pipeline`, `daily`, `backfill`). The benchmark runs all three on every layout; Dask and fresh-process runs use
`shared_day`. Research and strict gates are tracked separately: `parity_ok` checks semantic + mask exactness and
ACCEPTANCE §A relative tolerance (`<= 1e-8`) across every comparison (including cross-layout and B0 reference arms),
while `bitwise_ok` separately checks same-layout / same-kernel (`daily_*`, `backfill_*`) bitwise equality on this
machine; strict production release stays `NOT_APPROVED` until O2 and D1 ([open items](../results/DECISIONS.md)) are closed.

## Flow for one output group and one use_day (DI)

```python
from quant_engine.api import *

catalog  = Catalog(fixture_root, FamilyRegistry.load("configs/families"))   # quant_engine.access
calendar = Calendar.from_json(fixture_root / "calendar.json")
engine   = Engine(catalog, calendar, Dag((l1, l2, l3)), OutputStore(out_root))

plan    = engine.planner.resolve("l1", di)                 # effective plan; resolve_day() = manifest-level only
block   = load_aligned_day(plan, l1, catalog)              # PIT reads + exact gather map
result  = run_operator(block, l1.operator, dict(l1.params))
receipt = engine.run("l1", di)                             # compute, stage, verify, commit (or carry / unavailable)
receipts = run_use_day(engine, di)                         # all groups, L1 -> L2 -> L3
```

| Name | Role |
|---|---|
| `Calendar` | declared sessions, `prev_td`/`next_td`, `cutoff(DI)` = DI 08:30 in the calendar timezone |
| `DatasetRegistry`, `Catalog` | source specs (shift is *additional* to alpha_offset), manifest, PIT version choice, integrity preflight; `access.FamilyRegistry` (one JSON per Data Family) is the drop-in registry every case uses, the legacy `configs/datasets.json` stays for the seed generator and the core probe tests |
| `Operator.context`, `Engine(access=)` | an operator with `context` (an `access.AlphaMeta`) gets an LT-003 `ctx` instead of an `AlignedBlock`; the engine holds one `DataAccess` (rings) per run / shard / worker — see `quant_engine/access/README.md` |
| `Dag`, `Planner`, `resolve_day` | per-day decision before the day's output is written; memoised. A day FRESH by manifest is confirmed by its committed receipt or one cached computation (quarantine, runtime parent degradation), and fallback walks stop at verified committed predecessor receipts instead of re-resolving the whole prefix |
| `resolve_training_day` | label/weight of a `sample_data_day` as known at a fit cutoff; `feature_plans` (every required L1 at use_day next_td(t), from `Engine.planner`, required) — any non-FRESH → `EXCLUDED`; absent label keeps its reason (`label_not_mature` only if not yet available) |
| `load_aligned_day`, `gather_map`, `gather` | dense float64 block `[W, N, C]` per source on one sorted id axis (`AlphaSpec.anchor`: one source, or a tuple → union of their ids); `-1` = absent → NaN |
| `run_operator` | kernel slot: `Operator(name, version, fn(block, params) -> (ids, values[N, outputs][, provenance]))`; `provenance["model_ref"]` becomes the receipt's `model_ref` (a fallback keeps the carried day's model) |
| `Engine.run`, `OutputStore` | Stage, verify and commit under a single writer lock. Sync new contracts first, then sync `receipts.jsonl` once per batch. `Engine.prepare_block` preloads calendar-month or YAML-configured `block_days` blocks via Polars `scan_parquet` while stepping day by day for PIT and fallback. |
| `OutputStore.put_artifact` | commit non-LongTable artifacts (daily stats, candidate models, pins) by readable key (`put_artifacts_batch` for batch publication); `receipts()` indexes only new appended lines and `receipt()` lazily materializes one line by offset |
| `frames_identical` | exact content comparison (float bits, one canonical NaN) for bitwise parity |

## Time rules (LT-002)
- L1: `data_day = prev_td(DI, 1)`; per source `file_day = prev_td(data_day, di_shift_back_days)`.
- A version is usable only if committed, `available_time <= cutoff(DI)` and complete (footer row count = manifest);
  among those the latest `(available_time, revision_id)` wins. Rows whose own `available_time` is later are dropped.
- L2 reads L1 and L3 reads L2 at the same use_day with `alpha_offset = 0`. L2 may also declare
  `reference_risk` families. Their PIT clock starts one session before DI and applies each family's shift.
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

## Inspect a fallback

Each new whole-group FALLBACK emits one Loguru WARNING on the committing process's stderr and
appends one UTF-8 line to `fallback.jsonl` beside `receipts.jsonl`. A replay emits one
`FALLBACK reuse count=N` summary for distinct reused outputs and leaves the event file unchanged.
Planning and ordinary sparse carry-in are silent. CLI stdout stays JSON.

Warnings and events include `alpha_id` and the effective L2 mode. Regional warnings,
event records and receipts carry `region`, `model_id` and `factor_count`.
Use `jq 'select(.region=="JP")' "$work_dir"/store/*/alpha/fallback.jsonl` to inspect one
market. Match each event to a receipt by `commit_seq` within that market's store.

For pipeline, daily and backfill, set `work_dir` to the YAML work directory. These queries
show the affected groups on one day and the history of one group in the tiny timing scenario.

```bash
events="$work_dir/store/alpha/fallback.jsonl"
jq -c 'select(.requested_di == "2020-01-09") | [.output_group,.fallback_reason,.resolved_di]' "$events"
jq -c 'select(.output_group == "l1_pv") | [.requested_di,.trigger,.source_file_days]' "$events"
```

Match `spec_ref`, `requested_di` and `snapshot` to the receipt in that store, or use its
`commit_seq`. The UTC timestamp records publication. `trigger` describes the requested day's
failed sources (including the first failed file day when known), degraded parents or pending
model. Direct store writes without a plan have a null trigger. `resolved_di`, `origin_data_day`,
`source_file_days`, `source_snapshots` and `model_ref` describe the carried output.
For example, on January 6 the missing PV file is dated January 3, while the carried input is
dated January 2. The output comes from January 3.

Only receipts establish visibility. A crash between the two writes or an audit write error can
leave an event missing. Audit write errors go to stderr and reuse does not recreate missing events.
Run `python -m pytest -q tests/test_cli.py -k timing_fallback` to repeat the event and receipt checks.

## How operators and models plug in
- Barra/Ridge kernels are `Operator`s; numeric refusals raise `Refusal(Reason.INVALID_INPUT, ...)` → `QUARANTINED`;
  `Refusal(Reason.MODEL_NOT_READY)` (no effective model pin) → whole-group fallback like a degraded parent.
- The planner walks back to a settled predecessor and links degraded days oldest first. This also handles
  runtime failures such as a pending model pin without recursion over the whole prefix.
- Ridge daily contributions use the day and label/weight revisions plus the cutoff for partial visibility.
  The cache verifies the L1 receipts and row visibility before reuse. See [Ridge](models/ridge/README.md).
- Full / incremental / restart / shuffled runs share this one path; T-12 checks their parity.
- A store holds one snapshot label per frozen manifest (`Catalog(snapshot=...)`, default: fixture folder name);
  receipt reuse checks operator parameters, policy, parent versions and input snapshots. A mismatch or missing
  binding raises `CONTENT_CONFLICT`. Use a new output root to recompute a committed
  group and day with a different contract.
- Operator results are sorted by instrument with the same permutation for values and marks. Output fields
  cannot replace `use_day`, `instrument_id` or `segment_pos`. Frame maps verify ordered IDs on reuse.
- Offset-aware row times are compared in integer nanoseconds. Malformed, naive and unrepresentable row
  timestamps quarantine the affected group. Other groups can still use the shared scan.
- A12 compares every legacy receipt field and frame against the pre-migration schema. It checks additional
  binding fields separately between current stores and records when the baseline predates them.

## Data Access
`quant_engine/access/` — see its README: Data Family registry, dated symbol master, fused projected scan with
measured bytes, Raw / Layout / Map / Block rings, rolling daily panels, `ctx.read` / `ctx.align` / `ctx.emit`,
`open_context` for interactive PIT windows, base `Alpha` class + JSON metadata (`alphas/`). Barra and Ridge read
through it; `load_aligned_day` remains for the core probe operators of the T tests.
`python -m quant_engine.acceptance --case access --profile tiny`.

## Multi-value (TC04)
`quant_engine/segmented.py` is the core Segmented Array (LT-001 §6.1): `SegmentedBlock` = axis ids, `offsets [N+1]`,
`values [M, C]` and record columns (key, revision, sequence, event / known time, file day) in canonical order;
`aggregate()` gives count / mean / median / dispersion / latest / a custom function per instrument. A Data Family
with `grain: multi_value` keeps 0..N records per (publication day, instrument), is planned like a daily window
(every session partition required, an empty one is legal) and is read with `ctx.read_multi` (as-of view: latest
revision per record, dropped after `staleness_days`) — see `quant_engine/access/README.md` and
`quant_engine/operators/multivalue/README.md` (pipeline, latency and acceptance in `quant_engine/eval/multivalue/`).
`ctx.emit_segments` commits one row per value (unique on
`(instrument_id, segment_pos)`); a downstream `ctx.read_multi("<alpha>.<field>")` rebuilds the same block.

## Ridge
`quant_engine/models/ridge/` — see its README: L1 passthrough, daily J_t, expanding/rolling fits with candidate + pin,
L2 infer and L3 mean, YAML-driven pipeline functions (`configs/ridge/*.yaml`); the refit clock, pins and execution
order are shared in `quant_engine/lifecycle/`, R0..R4 benchmarks, the K sweep and acceptance in `quant_engine/eval/ridge/`.
`python -m quant_engine.acceptance --profile tiny|dev --case ridge`.

## Barra
[Barra](operators/barra/README.md) supports Stage 0 daily bases, L1 residualization, L2 bundles,
B4 Dask date blocks, YAML-driven
pipeline functions (`configs/barra/*.yaml`) and acceptance in `quant_engine/eval/barra/`.
`python -m quant_engine.acceptance --profile tiny|dev --case barra`.

## Acceptance
`python -m quant_engine acceptance -c configs/acceptance/<profile>.yaml` (same as
`python -m quant_engine.acceptance --profile <profile>`) runs, as the config lists: the core T items
(`pytest tests` on tiny fixtures → `<results>/core/`), the Access case (A01..A13, LT003-S5 → `<results>/access/`;
A12 reruns the before/after parity against `access_base_rev` and checks its exit code and revisions; A13 rebases its grid
data/output/scratch beneath `<results>/access/`), the Barra case (→ `<results>/barra/<profile>/`), the Ridge
case (→ `<results>/ridge/<profile>/`, using the configured Ridge YAML), the combined-chain evidence and the benchmark
(→ `<results>/s4/<profile>/`), then merges current-run and revision-verified profiles into `<results>/correctness.csv`,
`timings.csv`, `run_manifest.json` and `REPORT.md` (historical or unverified CSVs are separated and never satisfy current
mandatory pass). Mandatory ID counts are derived from `acceptance/test_matrix.csv`. Exit 0 = every step and every
mandatory row PASS (both semantic and per-case numeric tolerance), 1 = any failure (also for `benchmark`, `sweep`,
`barra evaluate` and `access grid`), 2 = refused (unknown profile, invalid config, non-empty unowned target folder, or
called from inside an acceptance test run). Research tolerance and strict bitwise release gates are reported separately;
strict production remains `NOT_APPROVED` (O2, D1). One case only: `--case core|barra|ridge|access --profile tiny|dev|realistic [--config <yaml>] [--out <dir>]` (`--out`: every file of
the case, fixtures and stores included, goes under `<dir>`, and non-empty unowned folders are refused). At `realistic` the B suite runs on Barra 300 days
(`configs/barra/realistic.yaml` `days`, oracle checks on the days `reference_every` names) and the R suite on Ridge
2520 days (`configs/ridge/realistic.yaml` `reference_sample`); engine runs, statuses and fallbacks use every day.
Fixtures with another day count or K come from `scale.generate_profile` (mock/generate.py's own day writers).
