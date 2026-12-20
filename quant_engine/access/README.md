# quant_engine.access — LT-003 Data Access Engine

One shared read path for every alpha: Data Family registry → PIT plan (core `Planner`) → fused projected
scan → Raw / Layout / Map / Block rings → `ctx.read` → `ctx.align` (coverage, fill, sample policy) →
`ctx.emit`. 1000 alphas on one DI read each partition once and match each (partition, axis) once.
Design: [docs/LT-003_Data_Access_Engine.md](../../docs/LT-003_Data_Access_Engine.md). Pure Python
(NumPy, Polars, pyarrow; Dask for shards). Nothing is persisted: rings live in one `DataAccess`
(one run / shard / worker) and losing them costs time, never output.

## Base datasets

Open a shared market directory by its `dataset.json`. The loader builds the catalog, calendar,
family registry and regional model from this descriptor and the files it names. The
[workspace example](../../alphas/README.md) creates the following inputs.

```python
from quant_engine.access import discover_alphas, load_dataset
from quant_engine.api import open_context

data = load_dataset("data/mock/dataset_tiny/base/dataset.json")
groups = discover_alphas("alphas", data.region_spec)
with open_context(data, groups["short_pressure"], "2023-02-13") as ctx:
    close = ctx.read("mkt/ohlcv.close").last()
```

| Descriptor member | Contract |
|---|---|
| `dataset_id` | Stable snapshot name used in receipts. Give changed inputs a new ID. |
| `region`, `timezone` | One market code and IANA time zone. The calendar must use the same zone. |
| `calendar` | Relative path to JSON with ordered ISO `sessions`, `timezone` and local decision time `cutoff_local`. |
| `partitions_manifest` | Relative path to the catalog JSONL. Each record identifies a `dataset` (family), `file_day`, `revision_id`, unique `snapshot_id`, `status` and offset-aware `available_time`. Committed records require a relative `path` and `row_count`. |
| `families` | Mapping from family name to the daily read contract below. |

```json
{
  "mkt/ohlcv": {
    "path_template": "mkt/ohlcv/date={file_day}/{file_day}.parquet",
    "grain": "full_snapshot",
    "di_index": "date", "ii_index": "instrument_id", "known_at": "available_time",
    "di_shift_back_days": 0,
    "fields": {"open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "float64"},
    "data_source_type": "price_volume"
  }
}
```

Paths stay inside the dataset root. Each manifest path must match its family's template
with an ISO `{file_day}` and optional `{revision_id}`. Committed revisions of a day need distinct
paths. Only the manifest can publish a revision.
The planner checks availability before opening the selected footer. Value columns use
`float64`, `float32`, `int64`, `int32` or `bool`. Keys and knowledge timestamps are separate.
Instrument IDs use identity mapping by default. For tickers set `instrument_mapping` to
`symbol_master` and supply `symbol_master.json`. Optional `data_source_type` values follow the
[taxonomy](../../configs/taxonomy/tags.yaml) and propagate through selected parent fields.

The `barra/basis` family declares `barra_model_id`, positive `factor_count`, `full_snapshot`,
shift 1 and `float64` `sqrt_w`. Its ordered `weighted_x_<factor>` fields define the model's
factor order. The mock also publishes `barra/exposure` and `barra/weight` used by
[Stage 0](../operators/barra/README.md#daily-basis-and-l2-bundles). These two raw risk families
are optional for clients using a precomputed basis. The workspace reads the committed basis
without fitting or changing the shared base.

## Write an alpha

Pair one `Alpha` subclass in `alphas/<REGION>/<name>.py` with `<name>.json` declaring its reads.

```python
from quant_engine.access import Alpha

class UnionSum(Alpha):
    def compute(self, ctx):
        a = ctx.read("example/a.value")                      # 'family.field', lookback=rows (default 1)
        b = ctx.read("example/b.value")
        a, b = ctx.align(a, b, coverage="union", fill_values=[0, 0])
        ctx.emit(alpha_001=a + b)
```

```json
{"name": "example_union_sum", "version": "1", "level": "L1", "outputs": ["alpha_001"],
 "reads": [{"family": "example/a", "fields": ["value"], "lookback": 1},
           {"family": "example/b", "fields": ["value"], "lookback": 1}],
 "anchor": null, "sample_policy": "observed", "params": {"coverage": "union", "fill": 0}}
```

`python mock/tc03.py --example --out <dir>` writes the §5 fixture (families `example/a`, `example/b`, symbol
master, calendar); then `load_alpha("alphas/example_union_sum.json").spec(FamilyRegistry.load("<dir>/families"))`
gives the core `AlphaSpec` (the registry is the folder holding the families the alpha reads; the seed cases
use `configs/families`); the Engine plans, falls back and commits it like any output group (LT-002 unchanged). L2/L3
alphas declare `{"alpha": "<upstream>", "fields": [...]}` reads and read upstream outputs with the same
`ctx.read("<upstream>.<field>")` at the same use_day. A read wider than declared (family, field or
lookback) is refused, so the planner always sees every input.

A workspace alpha inherits its folder region. Standalone fixture templates outside these
folders default to `DEFAULT` when they omit `region`.
Call `load_alpha(path, region="JP")` or give the same class a copy made with
`meta.bind_region("JP")`. An explicitly bound template cannot change markets.
Parents and children must share a region. See [regional binding](../README.md#regional-binding).

L2 can additionally declare `{"family": "barra/basis", "fields": ["sqrt_w"], "purpose": "reference_risk"}`.
The family follows its own PIT clock. A shift of one selects the session two trading days before DI.
The parent stays at DI. Both inputs must be ready for a fresh group. Training-only families are excluded.

## Declare output columns

Keep `"outputs": ["alpha_001"]` for a nullable `float64` signal or supply an object for every
output. The [multi-output example](../../alphas/example_multi_output.json) uses this form.

```json
{
  "name": "volume", "version": "1", "level": "L1", "owner": "research",
  "reads": [{"family": "example/a", "fields": ["value"]}],
  "tags": {"horizon": "daily", "economic_driver": ["trading_flow"]},
  "outputs": [
    {"name": "shares", "dtype": "float64", "semantic": "volume", "nullable": true,
     "unit": "shares", "description": "Daily traded volume",
     "tags": {"signal_style": "time_series"}}
  ]
}
```

`AlphaMeta.outputs` remains the ordered tuple of names. `AlphaMeta.columns` holds the definitions.
Only `name` is required. The defaults are `float64`, `semantic="signal"` and `nullable=true`.
The kernel computes in float64. Explicit `float32` permits rounding, while `int64`, `int32`
and `bool` require an exact conversion. A missing integer or boolean becomes null.
`nullable=false` rejects null and NaN. The writer checks the staged footer, ordered outputs,
keys, types and any boolean marks before publishing the batch. A change to physical type
or nullability needs a new version.

Use [the taxonomy](../../configs/taxonomy/tags.yaml) for `data_source_type`, `economic_driver`,
`horizon` and `signal_style`. Each facet accepts one value or a non-empty list. Unknown facets
or values fail validation, including on dry runs. Put free text in `description` or group `notes`.
A field's own declaration overrides the group default for that facet. The dictionary combines
these declarations with the source family types and upstream field tags in `effective_tags`,
keeping `declared_tags` and `inherited_tags` separate. Only the fields declared in parent reads
contribute. General kernels can use each declared input in every output. Barra residuals retain
the corresponding input column's lineage. See [dictionary queries](../README.md#find-fields-by-tag).

For a persisted parent, `store.read(receipt, columns=["shares"])` validates the whole footer
and scans only `use_day`, `instrument_id`, the value and its available `__filled` and `__absent`
marks. Use `include_marks=False` to omit the marks. Segmented reads also keep the record keys
and PIT metadata needed by `read_multi`. L2 and L3 project their declared fields automatically,
using the same columns from cached frames without copying value buffers.

## Data Family JSON (`configs/families/<group>/<name>.json` is family `<group>/<name>`)

| Member | Default | Meaning |
|---|---|---|
| `region` | `DEFAULT` | A named family may only be read by alphas in the same region. Shared families retain the default. |
| `data_source_type` | none | One controlled source tag inherited by alpha fields that read this family. |
| `di_index`, `ii_index`, `di_shift_back_days` | required | time column, instrument column, extra sessions back (LT-002) |
| `grain` | `full_snapshot` | or `sparse_event` (backward as-of) / `sample_day_training_only` |
| `instrument_mapping` | `symbol_master` | tickers → instrument_id via `<fixture>/symbol_master.json` on the file day; `identity` = column already holds int ids |
| `key`, `tie_breaker` | `[di_index, ii_index]`, none | refusal only on the full declared key (every key column is read; exact order, no float cast); for a wider event key the row with the highest (tie_breaker, other extra key columns in declared order) wins per (di, ii) |
| `known_at` | `available_time` | row-level knowledge time; rows known after the DI cutoff are dropped |
| `asof_tolerance_sessions` | none | sparse only: a state older than this many sessions expires |
| `record_key`, `revision`, `event_time`, `sequence` | none | `grain: multi_value` only (required there): the logical record beyond ii, its revision column (higher = newer), economic time and publication order; `key` must be `[di_index, ii_index, *record_key, revision]` |
| `expected_update`, `calendar`, `version_policy`, `unknown_instrument`, `fields`, `availability`, `description` | see `family.py` | unknown members are refused |

A daily row whose `di_index` value differs from its file day is refused (never moved); an unknown ticker
is refused; inf is refused (quarantine); null/NaN is an observed-invalid cell, not an error.

## Multi-value families

`grain: multi_value` (e.g. `configs/families/analyst/eps.json`): each session partition holds the records
published that day, several per instrument; it is planned like a daily window of the declared `lookback`
(missing / not committed / late latest partition → whole-output fallback; a hole further back →
`history_window_incomplete`; a committed 0-row partition is a legal empty). `ctx.read` refuses it;
`ctx.read_multi("family", fields, view="asof"|"history", staleness_days=None)` returns a `MultiSeries`
(a `SegmentedBlock` on the context axis). `asof` keeps the highest revision per (instrument, record key)
among rows known at the cutoff, then drops records whose event day (calendar timezone) is more than
`staleness_days` (argument, else the alpha's `params.staleness_days`, else 90) before the latest file day; the
lookback must span the staleness window. `history` keeps every visible revision. A repeated full record
(instrument, record key, revision) is refused (quarantine). `series.where_key(col, v)` filters rows;
`series.count() / mean() / median() / dispersion() / latest() / apply(fn)` give `AlignedSeries` (count covers
the whole axis, 0 is an observation; the others cover instruments with records). `ctx.emit_segments(series)`
commits the block itself; an L2 reads it back with `ctx.read_multi("<alpha>.<field>")`.

## Coverage, fill, sample (LT-003 §5)

`ctx.align(*series, coverage=..., fill_value=... | fill_values=[...], base=k, sample=...)` never re-matches
keys. `intersection` / `union` = AND / OR of key coverage; `left` / `right` = first / last input (N > 2
needs `base`); `anchor` = the alpha's declared anchor (`{"family": f}`, `{"symbol_master": true}` or
`{"ids": [...]}`). Fill: `None` keeps NaN, a number fills, `{field: value}` per field, one entry per
source. `AlignedSeries` keeps `key_coverage` [W, N] (a source key existed), `observed_valid`, `filled`, `domain` and per field
`structural_absent` / `observed_invalid` [W, N, C] (an upstream output read together with others keeps each field's
own absence; `series.field(name)` picks one field as its own series, equal to reading it alone; arithmetic
marks a cell structurally absent only when no operand had a source key there, whatever else was read with it); `effective_valid` = domain ∧ (observed ∨ filled if `include_filled`). The
default sample policy is `observed`; Barra always uses its observed valid common sample. Every `align`
starts from the original observation (re-aligning an aligned series never keeps an old fill); arithmetic
marks a cell observed only if every operand is observed and the result is finite. `ctx.emit` commits a
`<output>__filled` and `<output>__absent` columns next to each output; a downstream `ctx.read` of that
output marks those cells `filled` (never observed) and keeps upstream structural absence apart from an
upstream null. Results computed from filled operands keep their value when re-aligned (only cells with
no value are filled again). Ridge declares its J_t sample in YAML (`inputs.sample_policy`,
`inputs.feature_fill`).

### Multi-output authoring, views & compute-side `±inf -> NaN` (M4)

- `series.with_values(values, *, fields=None)` constructs a derived `AlignedSeries` from a NumPy array of
  shape `[N]`, `[N, C]` (latest decision row `t = -1`), or `[W, N, C]`, inheriting `axis`, `dates`, `domain`,
  `key_coverage`, `observed_valid` (refined by `np.isfinite`), `filled`, `structural_absent`, `lineage`, and
  `file_days`.
- `ctx.emit(series)` accepts a single- or multi-field `AlignedSeries` natively (matching `meta.outputs`),
  emitting strictly over `series.domain[-1]` while preserving per-column `__filled` and `__absent` marks.
  Keyword `ctx.emit(col=series, ...)` and kernel-level `ctx.emit_rows(...)` remain supported.
- `series.last()` returns a read-only view of `values[-1]` (`[N, C]`); `series.observed()` masks values to
  `NaN` outside `effective_valid`.
- `xs_demean`, `xs_rank`, and `xs_zscore` (methods on `AlignedSeries` and exported from `quant_engine.access`)
  compute cross-sectional transforms strictly over `effective_valid` finite cells (zero pollution from absent,
  out-of-domain, or non-finite rows).
- Compute-side `±inf` cells emitted by an alpha are sanitized to `NaN` with per-column counts recorded in
  receipt diagnostics (`diagnostics["inf_sanitized"]`, `diagnostics["inf_sanitized_total"]`), keeping healthy
  sibling columns `FRESH`. Upstream raw-partition `±inf` inputs continue to refuse (quarantine) and include
  exact offending column names (`inf_columns`, `inf_by_column`) in refusal evidence.

## Rings (one `DataAccess` per run / shard / worker)

| Ring | Key | Saves |
|---|---|---|
| raw | snapshot id + universe filter + column | open / read / decode of overlapping windows |
| layout | snapshot id + filter + known-at token | key decode, cutoff visibility, duplicate checks |
| map | axis label + snapshot id + layout token (as-of: all versions + days + tolerance) | key matching |
| block | map key + field | repeated gathers of the same field |

An axis keeps its label while its content is equal, so a stable universe reuses maps day after day.
Eviction diagnostics (`Ring._evicted`) and shared day axes (`DataAccess._day_axis`) are strictly bounded
and finished days are released via `release_day(di)`.
`share_day_axis(di, plans)` is the global request of one DI: one fused open per partition for the
union of columns every alpha needs on that day, and one axis for every context of that DI. For multi-day
blocks and Dask shards, `DataAccess.preload_plans` / `preload_refs` batch-loads each calendar month (or
configured `block_days`) plus its lookback halo via Polars `scan_parquet` with column projection and
predicate pushdown into the raw ring before stepping day-by-day (`available_time <= cutoff(DI)`). The daily
runner `run_use_day` calls `Engine.prepare_day` before running the groups of the DI; a partition
refused there (duplicate key, corrupt content) is skipped, so only the groups reading it are quarantined.

### Rolling daily reads

Shared-day execution keeps one `RollingDailyPanel` per full-snapshot source and ordered field tuple
for multi-session reads. It checks the overlapping snapshot IDs and cutoff-specific layout tokens
before reusing rows. An uninterrupted forward step gathers one new row. A backward jump, changed
history or different window length starts a new window. `Catalog.refresh()` invalidates cached data.
Independent contexts and sparse as-of reads retain their existing paths.

The panel holds two windows of rows and grows in 256-column chunks using only the current PIT axis.
Prefix matches return read-only slices. Other axes select columns in the requested order. Compaction
copies the live window to fresh storage so retained views stay valid. Both allocation and replacement
require free space in the raw budget. Insufficient space selects the ordinary daily gather.
`DataAccess.snapshot_stats()` exposes current `panel_bytes`, cumulative `panel_rows` gathered and
`panel_bypasses` due to budget. The full-window fill and arbitrary column selection still scale with
the number of output cells.

## Commands (tool index)

| Command | What it does |
|---|---|
| `python -m pytest -q tests/access/test_rolling_panel.py` | Rolling daily reads, PIT, masks, memory and tiny workload parity against independent execution |
| `python -m quant_engine.acceptance --case access --profile tiny [--no-timings] [--base-rev <rev>]` | A-test suite (TC03 A01..A13 + §5) → `results/access/` correctness, evidence, run manifest; A10 / A12 / A13 rows are judged from their evidence files (run modes, before/after parity, grid), never from pytest status alone; with timings the grid reruns, with `--base-rev` the parity reruns |
| `python -m quant_engine access grid -c configs/access/grid.yaml` (= `python -m quant_engine.eval.access.bench --config configs/access/grid.yaml`) | A13 scale grid (routes independent / shared map / shared block / shared ring) → `results/access/scale_grid.csv` |
| `python -m quant_engine.eval.access.parity --base-rev <rev> --work <scratch>` | Barra + Ridge cases with the code of `<rev>` and of this tree, both run fresh every time; every receipt and frame compared → `results/access/case_parity.json` (records both revisions and any uncommitted code); `passed` needs exact keys / masks and bitwise values or `--atol` (default 0) |
| `python mock/tc03.py --example --out <dir>` | the LT-003 §5 hand-example fixture used by `alphas/example_union_sum` |
| `python mock/tc04.py --out <dir> [--profile tiny\|dev\|realistic] [--shift k] [--fault kind@index]` | TC04 mock analyst EPS (multi_value family, symbol master, calendar across year end with holidays) |
| `python mock/tc03.py --out <dir>` | TC03 mock Data Families (different names, lags, dtypes, universes, revisions, faults) |

## Files
`family.py` registry · `symbols.py` symbol master · `scan.py` projected reads with measured bytes ·
`ring.py` LRU byte-budget rings · `panel.py` `RollingDailyPanel` append-only daily windows ·
`multivalue.py` ctx.read_multi / MultiSeries · `series.py` AlignedSeries + coverage/fill/sample · `context.py`
DataAccess, layouts, maps, `AlphaContext` · `interactive.py` `open_context` (one PIT window, nothing
published) · `alpha.py` base class + JSON metadata.

The evaluation code behind the commands above lives in Layer 3 under `quant_engine/eval/access/`
(`acceptance.py`, `parity.py`, `bench.py`, `workload.py`). `bench/` and `parity/` here only keep the
`python -m quant_engine.access.bench --help` and `python -m quant_engine.access.parity --help` entry points.
