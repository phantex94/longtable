# Sub-Space 3: Alpha Authoring (Live M4 Pit-of-Success API)

Use when writing or refactoring L1/L2/L3 `Alpha` classes, declaring Data Family reads, authoring multi-output signals, applying cross-sectional transforms, or handling `±inf` diagnostics.

## Core Contract

- Every alpha lives in `alphas/<name>.py` (one subclass of `Alpha`) paired with `alphas/<name>.json` metadata (or inline `meta` in YAML for `alpha check`).
- Declare every input via `ReadDecl` in metadata (`reads: [{"family": ..., "fields": [...], "lookback": W}]` for L1, or `{"alpha": "<upstream>", "fields": [...]}` for L2/L3). Wider runtime reads are refused.
- All reads go through `ctx.read` / `ctx.read_multi` / `ctx.align` / `ctx.emit`. Never join file paths, invoke Polars/pandas merges directly, or apply a second `alpha_offset` in L2/L3.

## Live M4 Reference Pattern (`alphas/example_multi_output.py`)

```python
import numpy as np
from quant_engine.access import Alpha, xs_demean, xs_zscore

class MultiOutputExample(Alpha):
    def compute(self, ctx) -> None:
        a = ctx.read("example/a.value")
        b = ctx.read("example/b.value")
        fill = ctx.params["fill"]
        a, b = ctx.align(
            a, b,
            coverage=ctx.params["coverage"],
            fill_values=[fill, fill],
            sample=self.meta.sample_policy,
        )
        total = a + b
        out = np.column_stack([
            total.last()[:, 0],
            xs_demean(total).last()[:, 0],
            xs_zscore(total).last()[:, 0],
        ])
        ctx.emit(total.with_values(out, fields=self.meta.outputs))
```

## Live M4 Helpers (`quant_engine.access`)

| API | Role |
|---|---|
| `ReadDecl` | Typed read declaration (`family` / `alpha`, `fields`, `lookback`) exported from `quant_engine.access` |
| `series.with_values(arr, fields=...)` | Build derived `AlignedSeries` from `[N]`, `[N, C]` (latest row `t = -1`), or `[W, N, C]`, inheriting `axis`, `dates`, `domain`, `key_coverage`, `observed_valid` (refined by `np.isfinite`), `filled`, `structural_absent`, `lineage`, and `file_days` |
| `ctx.emit(series)` | Native single- or multi-field emit over `series.domain[-1]`, preserving per-column `<output>__filled` and `<output>__absent` masks |
| `series.last()` | Read-only view of the latest decision row `values[-1]` (`[N, C]`) |
| `series.observed()` | Values masked to `NaN` outside `effective_valid` |
| `series.tail(L)` | Zero-copy view over the last `L` decision rows (`1 <= L <= W`) |
| `xs_demean`, `xs_rank`, `xs_zscore` | Domain-safe cross-sectional helpers (methods on `AlignedSeries` and module functions) operating strictly on `effective_valid` finite cells; zero pollution from absent, out-of-domain, or non-finite rows |

## Coverage, Fill, Sample & `±inf` Semantics

- **Coverage**: `intersection`, `union`, `left`, `right`, or `anchor` (decoupled from key matching; never re-matches keys).
- **Fill**: `None` (keep NaN), scalar number, or `{field: value}` per field; `re-align` always starts from original observations (never leaks prior fills).
- **Sample policy**: default `observed`; `include_filled` allows filled cells inside `effective_valid`.
- **Compute-side `±inf -> NaN`**: non-finite `±inf` cells emitted by an alpha are sanitized to `NaN` with per-column counts recorded in `diagnostics["inf_sanitized"]` and `diagnostics["inf_sanitized_total"]`, keeping healthy sibling columns `FRESH`.
- **Raw-input `±inf` refusal**: upstream raw partitions containing `±inf` still refuse (`QUARANTINED`) and report exact offending column names (`inf_columns`, `inf_by_column`).

## Multi-Value Families (`grain: multi_value`)

Use `ctx.read_multi("family", fields=None, view="asof"|"history", staleness_days=None)` -> `MultiSeries`, then `.where() / .where_key() / .agg() / .count() / .mean() / .median() / .dispersion() / .latest() / .apply(fn)` -> `AlignedSeries`, and `ctx.emit_segments(series)` when emitting segmented rows.

## Pitfalls to Avoid

- **Avoid `ctx.emit_rows(...)`** when `ctx.emit(series.with_values(...))` fits — bypassing `AlignedSeries` loses `domain`, `__filled`, and `__absent` provenance masks.
- **Avoid wasteful `np.concatenate` 3D panel copies** inside `compute(ctx)` — use `series.tail(L)` / `series.last()` read-only views and channel slices directly (see `quant_engine/eval/access/workload_alphas.py`).
- **Avoid mutating cached arrays**: arrays backing shared `AlignedSeries` are marked read-only (`write=False`).

## Structured `outputs`, Controlled Tags & `alpha_dictionary.json`

Declare output columns as structured objects `{name, dtype, semantic, tags}` in `alpha.json` (plain string lists remain valid for simple alphas). Tags are validated fail-closed against the **4 controlled facets** in `configs/taxonomy/tags.yaml`:

- `data_source_type` (e.g., `price_volume`, `fundamental_financial`, `analyst_estimate`, `short_interest`, ...)
- `economic_driver` (e.g., `behavioral_momentum`, `liquidity_microstructure`, `earnings_revision`, ...)
- `horizon` (e.g., `intraday`, `daily`, `weekly`, `monthly`, `quarterly`, ...)
- `signal_style` (e.g., `momentum`, `reversal`, `residual`, `cross_sectional`, `composite`, ...)

Downstream L2/L3 fields inherit tags from declared upstream parent fields and merge them with their own declared tags in `alpha_dictionary.json` (written atomically beside `receipts.jsonl` with `groups`, `fields`, and `by_tag`).
**Non-math invariant**: tags and `semantic` strings stay strictly **outside** math conflict keys (`specs.json` / `Receipt.key`) — re-tagging an alpha never triggers recomputation.

## Projected L2 Reads (`pl.scan_parquet`)

L2/L3 alphas must declare exact upstream columns in `reads` (e.g., `{"alpha": "jp_pv_multi", "fields": ["mom"]}`). `OutputStore.read(..., columns=...)` uses `pl.scan_parquet` column pruning so unrequested L1 columns (such as `vol_z`, `rev`) are never materialized on disk read.

## Per-Region Backend Layout & `alpha submit`

AMS organizes approved and submitted alphas per market under `<backend>/alphas/<level>/<owner>__<name>/<version>/` with `region.yaml` at the backend root. Reference layout (`examples/mock_backend_JP/`):

```text
examples/mock_backend_JP/
  region.yaml
  production/prod_manifest.yaml
  alphas/
    L1/quant__jp_pv_multi/v1/{alpha.json, alpha.py, submission.json}
    L2/quant__jp_mom_neut/v1/{alpha.json, alpha.py, submission.json}
    L3/quant__jp_combo/v1/{alpha.json, alpha.py, submission.json}
```

Validate and submit an alpha into a regional backend (optionally syncing `registry_index.json` in the same step):

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml
python -m quant_engine alpha submit --alpha <path/to/alpha.json> --backend <backend_dir> --owner <owner> --status submitted --index <registry_index.json>
```

Inspect `work_dir/alpha_check.json` for PIT late-row ledger, mode parity (`full`, `incremental`, `independent`), unified numeric + cross-sectional **Pearson** correlation (`O2` closed), coverage/outlier/lag-1 quality, and `raw_budget_mb` recommendation.

## Supplementary Wiki (Researcher Path)

Chinese walkthrough (code + `docs/LT-003_Data_Access_Engine.md` remain authoritative): `https://github.com/phantex94/longtable/wiki/Researcher-Alpha-Guide`.
