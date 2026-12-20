# Sub-Space 3: Alpha Authoring (Live M4 Pit-of-Success API)

Use when writing or refactoring L1/L2/L3 `Alpha` classes, declaring Data Family reads, authoring multi-output signals, applying cross-sectional transforms, or handling `±inf` diagnostics.

## Core Contract

- Pair `alphas/<REGION>/<name>.py` (one subclass of `Alpha`) with `<name>.json`. Match the JSON name to the stem. Omit `region` or match the folder exactly. Fixture checks also accept inline `meta`.
- Open `data = load_dataset(path)` from `quant_engine.access` and call `discover_alphas(alpha_dir, data.region_spec)` to bind the local clock and model. The [JP example](../../../../alphas/README.md) shows both commands and the expected lineage.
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

## Verify a New Alpha

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml
```

Inspect `work_dir/alpha_check.json` for PIT late-row ledger, mode parity (`full`, `incremental`, `independent`), coverage/outlier/lag-1 quality, and `raw_budget_mb` recommendation.

## Supplementary Wiki (Researcher Path)

Chinese walkthrough (code + `docs/LT-003_Data_Access_Engine.md` remain authoritative): `https://github.com/phantex94/longtable/wiki/Researcher-Alpha-Guide`.
