# Sub-Space 4: Matrix Projection & Modeling (Live M5 + Layer 2)

Use when inspecting live PIT windows, checking alpha quality, exporting committed outputs as dense `[T, N, C]` / `memmap` panels for downstream research, or working with Barra, Ridge, and future Tree/MLP models.

## 1. Live M5 `alpha check` (Layer 3)

Runs three isolated Engine paths (`full`, `incremental`, `independent`), compares receipts/keys/masks/numeric diffs/cross-sectional **Pearson** correlation (`>= 0.999999`, `O2` closed)/bitwise equality (`bitwise_equal` is diagnostic-only), audits PIT late-row drops, checks output quality (observed/filled/absent/NaN, 5-sigma outliers, lag-1 Pearson autocorrelation), and estimates `raw_budget_mb`.

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml
```

Outputs `work_dir/alpha_check.json` and prints a JSON summary. Non-`FRESH` target days or failed research parity exit `1`; bitwise parity is reported separately.

## 2. Live M5 `open_context` & `project_panel` (`quant_engine.api`)

```python
import json
from pathlib import Path
from quant_engine.access import xs_demean
from quant_engine.api import open_context, project_panel
from quant_engine.eval.alpha_check import load_config

cfg = load_config("configs/alpha/check_tiny.yaml")

# Interactive PIT window inspection (always use `with` or call ctx.close())
with open_context(cfg, cfg.alpha, cfg.start) as ctx:
    close = ctx.read("mkt/ohlcv.close", lookback=20)
    pe = ctx.read("mkt/valuation.pe", lookback=20)
    prices, ratios = ctx.align(close, pe, coverage="intersection")
    print(xs_demean(prices).values.shape)

# Zero-pivot direct scatter of committed FRESH scalar outputs -> [T, N, C]
report = json.loads((cfg.work_dir / "alpha_check.json").read_text())
store = Path(report["store"]) / "full"
days = [row["day"] for row in report["pit"]]
panel = project_panel(
    store, cfg.alpha.meta.name, days, [5, 1, 9999],
    fields=["sig_03", "sig_00"], include_masks=True,
)
print(panel.values.shape, panel.present.sum())
```

### `project_panel` Guarantees (`quant_engine/projection.py`)

- **Post-compute only (zero PIT leakage)**: reads strictly committed `FRESH` scalar partitions; a future listing cannot enter any computed cross-section through the requested grid.
- **Zero-pivot direct scatter**: default output is contiguous `float64` `[T, N, C]`; supports `fields=None` (infers schema), `snapshot`, `dtype`, `mmap_path` (creates a new `memmap` file), `squeeze=True` (when `C == 1`), and `include_masks=True` (`ProjectedPanel` with `days`, `tickers`, `fields`, `present[T, N]`, `filled[T, N, C]`, `absent[T, N, C]`).
- **Caller order preserved**: keeps caller ticker order and repeated permanent IDs. Missing rows and degraded days yield `NaN`, `present=False`, `absent=True`.
- **Measured M5 performance**: `110.7 ms` for `300 x 5,000 x 10` panel projection.
- **Guard**: refuses segmented multi-value partitions unless reduced to scalar outputs first.

## 3. Layer 2 Existing Models & Operators

### A. Barra Decomposition (`quant_engine/operators/barra/`, LT-TC01)

- **Stage 0 persisted `DI-2` basis (`precompute_bases`)**: computes and persists immutable Parquet partitions (sorted IDs, `sqrt_w`, `Q`, weighted design, row norms, footer bindings) once per risk file day (`barra/basis` for `DEFAULT`, `barra/<REGION>/basis` for named markets). L2 reads the committed basis from two trading sessions before `DI`; missing/late/uncommitted basis triggers whole-group `FALLBACK` (`UNAVAILABLE` if no predecessor).
- **Regional binding (`configs/regions/`)**: `JP` (`BARRA_JPE4`, **63** factors), `TW` (`BARRA_TWE`, **61** factors), `CN` (`BARRA_CNE`, **47** factors). Ordered exposure columns are verified before projection and on persisted basis load.
- **L2 matrix-bundle policy**:
  - `decomp_mode`: `finite` (default; includes finite values including zero), `nonzero` (omits both signs of zero; `zero_output: preserve_zero|nan`), `padding` (fills missing cells with zero and projects the full legal risk axis together).
  - `bundle_mask`: `per_column` (default; groups identical valid masks for B2/B3) or `common_intersection` (uses rows valid across every column).
- **Numerical routes & safety**: `DIRECT`, `COMPLEMENT`, `SVD`, `HIGH_PRECISION`, `EMPTY`, `EXACT_ZERO`, `COLLINEAR_ZERO` (certified weighted residual `<= collinear_tol` clamped to exact zero with warning), `UNDERDETERMINED` (nonempty sample with `<= rank` rows yields all NaNs), `QUARANTINE` (fail closed; never hides rank loss with ill-conditioned Gram pseudoinverse).

```bash
python -m quant_engine barra residualize -c configs/barra/tiny.yaml --dry-run
python -m quant_engine barra dump -c configs/barra/tiny.yaml --dry-run
python -m quant_engine barra evaluate -c configs/barra/tiny.yaml --dry-run
```

### B. Combine Alphas with Ridge (`quant_engine/models/ridge/`, LT-TC02)

- **Expanding / rolling FIFO Gram**: maintains daily `J_t = Z^T W Z` (`Z = [X, 1, y]`) on common valid finite rows with `w > 0`; window updates use FIFO contribution-key add/remove (`S_new = S_old + sum(enter) - sum(leave)`) verified against canonical reduction (`atol=1e-8`, `rtol=1e-10`).
- **Schedule & multi-`lambda` `SeriesSpec`**: sum-loss, no intercept, `lambda` added once at Cholesky solve (`(G + lambda I) beta = h`). Multiple `SeriesSpec(mode, lam)` series (e.g., `expanding` and `rolling` across different `lambda` values) share the same daily `J_t`. `dev`/`realistic` profiles use **quarterly refit** (`refit_rule: calendar_quarter_end`, 5d label, clock gap 6, 512d warmup).
- **Inference isolation & `ModelPin`**: `infer` resolves the latest committed `ModelPin` via `ModelBook.model_for(series, use_day)`, never reads labels/weights/Gram, and falls back (`model_not_ready`) while a fit anchor is pending (`UNAVAILABLE` before the first anchor).

```bash
python -m quant_engine ridge fit -c configs/ridge/tiny.yaml --dry-run
python -m quant_engine ridge infer -c configs/ridge/tiny.yaml --dry-run
python -m quant_engine ridge run -c configs/ridge/tiny.yaml --dry-run
```

## 4. Extending with Future Models (Tree / MLP Roadmap)

Planned Layer 2 model packages reuse `quant_engine.lifecycle` (`Trainer` / `Predictor` / `ModelBook`):
- **Tree models** (CatBoost / XGBoost / LightGBM): expanding window with quarterly refit (`calendar_quarter_end`).
- **L3 MLP**: expanding window over L2 alpha signals.

Follow `docs/ARCHITECTURE_LAYERS.md` and the executable example in `tests/test_lifecycle.py`:

- Place the package under `quant_engine/models/<name>/` (Layer 2; automatically receives sibling isolation).
- Implement **`Trainer.fit(samples, request) -> Candidate`** (Polars frame round-tripping through Parquet) and **`Predictor.predict(features, model)`** (no Engine/store/training context; safe for concurrent inference).
- Pass both to `Lifecycle` with distinct series IDs and bound policy parameters. Use `run_full`, `run_incremental`, or `run_sharded` from `quant_engine.lifecycle`.
- Keep all shared pure helpers in Layer 0 (`quant_engine/utils/`); never import `models/ridge/` from a new model package.
- Never open label, weight, or `sample_day_training_only` families from feature groups or inference paths.

## Supplementary Wiki (Researcher Path)

Chinese walkthroughs (code + specs remain authoritative): `https://github.com/phantex94/longtable/wiki` (`Researcher-Ridge-Gram`, `Researcher-Check-and-Panel`).
