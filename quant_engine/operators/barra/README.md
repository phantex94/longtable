# quant_engine.operators.barra — LT-TC01 Barra residualization

Prepared Barra residualization on the core Engine (`quant_engine.api`). Pure Python: NumPy, Polars, Dask,
mpmath (80-digit route). Every run parameter comes from one YAML config (`configs/barra/*.yaml`).
The operator (`basis.py`, `basis_store.py`, `kernel.py`, `operator.py`, `config.py`) lives here; run, evaluate, benchmark,
dump and acceptance harnesses live in Layer 3 under `quant_engine/eval/barra/`.

## Interface

```python
from quant_engine.operators.barra.config import load_config          # YAML -> frozen BarraConfig (ConfigError on mistakes)
from quant_engine.eval.barra.pipeline import run_barra, run_days, run_dask, evaluate, benchmark
from quant_engine.utils.comparison import compare_stores
from quant_engine.operators.barra import BarraRunner, barra_spec, residualize, prepare_basis, Policy, FactorCache

summary = run_barra(load_config("configs/barra/tiny.yaml"))   # tables + timings + parity in config.out_dir
```

| Function | Does |
|---|---|
| `load_config(path)` / `parse_config(dict)` | validate every field (unknown keys refused, dotted names in errors) |
| `run_days(fixture, store, days, path=, policy=, shape=, block_days=)` | one path (B0..B3) over use_days through `Engine` with calendar-month/block Polars preload and atomic `commit_batch` (PIT, fallback, commit) |
| `run_dask(client, fixture, store, shard_days=, ...)` | B4: B3 per date block in Dask worker processes; tasks return small summaries only |
| `evaluate(config)` | error table per published column vs stored-Q_I SVD and raw SX_I WLS + route table per day |
| `benchmark(config)` | paired timings (warm-up + repetitions, paths interleaved), restart / incremental / Dask parity vs B3 |
| `run_barra(config)` | all of the above, written to `config.out_dir` |

CLI actions `barra residualize`, `barra dump` and `barra evaluate` (= `run_barra`, writes `out_dir`) take the
Barra YAML. Its optional `run:` block names variant, path, store and dump file. B2 and B3 share
one semantic operator version. A replay keeps the original execution evidence. `dump` selects
the requested group, snapshot and actual route from the `barra_route` artifact or historical
version suffix. It preserves the path-specific export label and enforces unique
`(use_day, instrument_id)` pairs. Fixture reuse compares generator, seed, shape, scenario, masks, and Data Family / dataset registry
directly (`fixture_spec.json`) and allocates a sibling snapshot directory on mismatch without overwriting prior fixtures.
Many Barra groups on one Engine (shared basis, one store) are the alpha book in `quant_engine/book.py`.

Acceptance: `python -m quant_engine.acceptance --profile tiny|dev --case barra [--config ...]` runs
the full `tests/barra/` directory, including the safety regressions, at that profile, then `run_barra`, and writes
`correctness.csv`, `run_manifest.json`, `test_log.txt`.

## Regional execution

Use `python -m quant_engine guide regions` to inspect the example contracts. The registry pairs
each region with one model ID, an ordered list of factor names and the exposure, weight and
basis families. Choose a fixture with matching committed partitions and its session calendar.
The following function accepts a fixture directory and store base as paths, an L1 `Alpha` class,
its template `AlphaMeta` and a trading date. Reuse the class and template across markets.

```python
from quant_engine.access import FamilyRegistry
from quant_engine.api import (Calendar, Catalog, Dag, Engine, OutputStore, load_region,
                              region_store_root, run_use_day)
from quant_engine.operators.barra import BarraRunner, barra_neutralize_spec, precompute_bases
from quant_engine.utils.execution import release_engine


def neutralize_day(root, store, region, alpha_cls, template, di):
    market = load_region(region)
    families = FamilyRegistry.load("configs/families")
    catalog = Catalog(root, families)
    calendar = Calendar.from_json(root / market.calendar)
    risk_day = calendar.prev_td(di, 2)
    precompute_bases(catalog, calendar, risk_day, risk_day, region_spec=market)
    runner = BarraRunner(region_spec=market)
    parent = alpha_cls(template.bind_region(region)).spec(families)
    child = barra_neutralize_spec(families, runner, parent)
    output = OutputStore(region_store_root(store, region))
    engine = Engine(catalog, calendar, Dag((parent, child)), output, region_spec=market)
    try:
        return run_use_day(engine, di)[child.name]
    finally:
        release_engine(engine)
```

For raw L1 residualization, `barra_spec(families, runner, m=2)` gets its factor count and
column order from the same declaration. The synthetic `DEFAULT` profile takes an explicit
`p` and uses `x_00`, `x_01`, … . Named profiles verify all exposure value columns before
projection, then verify the persisted design columns and footer on load. Extra, missing or
reordered factors stop publication or quarantine the group. The basis identity, day report,
receipt and fallback warning identify the region, model ID and factor count.

## Daily basis and L2 bundles

Stage 0 runs once per **risk file day**. This example uses the tiny profile and
an engine-owned fixture. Run it from the project root with the same single-thread
environment as the engine. The effective L2 `decomp_mode` is part of the readable
[alpha identity](../../README.md#inspect-alpha-identities-and-receipts). The same L1
group can feed separate finite, nonzero and padding runs under one store. Use
`store.receipt(group, day, snapshot, decomp_mode="nonzero")` to select one. Other
policy edits under the same identity still raise `CONTENT_CONFLICT`.

```python
from quant_engine.access import FamilyRegistry
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, run_use_day
from quant_engine.eval.barra.pipeline import fixture, use_days
from quant_engine.operators.barra import (
    BarraRunner, barra_neutralize_spec, barra_spec, precompute_bases,
)
from quant_engine.operators.barra.config import load_config
from quant_engine.utils.execution import release_engine

cfg = load_config("configs/barra/tiny.yaml")
root = fixture(cfg, cfg.variants[0])
families = FamilyRegistry.load("configs/families")
catalog = Catalog(root, families)
calendar = Calendar.from_json(root / "calendar.json")
days = use_days(root)
precompute_bases(catalog, calendar, calendar.prev_td(days[0], 1),
                 calendar.prev_td(days[-1], 1), p=cfg.shape["p"], policy=cfg.policy)

runner = BarraRunner(policy=cfg.policy)
parent = barra_spec(families, runner, p=cfg.shape["p"], m=cfg.shape["m"])
child = barra_neutralize_spec(families, runner, parent)
engine = Engine(catalog, calendar, Dag((parent, child)), OutputStore(cfg.work_dir / "neutral"))
try:
    receipts = run_use_day(engine, days[1])
    print(receipts[child.name].source_file_days)
finally:
    release_engine(engine)
```

Replace `parent` with any ordinary L1 matrix spec. The child inherits its column
names and ordering. Pass one runner to all groups in a worker. Read each report
from `runner.group_reports[(child.name, di.isoformat())]`. The existing
`runner.reports[di.isoformat()]` returns the last group computed that day.

- Stage 0 takes an inclusive date range. For each session it resolves exposure
  and weight through the calendar, catalog and row-level cutoff of the next
  session. That cutoff becomes the historical basis availability time. A missing
  input stops publication at that day. Earlier commits remain valid.
- Each immutable Parquet partition stores sorted IDs, positive square-root
  weights, Q, the weighted design and row norms. Footer metadata binds G0,
  singular value ratios, rank, route, orthogonality defect, threshold and both
  source snapshots. The writer syncs the file before appending to
  `partitions.jsonl`. Repeating the same request reuses matching content.
  A different design or rank threshold requires another input snapshot.
  `precompute_bases` returns the same identities exposed by `load_basis`.
  Each identity includes the catalog snapshot, basis partition, exposure and
  weight revisions, and rank threshold. Direct kernel calls and the runner
  can therefore share a factor cache across input snapshots.
- L1 keeps its existing shift-zero exposure and weight reads. A visible basis
  with matching inputs saves the SVD. Without one the runner prepares it inline.
- L2 requires the committed basis (`barra/basis` for `DEFAULT`, `barra/JP/basis` for JP) from two trading sessions
  before DI and reads the parent at DI. A missing, late or uncommitted basis
  causes whole-group fallback. The first group with no legal predecessor is
  `UNAVAILABLE`. A partial axis or inconsistent payload is quarantined.
- L2 applies the parent series' `effective_valid` mask before decomposition.
  The default observed sample excludes upstream fills, including zero fills.
  Finite and nonzero modes preserve the parent's committed rows and structural
  absence flags, even when every field is absent. Padding treats ineligible
  cells as missing and emits the complete legal risk axis. An empty risk axis
  produces a zero-row snapshot with a string `use_day` and a receipt in the dump.

## Optional policy fields

| YAML field | Default | Behavior |
|---|---|---|
| `decomp_mode` | `finite` | Include finite values, including zero. `nonzero` omits both signs of zero. `padding` fills missing cells with zero and projects the entire legal risk axis together. |
| `zero_output` | `preserve_zero` | In nonzero mode return zero at excluded zero cells, or set `nan` to leave them missing. |
| `mask_back_padded` | `false` | Keep padded residuals for full-axis neutrality. Setting this to true hides those residuals and can restore factor exposure on the remaining rows. |
| `bundle_mask` | `per_column` | Group identical valid masks for B2/B3. `common_intersection` uses rows valid in every column. Padding already gives every column the full axis. |
| `collinear_tol` | `1.0e-12` | Clamp a certified weighted residual with norm at most this fraction of the weighted signal norm to exact zero. |

Each column is normalized by its maximum absolute eligible value before weighting
and returned in its original units. A nonempty sample with at most the full basis
rank in rows yields `UNDERDETERMINED` and all NaNs, including excluded zeros.
A collinear signal yields `COLLINEAR_ZERO` and a Loguru warning.
If a Gram solve's error bound overlaps the clamp threshold, the kernel
rechecks the affected columns with SVD of the masked Q. Removing a high-leverage
row can amplify rounding already present in Q. For small residuals just above
the threshold, the stored weighted design can confirm a zero only when the
masked ranks agree, the raw projection plus its error is below the threshold,
and the zero result still passes both forward-error budgets.
Reports include `n_excluded`, `n_padded` and `r2_explained`. Day counts sum
excluded and padded cells across the matrix. Receipt bindings, export checks
and factor-cache keys distinguish policies.

The A12 access comparison holds the calculation fixed at the archived revision's
contract. For pre-bundle revisions it replays the original unscaled finite-only L1
solve and route schema on both access implementations. The parity report records
`barra_contract`. This comparison uses zero tolerance. The Barra suite separately
checks the current masks, numerical guards and persisted data against independent
weighted solves.

## L1 data flow for one use_day
1. `barra_spec` is an L1 output group over `barra/exposure`, `barra/weight`, `barra/raw_alpha`
   (alpha_offset 1, shift from the Data Families in `configs/families`). `BarraAlpha` reads them through
   `ctx.read` / `ctx.align(coverage="union")` (LT-003); the context axis is the union of their ids.
   Missing / late / uncommitted latest partition of any of the three → whole group FALLBACK (core planner).
2. Visible negative weights in `barra/weight` (even on instruments absent from `barra/exposure`) are rejected before
   coverage filtering (`QUARANTINED`, `negative_weight`). Legal risk axis = rows in exposure and weight, finite
   exposures, w > 0. Inf or duplicate id → QUARANTINED.
3. Path `B0` branches before basis construction and runs `reference/oracles.py:raw_wls_residual` directly (zero basis
   builds, zero `basis_ms`, immune to basis rank refusals). For `B1..B3`, `prepare_basis` runs thin SVD of sqrt(w) X;
   rank `sigma_j > rcond * sigma_max`; ratios in `[rcond/100, 1e-4)` are not settled in float64 → 80-digit SVD within
   the cap (A.size <= 13000, p <= 16) else QUARANTINE (`basis_rank_unsettled`). G0 = QᵀQ is computed, not assumed.
   Inline identity = input snapshot label + use_day + exposure / weight snapshot ids + axis size + exact policy label; a cached
   basis is reused only if its axis ids, exposures and weights are equal in content (else `content_conflict`). A runner keeps up to
   eight inline bases, eight persisted bases and 256 factors.
4. For the default finite policy, `residualize` works per alpha mask.
   - B1: per column, gather Q_I, direct Gram; B2: exact packed-mask groups, one factor per group, multi-RHS;
     B3: groups with coverage >= `policy.dense_coverage` use H = QᵀZ0 (one GEMM, zero only in a scratch RHS),
     complement Gram G0 - Q_CᵀQ_C and one projection GEMM; sparser groups use the B2 compact route.
   - A Gram route is tried only if its eigen spectrum (with a rounding margin) has lambda_min >= 1e-8 lambda_max;
     every published column needs `certificate <= 0.1 * budget` (weighted and raw, 1e-8 each, computed from QᵀI r
     recomputed directly) AND normalized raw exposure `||A_Iᵀ r|| / (||A_I||_F max(||z||, 1e-30)) <= 0.1 * weighted_budget`.
     Otherwise SVD of Q_I, then 80 digits, then QUARANTINE. When `Q_I` is zero while the raw weighted design `A_I` on
     the masked rows is non-zero (lost risk direction), the column is QUARANTINED rather than published as `EXACT_ZERO`.
   - EMPTY (no valid row) and EXACT_ZERO (genuinely zero raw design on the masked rows: residual = alpha) are explicit
     column routes.
5. Finite and nonzero return alpha ids with NaN outside the risk axis. Padding returns the complete risk axis. Any QUARANTINE column → the whole
   group is QUARANTINED with the column evidence (fail closed).
6. `run_days` commits each computed day's per-column route / rank / certificate table as a `barra_route`
   artifact next to the receipt, so EMPTY / EXACT_ZERO / QUARANTINE stay distinguishable from source nulls.
7. The factor cache key is (basis identity, rank, mode, exact packed mask bytes, length, policy label): no cross-day,
   cross-weight-version or cross-policy reuse.

## Route vocabulary
`DIRECT`, `COMPLEMENT`, `SVD`, `HIGH_PRECISION`, `EMPTY`, `EXACT_ZERO`, `COLLINEAR_ZERO`, `UNDERDETERMINED`, `QUARANTINE` (per column, in `routes.csv` and
`DayReport.columns`). B0 is the independent raw oracle path (`reference/oracles.py`, per column raw SX_I SVD).

## Evidence files (`results/barra/<profile>/`)
`correctness.csv` (B rows), `errors_summary.csv` (per variant × path × route), `errors.csv` (per column; tiny only,
dev detail stays in the gitignored work_dir), `routes.csv` (per day status incl. QUARANTINED / FALLBACK days, route / mask-group / factor counts; `route_totals` in bench_manifest count columns of computed days only),
`timings.csv` (every timed run, template columns), `timings_summary.csv` (P50/P95), `parity.json`,
`barra_parity_<profile>.json` (B11 test), `bench_manifest.json`, `run_manifest.json`, `test_log.txt`.
`numeric_tolerance` retains both `Q_I` and raw `SX_I` rank reports and passes only if every published column is within
budget of the Q_I SVD with an equal mask, within budget of raw SX_I WLS wherever the two rank contracts agree, and
within `weighted_budget` on normalized raw exposure `raw_exposure_rel`.
