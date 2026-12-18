# quant_engine.ridge — LT-TC02 Rolling / Expanding WLS Ridge (alpha L1 → L2 → L3)

Pure Python (NumPy, SciPy, Polars, Dask, pyarrow); no compiled extensions. Every run parameter comes from
one YAML file under `configs/ridge/`, loaded and validated by `load_config`: `fixture`, `out`, `inputs`
(Data Family folder `config/families` and the pv/alt/label/weight families), `profile` (mirrors `config/lab.json`, checked by a
test), `series` (window mode + λ), `run` (mode, workers, shard_days, scheduler, seed) and `bench`. Users run it through
the one CLI (`python -m quant_engine ridge fit|infer|run -c configs/ridge/tiny.yaml`); the functions below take the config object.

```python
from quant_engine.ridge import load_config, run_pipeline
cfg = load_config("configs/ridge/tiny.yaml")      # ConfigError names the file and key on any problem
summary = run_pipeline(cfg)                       # run.mode: full | incremental | sharded
```

## Data flow (one frozen fixture, one output root)

| Lane | Function | Reads | Writes (`<out>/alpha`, `<out>/ridge`) |
|---|---|---|---|
| L1 | `run_l1` | raw `ridge/raw/pv` (shift 0), `ridge/raw/alt` (shift 1) through the core `Engine` and `ctx.read` | L1 LongTable `l1_pv`, `l1_alt` (passthrough of the declared columns) |
| J_t prepare | `RidgeLab.day_input`, `prepare` | committed L1 at `next_td(t)`, label/weight of `t` as known at the fit cutoff | `ridge_daily_stats` keyed `<t>:label=<rev>:weight=<rev>` under the feature-spec id |
| fit | `RidgeLab.fit_day`, `attempt`, `run_fits` | daily stats (cache) or raw (cold), previous checkpoint | in this order: `ridge_checkpoint` (`j_flat`, keys), `ridge_model` (candidate), `ridge_pin`, then `ridge_fit_attempt` as the commit marker; a crash before the marker is redone idempotently |
| infer | `run_infer` (L2 operator `ridge_l2_infer`, L3 `ridge_l3_mean`) | same-use_day L1, fit attempts, pins, coefficients | L2 `l2_<series>` (`pred`), L3 `l3_combo` (`final`) |

`run_full`, `run_incremental` and `run_sharded` (Dask date shards in random order: L1 and J_t prepare in
parallel, fits in date order, infer in parallel; each Dask task rebuilds the lab from `RidgeLab.spec()`) call
the same functions; their outputs are compared in R11. Every lane returns its measured I/O (`io_counts`).

## Rules the code enforces
- **Reads** go through the LT-003 access layer: L1/L2/L3 are `Alpha` subclasses (`L1Passthrough`, `L2Infer`,
  `L3Mean`) reading with `ctx.read` / `ctx.align(coverage="left")`; training rows (label, weight, committed L1)
  are one `AlphaContext` aligned on the label rows. Default `inputs.sample_policy: observed`, `feature_fill: null`
  (nothing filled, unchanged J_t); `include_filled` + a numeric `feature_fill` lets label rows whose L1 features
  are absent or null enter J_t with that value (the spec id then carries the policy, so caches never mix). One output root holds one spec: a lab on a
  root that already holds daily stats or checkpoints of another spec refuses with `content_conflict`.
- **J_t** = ZᵀWZ, Z = [X, 1, y] in the fixed feature order, on rows where every feature, y and w are finite and
  w > 0. Negative weight or inf is a refusal, never a missing row. `n_used` is stored next to J.
- **Clock**: anchor a (model use_day), c = prev_td(a, 1), e = prev_td(c, gap). Expanding = [T0, e];
  rolling = [prev_td(e, L-1), e], and no rolling fit until L sessions exist (the window is never shortened).
  Tiny anchors every `refit_every` sessions after `warmup`; dev uses calendar-quarter ends after 512 sessions.
- **Training day state** at the fit cutoff: `use`; `excluded` when an L1 feature day is not FRESH (calendar
  slot kept); `blocking` for a label/weight that is missing, not yet available, corrupt or invalid. Any
  blocking day means no candidate: the attempt is recorded BLOCKED and retried at each following DI until the
  next anchor.
- **Window update**: S_new = S_old + Σ enter − Σ leave over contribution keys (a revised label enters as a new
  key, the version that entered leaves). The solve uses the canonical reduction (days ascending within a
  month, months ascending, month packs used only when their key list matches); drift vs. the incremental S
  must stay within atol 1e-8 / rtol 1e-10.
- **Solve**: (G + λI)β = h by Cholesky, λ added once, sum-loss, no intercept; refused if asymmetric, not PD or
  relative residual > 1e-10. λ shares the same J_t.
- **Pin**: a fit at anchor a completing at DI x pins the model from use_day x (`actual_publish_time` =
  cutoff(x)). Infer at use_day d uses the pin of the latest anchor ≤ d; while that anchor is pending the L2
  group falls back (`model_not_ready`), before the first anchor it is UNAVAILABLE. Infer reads no label, weight
  or Gram and never fits; a missing attempt record is a hard error (lane ordering bug).
- **L3** is the declared equal-weight mean of the L2 series at the same use_day.

## Files
`kernel.py` numerics · `series.py` profile, schedule, windows · `lab.py` lanes and run modes ·
`config.py` YAML loader · `bench.py` measured timings R0..R4 · `acceptance.py` the `--case ridge` acceptance.

## Acceptance
`python -m quant_engine.acceptance --case ridge --profile tiny|dev [--no-timings]` runs `tests/ridge`
(R01..R14 and the ridge variants of T-09/T-10/T-14) at that profile and writes `results/ridge/<profile>/`:
`correctness.csv`, `timings.csv` (one row per timed run; unmeasured fields blank), `timings_summary.json`
(P50/P95 per path), `run_manifest.json`, `test_log.txt` and the `r*.json` evidence files.
