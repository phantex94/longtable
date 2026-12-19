# quant_engine.operators.multivalue — TC04 analyst EPS multi-value case

Proves what the matrix form cannot give: one instrument holds 0..N values at once (analyst EPS forecasts:
3 today, 5 tomorrow, none the day after). The raw records travel through PIT and alignment as a
`SegmentedBlock` (values + offsets, LT-001 §6.1) and every alpha picks its own aggregation downstream.

| Group | Level | Alpha file | What it does |
|---|---|---|---|
| `mv_active` | L1 | `alphas/multivalue/mv_active.{py,json}` | `ActiveSet`: as-of active set of `analyst/eps` (latest revision per instrument × analyst × fiscal period, within `staleness_days`), committed raw — one row per forecast |
| `mv_direct` | L1 | `alphas/multivalue/mv_direct.{py,json}` | `DirectAggregate`: aggregates read straight from the family |
| `mv_agg` | L2 | `alphas/multivalue/mv_agg.{py,json}` | `UpstreamAggregate`: the same aggregates on the segmented `mv_active` (equal to `mv_direct`) |
| `mv_spread` | L3 | `alphas/multivalue/mv_spread.{py,json}` | `Spread`: `mean - median` of `mv_agg` |

Aggregates (`case.AGGREGATES`, each output `{how, field, fiscal}`): `count` (rows, 0 is a value), `mean`,
`median`, `dispersion` (sample std, ddof 1), `latest` (most recently known finite value), or
`custom:<module>:<function>` (gets one instrument's finite values; e.g. `alphas:trimmed_mean`); `fiscal: fy1|fy2`
keeps `fiscal_period == year(data_day) + 0|1`. Output rows = symbol master universe (`anchor`).

The operator, alpha loader and configuration (`case.py`, `alphas.py`, `config.py`) live here; pipeline,
latency and acceptance live in Layer 3 under `quant_engine/eval/multivalue/`.

Parameters come from YAML (`configs/multivalue/{tiny,dev,realistic}.yaml`, validated by `config.load_config`;
every error names the file and key, and a lookback too short for `staleness_days` is refused). The functions of
`quant_engine.eval.multivalue.pipeline` take that config object: `prepare(cfg)` (verifies generator, seed, shape,
scenario, masks and family registry directly before reuse, allocating a new readable sibling snapshot on mismatch),
`run(cfg)` (all use days, `run.mode` full / incremental / sharded Dask date blocks),
`daily(cfg, day)` (one incremental use_day on the existing store). Temporal checks quarantine
impossible timestamps (`event_time > available_time` or `event_day > file_day`) and enforce economic-time
and knowledge bounds before selecting the latest revision. The M tests read `QE_MULTIVALUE_CONFIG` (default
tiny), so `QE_MULTIVALUE_CONFIG=configs/multivalue/dev.yaml pytest tests/multivalue` runs the same checks at
dev size.

Wiring: `case.case_engine(fixture, store, CaseParams(lookback, staleness_days, fields, aggregates, shift))`;
`case.run_days` is the Dask date-block task. Mock data: `python mock/tc04.py --out <dir> --profile tiny`.
Tests: `tests/multivalue/` (M-01..M-06, independent oracle `tests/multivalue/oracle.py`).

## Commands

```bash
python -m quant_engine multivalue prepare -c configs/multivalue/tiny.yaml   # mock fixture (fixed seed), reused when complete
python -m quant_engine multivalue run -c configs/multivalue/tiny.yaml       # every use_day of the four groups (run.mode)
python -m quant_engine multivalue daily -c configs/multivalue/tiny.yaml --date 2021-01-04   # one incremental use_day
python -m quant_engine multivalue latency -c configs/multivalue/tiny.yaml   # M-07 latency -> results/multivalue/tiny
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml           # includes the multivalue case (key `multivalue:`)
```

`latency` (M-07, `quant_engine/eval/multivalue/latency.py`): a base store holds every use_day before the timed day (untimed copy per
repetition); each run opens a fresh engine and updates one use_day of all four groups, in process (`single`) and
as `multivalue daily` in a new interpreter (`fresh_process`). Stages are the exclusive Stopwatch sections of the
engine ledger (`utils.environment.STAGES`: open, prepare, plan, preflight, read, align, kernel, frame, write, verify, commit,
fsync, receipt_index, output_read); `other_ms` is what no section covers. Memory columns separate driver live
RSS (`driver_rss_mb`), driver cumulative peak (`driver_peak_rss_mb`), child-worker peak collected inside the
subprocess (`worker_peak_rss_mb`), and `aggregate_rss_mb`, tagged by `rss_scope`. The acceptance case
(`quant_engine/eval/multivalue/acceptance.py`) clears stale run outputs, runs `tests/multivalue` at the YAML's size (`QE_MULTIVALUE_CONFIG`),
requires a fresh latency measurement (failing M-07 and retaining the cause on any exception), and writes
`correctness.csv` (M-05 / M-06 carry tolerance and bitwise separately), `run_manifest.json`, the m*.json evidence
and the latency table under `out_dir` (local only; the numbers go to results/REPORT.md).
