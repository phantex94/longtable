"""TC03 A10 (cache off / cold / warm / full / incremental / shuffled / Dask shards agree), A11 (whole-group
fallback through the access layer), A12 (Barra observed sample, Ridge sample policy) on the shared path."""
from __future__ import annotations

import random
from datetime import date
from pathlib import Path

import dask
import numpy as np
import pytest

from quant_engine.eval.access.parity import compare_store
from quant_engine.api import Reason, Status, run_use_day
from reference.oracles import raw_daily_statistic, raw_wls_residual

from . import oracle
from .helpers import plan_ctx, probe_meta
from .tc03_alphas import TC03_SET, run_days, tc03_engine, window_meta

DAYS = slice(4, 29)


def _days(root) -> list[date]:
    return oracle.sessions(root)[DAYS]


@pytest.mark.acceptance("A10")
@pytest.mark.slow
def test_a10_every_run_mode_commits_the_same(tc03_root, tmp_path, access_evidence):
    days = _days(tc03_root)
    stores = {}

    def full(name, **kw):
        eng = tc03_engine(tc03_root, tmp_path / name, **kw)
        for d in days:
            run_use_day(eng, d)
        stores[name] = eng
        return eng
    base = full("full_warm")
    full("cache_off", cache=False)
    full("small_budget", raw_budget_mb=0.01, map_budget_mb=0.01, block_budget_mb=0.01)
    warm = tc03_engine(tc03_root, tmp_path / "warm_rings", access=base.access)      # rings already hot
    for d in days:
        run_use_day(warm, d)
    for d in days:                                                                 # incremental: cold process per day
        run_use_day(tc03_engine(tc03_root, tmp_path / "incremental"), d)
    shuffled = tc03_engine(tc03_root, tmp_path / "shuffled")
    for d in random.Random(10).sample(days, len(days)):
        run_use_day(shuffled, d)
    iso = [d.isoformat() for d in days]
    for name, shard in (("dask_1day", 1), ("dask_7day", 7)):
        blocks = [iso[i:i + shard] for i in range(0, len(iso), shard)]
        random.Random(shard).shuffle(blocks)
        dask.compute(*[dask.delayed(run_days)(str(tc03_root), str(tmp_path / name), b) for b in blocks],
                     scheduler="processes", num_workers=4)
    modes = ["cache_off", "small_budget", "warm_rings", "incremental", "shuffled", "dask_1day", "dask_7day"]
    report = {m: compare_store(tmp_path / "full_warm", tmp_path / m) for m in modes}
    for m, r in report.items():
        assert r["receipts"] == len(days) * len(TC03_SET), m
        assert r["semantic_exact"] and r["mask_exact"] and r["bitwise_equal"], (m, r["differences"])
    statuses = {}
    for r in base.store.receipts():
        statuses[r.status.value] = statuses.get(r.status.value, 0) + 1
    assert statuses.get("FALLBACK") and statuses.get("FRESH")
    access_evidence("a10_run_modes.json", {"reference": "full_warm (one engine, rings on, date order)",
                                           "use_days": [days[0], days[-1]], "alphas": [m.name for m in TC03_SET],
                                           "statuses": statuses, "modes": report,
                                           "full_warm_access": base.access.snapshot_stats()})


@pytest.mark.acceptance("A11")
def test_a11_whole_group_fallback_and_legal_absence(tc03_root, tmp_path, access_evidence):
    S = oracle.sessions(tc03_root)
    metas = (window_meta("flow_union_zero", [("tc03/market", ("close",), 1), ("tc03/flow", ("net_flow",), 1)]),
             window_meta("asof_only", [("tc03/fundamental", ("eps",), 1)]))
    eng = tc03_engine(tc03_root, tmp_path / "out", metas=metas)
    got = {}
    for i in range(2, 29):
        for name, r in run_use_day(eng, S[i]).items():
            got[(name, i)] = r
    flow = {i: got[("flow_union_zero", i)] for i in range(2, 29)}
    # flow file day = data day (shift 0): missing S[8], corrupt S[12], late S[16] -> DI S[9], S[13], S[17]
    expect = {9: Reason.MISSING_PARTITION, 13: Reason.CORRUPT_PARTITION, 17: Reason.NOT_AVAILABLE_AT_CUTOFF}
    for i, reason in expect.items():
        r = flow[i]
        assert r.status == Status.FALLBACK and r.fallback_reason == reason.value and r.fallback_depth == 1
        assert r.resolved_di == S[i - 1].isoformat()                 # whole group carried, fill 0 did not bypass it
        assert eng.store.read(r).drop("use_day").equals(eng.store.read(flow[i - 1]).drop("use_day"))
    empty = flow[21]                                                 # complete empty snapshot of S[20]: legal
    assert empty.status == Status.FRESH
    frame = eng.store.read(empty)
    market = oracle.daily(tc03_root, "tc03/market", S[20], eng.calendar.cutoff(S[21]), ("close",))
    assert frame["instrument_id"].to_list() == sorted(market) and frame.height > 0   # rows: market only
    # the sparse family has no file on most days; that is a carry-in, never a fallback
    asof = [got[("asof_only", i)] for i in range(3, 29)]
    assert all(r.status == Status.FRESH for r in asof)
    # replay: an older DI after newer revisions are cached in the same rings equals a cold run
    warm_acc = eng.access
    meta = probe_meta(("tc03/fundamental", ("eps",), 3))
    hot = plan_ctx(tc03_root, meta, S[7], warm_acc)[1].read("tc03/fundamental.eps", lookback=3)
    cold = plan_ctx(tc03_root, meta, S[7])[1].read("tc03/fundamental.eps", lookback=3)
    def by_id(s):
        return {(t, int(i)): repr(float(s.values[t, k, 0])) for t in range(len(s.dates))
                for k, i in enumerate(s.axis.ids) if s.key_coverage[t, k]}
    assert by_id(hot) == by_id(cold)
    access_evidence("a11_fallback.json", {
        "flow_union_zero": {S[i].isoformat(): {"status": r.status.value, "reason": r.fallback_reason,
                                               "resolved_di": r.resolved_di} for i, r in flow.items()},
        "asof_only_statuses": sorted({r.status.value for r in asof})})


@pytest.mark.acceptance("A12", variant="barra")
def test_a12_barra_orthogonal_on_observed_sample(tmp_path):
    """Barra through ctx: residual orthogonal to the weighted exposures on its observed valid sample only."""
    from tests.barra.helpers import generate, run
    fx = generate(tmp_path / "fx", mask_case="independent", coverage=0.6)
    res = run(fx, tmp_path / "store", keep_arrays=True)
    checked = 0
    for day, rep in res.reports.items():
        a = rep.arrays
        x, w, y, r = a["x"], a["w"], a["y"], a["residual"]
        for j in range(y.shape[1]):
            ok = np.isfinite(y[:, j])
            assert np.isnan(r[~ok, j]).all()                       # no filled sample: missing alpha stays missing
            if ok.sum() <= x.shape[1]:
                continue
            ref = raw_wls_residual(x, w, y[:, j])
            np.testing.assert_allclose(r[ok, j], ref.residual[ok], atol=1e-8, rtol=0)
            g = (x[ok] * w[ok, None]).T @ r[ok, j]
            assert np.abs(g).max() <= 1e-8 * max(1.0, np.abs(x[ok] * w[ok, None]).sum() * np.abs(y[ok, j]).max())
            checked += 1
    assert checked > 0


@pytest.mark.acceptance("A12", variant="ridge_sample_policy")
def test_a12_ridge_sample_policy_decides_filled_rows(tmp_path):
    """RidgeLab J_t: 'observed' uses common observed rows; a declared include_filled + feature_fill adds the
    label rows whose committed L1 features are absent, filled with that value (TC02 raw oracle on both)."""
    from tests.fixtures import generate
    from quant_engine.models.ridge import load_config
    from quant_engine.models.ridge.config import ConfigError, parse_config
    from quant_engine.models.ridge.lab import RidgeLab, run_l1
    import yaml
    root_dir = Path(__file__).resolve().parents[2]
    root = generate(tmp_path / "ridge_tiny_base", "ridge", "base")
    cfg = load_config(root_dir / "configs" / "ridge" / "tiny.yaml", base=root_dir)
    raw = yaml.safe_load((root_dir / "configs" / "ridge" / "tiny.yaml").read_text())
    raw["inputs"]["sample_policy"] = "include_filled"
    with pytest.raises(ConfigError, match="feature_fill"):
        parse_config(raw, Path("tiny.yaml"), root_dir)
    raw["inputs"]["feature_fill"] = 0.0
    filled_cfg = parse_config(raw, Path("tiny.yaml"), root_dir)
    assert filled_cfg.profile.spec_id != cfg.profile.spec_id                  # never mixed in one J_t cache
    labs = {}
    for name, c in (("observed", cfg), ("include_filled", filled_cfg)):
        lab = RidgeLab(root, tmp_path / name, c.profile, c.series)
        run_l1(lab, lab.use_days)
        labs[name] = lab
    checked = 0
    for t in labs["observed"].use_days[3:10]:
        eng = labs["observed"].engine()
        feature_day = eng.calendar.next_td(t, 1)
        cutoff = eng.calendar.cutoff(eng.calendar.next_td(t, 6))
        plans = tuple(eng.planner.resolve(n, feature_day) for n in ("l1_pv", "l1_alt"))
        from quant_engine.api import resolve_training_day
        need = resolve_training_day(t, cfg.profile.inputs.label, cfg.profile.inputs.weight, eng.catalog,
                                    eng.calendar, cutoff, feature_plans=plans)
        if need.status != Status.FRESH:
            continue
        x0, y0, w0 = labs["observed"].training_rows(eng, need, feature_day)
        x1, y1, w1 = labs["include_filled"].training_rows(labs["include_filled"].engine(), need, feature_day)
        np.testing.assert_array_equal(y0, y1)
        np.testing.assert_array_equal(w0, w1)
        absent = np.isnan(x0)
        assert (x1[absent] == 0.0).all() and np.array_equal(x1[~absent], x0[~absent])
        ns = []
        for x in (x0, x1):
            j, n = raw_daily_statistic(x, y0, w0)
            ns.append(n)
            from quant_engine.models.ridge.kernel import daily_gram
            jj, nn, _ = daily_gram(x, y0, w0)
            np.testing.assert_allclose(jj, j, rtol=1e-12, atol=1e-10)
            assert nn == n
        assert ns[1] >= ns[0]
        checked += int(ns[1] > ns[0])
    assert checked > 0                                                          # filled rows really occurred


@pytest.mark.acceptance("A13", variant="stage_timings")
@pytest.mark.slow
def test_a13_stage_timings_cold_warm_fixed_input(tc03_root, tmp_path, access_evidence):
    """Fixed TC03 input, one process: scan / layout / map / gather / align / operator / commit ms, I/O and maps."""
    import os
    import platform
    import resource
    import time
    days = _days(tc03_root)
    out = {}
    cold = tc03_engine(tc03_root, tmp_path / "cold")
    for label in ("cold", "warm"):          # warm: a new store on the rings the cold run filled
        eng = cold if label == "cold" else tc03_engine(tc03_root, tmp_path / "warm", access=cold.data_access())
        before = eng.data_access().snapshot_stats()
        t0 = time.perf_counter()
        for d in days:
            run_use_day(eng, d)
        wall = time.perf_counter() - t0
        after = eng.data_access().snapshot_stats()
        stage = {"load_ms": 0.0, "kernel_ms": 0.0, "commit_ms": 0.0}
        for row in eng.stage_ms:
            for k in stage:
                stage[k] += row.get(k, 0.0)
        out[label] = {"wall_s": round(wall, 4), **{k: round(v, 3) for k, v in stage.items()},
                      **{k: round(after[k] - before[k], 3) for k in after if isinstance(after[k], (int, float))}}
    assert out["warm"]["opens"] < out["cold"]["opens"] and out["warm"]["map_builds"] <= out["cold"]["map_builds"]
    t0 = time.perf_counter()
    iso = [d.isoformat() for d in days]
    blocks = [iso[i:i + 5] for i in range(0, len(iso), 5)]
    results = dask.compute(*[dask.delayed(run_days)(str(tc03_root), str(tmp_path / "dask"), b) for b in blocks],
                           scheduler="processes", num_workers=4)
    out["dask_processes_4"] = {"wall_s": round(time.perf_counter() - t0, 4), "tasks": len(blocks),
                               "returned": "statuses only", "result_entries": sum(len(r) for r in results)}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    access_evidence("a13_stage_timings.json", {
        "input": "mock/tc03.py seed 261218, 40 tickers, 30 sessions", "alphas": [m.name for m in TC03_SET],
        "use_days": len(days), "peak_rss_mb_test_process": round(peak / 2**20 if platform.system() == "Darwin"
                                                                 else peak / 2**10, 1),
        "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")},
        "cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(), "runs": out,
        "note": "single measurement on tiny data; the scale grid is results/access/scale_grid.csv"})
