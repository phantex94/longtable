"""TC03 A07 (real Parquet pruning / projection / predicate, measured bytes), A08 (1000 alphas share one scan),
A09 (60-session window ring: cold vs warm I/O and map builds)."""
from __future__ import annotations

import time

import numpy as np
import polars as pl
import pytest

from mock.generate import trading_calendar
from mock.tc03 import Writer, stamp
from quant_engine.access import DataAccess
from quant_engine.api import Status, resolve_day

from . import oracle
from .helpers import Probe, plan_ctx, probe_meta, tc03
from .tc03_alphas import WindowSum, random_metas


def _wide_fixture(root, tickers=4000, group=500, extra=6):
    days = trading_calendar(4, "2020-01-01")
    w = Writer(root)
    w.calendar(days)
    w.family("w/wide", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0})
    names = [f"W{k:05d}" for k in range(tickers)]
    w.symbols([{"ticker": t, "instrument_id": 10_000 + k, "valid_from": "2020-01-01", "valid_to": None}
               for k, t in enumerate(names)])
    rng = np.random.default_rng(7)
    for d in days[:3]:
        cols = {f"c{j}": rng.normal(size=tickers) for j in range(extra)}
        frame = pl.DataFrame({"d": [d] * tickers, "t": names, **cols, "available_time": [stamp(d)] * tickers})
        w.partition("w/wide", d, frame, stamp(d), row_group_size=group)
    return days


@pytest.mark.acceptance("A07")
def test_a07_projection_predicate_and_partition_pruning(tmp_path, access_evidence):
    days = _wide_fixture(tmp_path / "wide")
    registry, catalog, calendar = tc03(tmp_path / "wide")
    meta = probe_meta(("w/wide", ("c1",), 2))
    universe = np.arange(10_000, 10_300)                         # first 300 tickers: rows of row group 0 only
    plan = resolve_day(days[3], Probe(meta).spec(registry), catalog, calendar)
    pushed = DataAccess(catalog, calendar, universe=universe)
    got = pushed.context(plan, meta=meta).read("w/wide.c1", lookback=2)
    full = DataAccess(catalog, calendar)
    ref = full.context(plan, meta=meta).read("w/wide.c1", lookback=2)
    # predicate pushdown equals the no-pushdown read restricted afterwards
    keep = np.isin(ref.axis.ids, universe)
    np.testing.assert_array_equal(got.axis.ids, ref.axis.ids[keep])
    np.testing.assert_array_equal(got.values, ref.values[:, keep])
    # ... and equals a plain full-file read filtered by hand (no engine code)
    for k, d in enumerate(got.file_days):
        raw = pl.read_parquet(next((tmp_path / "wide").glob(f"w/wide/date={d.isoformat()}/*.parquet")))
        want = raw.filter(pl.col("t").is_in([f"W{k2:05d}" for k2 in range(300)]))["c1"].to_numpy()
        np.testing.assert_array_equal(got.values[k, :, 0], want)
    # partition pruning: exactly the planned file days were opened, nothing else
    assert {s for s, *_ in pushed.scan.log} == {r.snapshot_id for n in plan.needs for r in n.chosen}
    assert all(cols == ("d", "t", "available_time", "c1") for _, _, cols, _ in pushed.scan.log)   # projection
    assert pushed.scan.row_groups_skipped == 2 * 7                                               # 8 groups, 1 kept
    assert pushed.scan.bytes_read < full.scan.bytes_read < full.scan.file_bytes
    access_evidence("a07_scan.json", {
        "file": "w/wide: 4000 rows x (d, t, c0..c5, available_time), row groups of 500, 2 file days read",
        "projection_only": {"columns": ["d", "t", "available_time", "c1"], "bytes_read": full.scan.bytes_read,
                            "file_bytes": full.scan.file_bytes, "opens": full.scan.opens},
        "projection_and_predicate": {"universe": 300, "bytes_read": pushed.scan.bytes_read,
                                     "row_groups_skipped": pushed.scan.row_groups_skipped,
                                     "rows_decoded": pushed.scan.rows_decoded, "opens": pushed.scan.opens},
        "bytes_source": "counting file object under pyarrow (actual reads, footer included)"})


def _outputs(access, plans, metas):
    out = []
    for plan, meta in zip(plans, metas):
        ctx = access.context(plan, meta=meta)
        out.append(WindowSum(meta).run(ctx, {}))
    return out


@pytest.mark.acceptance("A08")
@pytest.mark.slow
def test_a08_thousand_alphas_share_one_scan(tc03_root, access_evidence):
    S = oracle.sessions(tc03_root)
    di = S[24]
    registry, catalog, calendar = tc03(tc03_root)
    metas = random_metas(1000, seed=8)
    plans = [resolve_day(di, WindowSum(m).spec(registry), catalog, calendar) for m in metas]
    assert all(p.status == Status.FRESH for p in plans)
    t0 = time.perf_counter()
    shared = DataAccess(catalog, calendar)
    shared.share_day_axis(di, plans)
    got = _outputs(shared, plans, metas)
    shared_s = time.perf_counter() - t0
    partitions = {r.snapshot_id for p in plans for n in p.needs for r in n.chosen}
    assert shared.scan.opens == len(partitions)                       # one fused open per partition
    assert shared.maps.stats.builds == len(partitions)                # one map per partition on the day axis
    t0 = time.perf_counter()
    lone = [DataAccess(catalog, calendar) for _ in metas]             # every alpha reads and matches alone
    want = [_outputs(a, [p], [m])[0] for a, p, m in zip(lone, plans, metas)]
    alone_s = time.perf_counter() - t0
    alone_opens = sum(a.scan.opens for a in lone)
    alone_maps = sum(a.maps.stats.builds for a in lone)
    assert alone_opens == sum(len({r.snapshot_id for n in p.needs for r in n.chosen}) for p in plans)
    assert alone_opens > 20 * shared.scan.opens and alone_maps > 20 * shared.maps.stats.builds
    for (gi, gv), (wi, wv) in zip(got, want):
        np.testing.assert_array_equal(gi, wi)
        np.testing.assert_array_equal(gv, wv)
    # bounded budget: evictions and re-reads, same outputs
    small = DataAccess(catalog, calendar, raw_budget_mb=0.004, map_budget_mb=0.004, block_budget_mb=0.004)
    small.share_day_axis(di, plans)
    for (gi, gv), (si, sv) in zip(got, _outputs(small, plans, metas)):
        np.testing.assert_array_equal(gv, sv)
    assert small.raw.stats.evictions > 0 and small.raw.stats.rebuilds > 0
    access_evidence("a08_shared_scan.json", {
        "use_day": di, "alphas": 1000, "distinct_partitions": len(partitions),
        "shared": {**shared.snapshot_stats(), "wall_s": round(shared_s, 3)},
        "independent_per_alpha": {"opens": alone_opens, "map_builds": alone_maps,
                                  "bytes_read": sum(a.scan.bytes_read for a in lone), "wall_s": round(alone_s, 3)},
        "small_budget": small.snapshot_stats(), "outputs_equal": True})


@pytest.mark.acceptance("A08", variant="per_horizon_columns")
def test_a08_each_field_read_only_over_its_own_window(tc03_root):
    S = oracle.sessions(tc03_root)
    meta = probe_meta(("tc03/market", ("close",), 5), ("tc03/market", ("volume",), 2))
    plan, ctx = plan_ctx(tc03_root, meta, S[24])
    assert ctx.read("tc03/market.close", lookback=5).key_coverage.shape[0] == 5
    assert ctx.read("tc03/market.volume", lookback=2).key_coverage.shape[0] == 2
    cols = {sid.split(":")[1]: c for sid, _, c, _ in ctx.access.scan.log}
    days = sorted(cols)
    assert all("close" in cols[d] for d in days) and len(days) == 5
    assert [d for d in days if "volume" in cols[d]] == days[-2:]       # volume only on its 2-session window
    with pytest.raises(Exception, match="exceed"):
        ctx.read("tc03/market.volume", lookback=3)                     # never wider than declared


def _stable_fixture(root, days=75, tickers=50):
    cal = trading_calendar(days, "2020-01-01")
    w = Writer(root)
    w.calendar(cal)
    names = [f"S{k:03d}" for k in range(tickers)]
    w.symbols([{"ticker": t, "instrument_id": 500 + k, "valid_from": "2020-01-01", "valid_to": None}
               for k, t in enumerate(names)])
    rng = np.random.default_rng(9)
    for fam, (di, ii) in {"s/price": ("day", "tic"), "s/flow": ("as_of", "sym")}.items():
        w.family(fam, {"di_index": di, "ii_index": ii, "di_shift_back_days": 0 if fam == "s/price" else 1})
        for d in cal[:-1]:
            w.partition(fam, d, pl.DataFrame({di: [d] * tickers, ii: names, "v": rng.normal(size=tickers),
                                              "available_time": [stamp(d)] * tickers}), stamp(d))
    return cal


@pytest.mark.acceptance("A09")
def test_a09_sixty_session_window_ring(tmp_path, tc03_root, access_evidence):
    cal = _stable_fixture(tmp_path / "stable")
    registry, catalog, calendar = tc03(tmp_path / "stable")
    meta = probe_meta(("s/price", ("v",), 60), ("s/flow", ("v",), 60))
    access = DataAccess(catalog, calendar)
    rows, values = [], {}
    for di in cal[62:72]:
        before = access.snapshot_stats()
        t0 = time.perf_counter()
        plan = resolve_day(di, Probe(meta).spec(registry), catalog, calendar)
        ctx = access.context(plan, meta=meta)
        values[di] = [ctx.read(f"{f}.v", lookback=60).values for f in ("s/price", "s/flow")]
        after = access.snapshot_stats()
        rows.append({"use_day": di, "ms": round((time.perf_counter() - t0) * 1e3, 2),
                     **{k: after[k] - before[k] for k in ("opens", "bytes_read", "rows_decoded", "map_builds",
                                                          "map_hits", "layout_builds", "block_builds")}})
    cold, warm = rows[0], rows[1:]
    assert cold["opens"] == 120 and cold["map_builds"] == 120              # 60 file days x 2 families
    assert all(r["opens"] == 2 and r["map_builds"] == 2 and r["map_hits"] == 118 for r in warm)
    # warm values equal a cold read of the same day
    last = cal[71]
    plan = resolve_day(last, Probe(meta).spec(registry), catalog, calendar)
    cold_ctx = DataAccess(catalog, calendar).context(plan, meta=meta)
    for got, f in zip(values[last], ("s/price", "s/flow")):
        np.testing.assert_array_equal(got, cold_ctx.read(f"{f}.v", lookback=60).values)
    # irregular universe (tc03/market, 20 sessions): the raw ring still adds one file per day; maps follow the axis
    registry2, catalog2, calendar2 = tc03(tc03_root)
    meta2 = probe_meta(("tc03/market", ("close",), 20))
    acc2, irregular = DataAccess(catalog2, calendar2), []
    for di in calendar2.sessions[21:29]:
        b = acc2.snapshot_stats()
        plan = resolve_day(di, Probe(meta2).spec(registry2), catalog2, calendar2)
        acc2.context(plan, meta=meta2).read("tc03/market.close", lookback=20)
        a = acc2.snapshot_stats()
        irregular.append({"use_day": di, **{k: a[k] - b[k] for k in ("opens", "map_builds", "map_hits", "axes_built")}})
    assert all(r["opens"] == 1 for r in irregular[1:])
    access_evidence("a09_ring.json", {"stable_60": {"cold": cold, "warm": warm,
                                                    "theory_new_files_per_day": 2},
                                      "irregular_universe_20": irregular})
