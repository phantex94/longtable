"""Milestone 2 tests: sort-once _asof, Catalog refresh/caching, shared day cache, sorted layouts, ring guard."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from mock.generate import trading_calendar
from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from quant_engine.access.context import MB, Layout, _asof, _match
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Status, resolve_day
from quant_engine.records import PartitionRef
from quant_engine.utils.execution import run_groups


def _naive_asof(axis_ids, refs, layouts, asof_days, tolerance, calendar) -> np.ndarray:
    """Reference per-day lexsort implementation for exact parity checks."""
    if not layouts:
        return np.full((len(asof_days), axis_ids.size), -1, dtype=np.int64)
    order = sorted(range(len(refs)), key=lambda k: (refs[k].available_time, refs[k].revision_id))
    priority = {k: r for r, k in enumerate(order)}
    ids = np.concatenate([lay.ids for lay in layouts])
    econ = np.concatenate([lay.econ for lay in layouts])
    rank = np.concatenate([np.full(lay.ids.size, priority[k], dtype=np.int64) for k, lay in enumerate(layouts)])
    pos = np.arange(ids.size, dtype=np.int64)
    out = np.full((len(asof_days), axis_ids.size), -1, dtype=np.int64)
    for t, d in enumerate(asof_days):
        d_num = int(np.datetime64(d, "D").astype(np.int64))
        ok = econ <= d_num
        if tolerance is not None and calendar.index(d) >= tolerance:
            lo_num = int(np.datetime64(calendar.prev_td(d, tolerance), "D").astype(np.int64))
            ok &= econ >= lo_num
        if not ok.any():
            continue
        c_ids, c_econ, c_rank, c_pos = ids[ok], econ[ok], rank[ok], pos[ok]
        srt = np.lexsort((c_rank, c_econ, c_ids))
        last = np.ones(srt.size, dtype=bool)
        last[:-1] = c_ids[srt][1:] != c_ids[srt][:-1]
        out[t] = _match(axis_ids, c_ids[srt][last], c_pos[srt][last])
    return out


def test_sort_once_asof_exact_parity_revisions_and_extreme_ids():
    """Sort-once _asof matches naive lexsort across revisions, restatements, tolerances, and 64-bit ids."""
    days = [date(1969, 12, 22) + timedelta(days=k) for k in range(30)]
    cal = Calendar(days, timezone.utc, "09:00")
    rng = np.random.default_rng(15)
    # Include negative and > 2**50 instrument ids to prove zero composite-key overflow.
    universe = np.array([-(1 << 50), -7, 0, 42, (1 << 52) + 3, (1 << 55) + 9, (1 << 60) + 1], dtype=np.int64)
    refs, layouts = [], []
    base_time = datetime(1970, 1, 1, 16, 0, tzinfo=timezone.utc)
    for k, d in enumerate(days[:20]):
        chosen_ids = rng.choice(universe, size=4, replace=False)
        # Include an occasional backdated restatement of an earlier economic day.
        econ_days = [days[max(0, k - int(rng.integers(0, 4)))] for _ in range(4)]
        econ_nums = np.array([int(np.datetime64(ed, "D").astype(np.int64)) for ed in econ_days], dtype=np.int64)
        refs.append(PartitionRef("s/ev", d, "r0", "committed", "p", base_time + timedelta(days=k), 4, f"s:{k}:r0"))
        layouts.append(Layout("all", np.arange(4, dtype=np.int64), chosen_ids, econ_nums, 0))
        if k % 5 == 0:
            # Revision r1 on the same economic day with later available_time must win.
            refs.append(PartitionRef("s/ev", d, "r1", "committed", "p", base_time + timedelta(days=k, hours=3),
                                     2, f"s:{k}:r1"))
            layouts.append(Layout("all", np.arange(2, dtype=np.int64), chosen_ids[:2], econ_nums[:2], 0))

    asof_days = tuple(days[5:25])
    for tol in (None, 3, 10):
        want = _naive_asof(universe, refs, layouts, asof_days, tol, cal)
        got = _asof(universe, refs, layouts, asof_days, tol, cal)
        np.testing.assert_array_equal(got, want)

    # Edge cases: empty axis, empty layouts, empty asof_days.
    assert _asof(np.zeros(0, dtype=np.int64), refs, layouts, asof_days, None, cal).shape == (len(asof_days), 0)
    assert _asof(universe, (), [], asof_days, None, cal).shape == (len(asof_days), universe.size)
    assert _asof(universe, refs, layouts, (), None, cal).shape == (0, universe.size)


def test_asof_pit_late_known_and_catalog_refresh(tmp_path):
    """Late known_at rows stay hidden until cutoff, and Catalog.refresh invalidates cached manifests."""
    days = trading_calendar(8, "2023-01-03")
    root = tmp_path / "sparse_pit"
    w = Writer(root)
    w.calendar(days)
    w.family("sp/ev", {
        "di_index": "report_date", "ii_index": "id", "di_shift_back_days": 0,
        "grain": "sparse_event", "instrument_mapping": "identity",
    })
    # Day 1: id=1 known on time; id=2 known late (after days[2] cutoff, before days[3] cutoff).
    late_ts = stamp(days[2], 12)
    f1 = pl.DataFrame({
        "report_date": [days[1], days[1]], "id": [1, 2], "eps": [10.0, 20.0],
        "available_time": [stamp(days[1]), late_ts],
    })
    w.partition("sp/ev", days[1], f1, stamp(days[1]), revision="r0")

    reg = FamilyRegistry.load(root / "families")
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")
    acc = DataAccess(cat, cal, registry=reg)
    meta = AlphaMeta("probe", "1", "L1", ("v",), (ReadDecl("sp/ev", ("eps",), lookback=2),))

    # At use_day=days[2] (cutoff days[2] 09:00): id=2 is late and must be hidden.
    p2 = resolve_day(days[2], _ProbeAlpha(meta).spec(reg), cat, cal)
    s2 = acc.context(p2, meta=meta).read("sp/ev.eps", lookback=2)
    assert s2.axis.ids.tolist() == [1]
    assert s2.values[-1, 0, 0] == 10.0

    # At use_day=days[3] (cutoff days[3] 09:00): id=2 is now visible.
    p3 = resolve_day(days[3], _ProbeAlpha(meta).spec(reg), cat, cal)
    s3 = acc.context(p3, meta=meta).read("sp/ev.eps", lookback=2)
    assert s3.axis.ids.tolist() == [1, 2]
    assert s3.values[-1, :, 0].tolist() == [10.0, 20.0]

    # Commit a new revision r1 for days[1] (visible from days[4]) and a new event day days[4].
    assert cat.file_days("sp/ev") == [days[1]]
    f1_r1 = pl.DataFrame({
        "report_date": [days[1], days[1]], "id": [1, 2], "eps": [11.5, 20.0],
        "available_time": [stamp(days[1]), late_ts],
    })
    w.partition("sp/ev", days[1], f1_r1, stamp(days[3], 18), revision="r1")
    f4 = pl.DataFrame({
        "report_date": [days[4]], "id": [1], "eps": [15.0], "available_time": [stamp(days[4])],
    })
    w.partition("sp/ev", days[4], f4, stamp(days[4]), revision="r0")

    cat.refresh()
    assert cat.file_days("sp/ev") == [days[1], days[4]]
    # Earlier cutoff days[3] still sees r0 (no future revision leak).
    p3_again = resolve_day(days[3], _ProbeAlpha(meta).spec(reg), cat, cal)
    s3_again = acc.context(p3_again, meta=meta).read("sp/ev.eps", lookback=2)
    assert s3_again.values[-1, :, 0].tolist() == [10.0, 20.0]
    # Later cutoff days[4] sees r1 (11.5 for id=1); days[5] sees days[4] event (15.0).
    p4 = resolve_day(days[4], _ProbeAlpha(meta).spec(reg), cat, cal)
    s4 = acc.context(p4, meta=meta).read("sp/ev.eps", lookback=2)
    assert s4.values[-1, :, 0].tolist() == [11.5, 20.0]
    p5 = resolve_day(days[5], _ProbeAlpha(meta).spec(reg), cat, cal)
    s5 = acc.context(p5, meta=meta).read("sp/ev.eps", lookback=2)
    assert s5.values[-1, :, 0].tolist() == [15.0, 20.0]


class _ProbeAlpha(Alpha):
    def compute(self, ctx):
        pass


def _multi_family_fixture(root: Path, days_n: int = 18, tickers: int = 80, seed: int = 21):
    """Small heterogeneous fixture with daily drift, unsorted rows, and a sparse family."""
    days = trading_calendar(days_n, "2023-01-03")
    w = Writer(root)
    w.calendar(days)
    w.family("d/px", {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    w.family("d/vol", {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    w.family("d/ev", {"di_index": "ed", "ii_index": "id", "di_shift_back_days": 0,
                      "grain": "sparse_event", "instrument_mapping": "identity"})
    rng = np.random.default_rng(seed)
    for idx, d in enumerate(days[:-1]):
        # Listing/delisting drift: shift active window by 1 ticker per day and shuffle row order.
        active = np.arange(1 + idx, tickers + 1 + idx, dtype=np.int64)
        px_ids = rng.permutation(active)
        vol_ids = rng.permutation(active[:tickers - 5])
        w.partition("d/px", d, pl.DataFrame({
            "d": [d] * px_ids.size, "id": px_ids, "close": rng.normal(100.0, 5.0, px_ids.size),
            "ret": rng.normal(0.0, 0.02, px_ids.size), "available_time": [stamp(d)] * px_ids.size,
        }), stamp(d))
        w.partition("d/vol", d, pl.DataFrame({
            "d": [d] * vol_ids.size, "id": vol_ids, "vol": np.abs(rng.normal(1e5, 2e4, vol_ids.size)),
            "available_time": [stamp(d)] * vol_ids.size,
        }), stamp(d))
        ev_ids = rng.choice(active, size=12, replace=False)
        w.partition("d/ev", d, pl.DataFrame({
            "ed": [d] * ev_ids.size, "id": ev_ids, "eps": rng.normal(2.0, 0.5, ev_ids.size),
            "available_time": [stamp(d)] * ev_ids.size,
        }), stamp(d))
    return days


def test_shared_day_cache_readonly_tail_view_and_isolation(tmp_path):
    """Per-day cache shares read-only arrays, zero-copy tail views, and clears across days/cutoffs."""
    root = tmp_path / "fx"
    days = _multi_family_fixture(root)
    reg = FamilyRegistry.load(root / "families")
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")
    acc = DataAccess(cat, cal, registry=reg)

    m_long = AlphaMeta("a_long", "1", "L1", ("o",), (
        ReadDecl("d/px", ("close", "ret"), lookback=10),
        ReadDecl("d/vol", ("vol",), lookback=10),
        ReadDecl("d/ev", ("eps",), lookback=10),
    ))
    m_short = AlphaMeta("a_short", "1", "L1", ("o",), (
        ReadDecl("d/px", ("close", "ret"), lookback=4),
        ReadDecl("d/vol", ("vol",), lookback=4),
        ReadDecl("d/ev", ("eps",), lookback=4),
    ))
    di = days[12]
    p_long = resolve_day(di, _ProbeAlpha(m_long).spec(reg), cat, cal)
    p_short = resolve_day(di, _ProbeAlpha(m_short).spec(reg), cat, cal)
    acc.share_day_axis(di, [p_long, p_short], metas=[m_long, m_short])

    ctx1 = acc.context(p_long, meta=m_long)
    px1 = ctx1.read("d/px", lookback=10, fields=("close", "ret"))
    vol1 = ctx1.read("d/vol.vol", lookback=10)
    ev1 = ctx1.read("d/ev.eps", lookback=10)
    al1 = ctx1.align(px1, vol1, ev1, coverage="union", fill_value=0.0)

    # Read-only enforcement on cached read and aligned arrays.
    with pytest.raises(ValueError, match="read-only"):
        px1.values[0, 0, 0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        al1[0].values[0, 0, 0] = 999.0

    # Second alpha with identical lookback gets read + align cache hits.
    ctx2 = acc.context(p_long, meta=m_long)
    px2 = ctx2.read("d/px", lookback=10, fields=("close", "ret"))
    vol2 = ctx2.read("d/vol.vol", lookback=10)
    ev2 = ctx2.read("d/ev.eps", lookback=10)
    al2 = ctx2.align(px2, vol2, ev2, coverage="union", fill_value=0.0)
    assert acc.stats.day_read_hits == 3
    assert acc.stats.day_align_hits == 1
    assert np.shares_memory(px2.values, px1.values)
    assert np.shares_memory(al2[0].values, al1[0].values)

    # Third alpha requesting shorter lookback (4 < 10) gets zero-copy read-only tail views.
    ctx3 = acc.context(p_short, meta=m_short)
    px_short = ctx3.read("d/px", lookback=4, fields=("close", "ret"))
    ev_short = ctx3.read("d/ev.eps", lookback=4)
    assert acc.stats.day_read_hits == 5
    assert np.shares_memory(px_short.values, px1.values)
    assert np.shares_memory(ev_short.values, ev1.values)
    assert not px_short.values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        px_short.values[0, 0, 0] = -1.0
    assert px_short.dates == px1.dates[-4:]
    assert px_short.lineage == px1.lineage[-4:]
    assert ev_short.dates == ev1.dates[-4:]
    assert ev_short.lineage == ev1.lineage  # sparse lineage preserves full history snapshots

    # Compare shorter tail view bitwise on domain rows against a fresh independent DataAccess.
    lone = DataAccess(cat, cal, registry=reg)
    lone_ctx = lone.context(p_short, meta=m_short)
    lone_px = lone_ctx.read("d/px", lookback=4, fields=("close", "ret"))
    lone_ev = lone_ctx.read("d/ev.eps", lookback=4)
    for t in range(4):
        g_ids, g_vals = px_short.rows(t)
        w_ids, w_vals = lone_px.rows(t)
        np.testing.assert_array_equal(g_ids, w_ids)
        np.testing.assert_array_equal(g_vals, w_vals)
        ge_ids, ge_vals = ev_short.rows(t)
        we_ids, we_vals = lone_ev.rows(t)
        np.testing.assert_array_equal(ge_ids, we_ids)
        np.testing.assert_array_equal(ge_vals, we_vals)

    # Different day must NOT share day cache; release_day clears it completely.
    di_next = days[13]
    p_next = resolve_day(di_next, _ProbeAlpha(m_long).spec(reg), cat, cal)
    hits_before = acc.stats.day_read_hits
    ctx_next = acc.context(p_next, meta=m_long)
    s_next = ctx_next.read("d/px", lookback=10, fields=("close", "ret"))
    assert acc.stats.day_read_hits == hits_before
    assert s_next.dates != px1.dates

    acc.release_day(di)
    assert acc._day_cache_scope is None
    assert not acc._day_series and not acc._day_align and not acc._day_layouts


class _ComboAlpha(Alpha):
    def compute(self, ctx):
        lb = int(ctx.params["lookback"])
        px = ctx.read("d/px", lookback=lb, fields=("close", "ret"))
        vol = ctx.read("d/vol.vol", lookback=lb)
        ev = ctx.read("d/ev.eps", lookback=lb)
        px_a, vol_a, ev_a = ctx.align(px, vol, ev, coverage="union", fill_value=0.0)
        dom = px_a.domain[-1]
        k = int(ctx.params["idx"])
        sig = (px_a.values[:, :, 0].mean(axis=0) * (1.0 + 0.01 * k)
               + px_a.values[:, :, 1].sum(axis=0)
               + 1e-5 * vol_a.values[:, :, 0].mean(axis=0)
               + ev_a.values[-1, :, 0])
        ctx.emit_rows(ctx.axis.ids[dom], sig[dom][:, None])


def test_shared_day_vs_independent_numeric_and_rank_ic_parity(tmp_path):
    """Multi-alpha shared_day execution matches independent per-alpha runs bitwise with Rank IC = 1.0."""
    root = tmp_path / "fx"
    days = _multi_family_fixture(root, days_n=18, tickers=80, seed=31)
    reg = FamilyRegistry.load(root / "families")
    cal = Calendar.from_json(root / "calendar.json")

    alphas = []
    for j in range(10):
        lb = 10 if j < 6 else 5
        meta = AlphaMeta(
            f"alpha_{j:02d}", "1", "L1", ("sig",),
            (ReadDecl("d/px", ("close", "ret"), lookback=lb),
             ReadDecl("d/vol", ("vol",), lookback=lb),
             ReadDecl("d/ev", ("eps",), lookback=lb)),
            params={"lookback": lb, "idx": j},
        )
        alphas.append(_ComboAlpha(meta))
    dag = Dag(tuple(a.spec(reg) for a in alphas))
    names = [a.meta.name for a in alphas]

    store_shared = OutputStore(tmp_path / "shared")
    store_indep = OutputStore(tmp_path / "indep")
    eng_shared = Engine(Catalog(root, reg), cal, dag, store_shared)
    eng_indep = Engine(Catalog(root, reg), cal, dag, store_indep)

    use_days = days[11:16]
    for d in use_days:
        run_groups(eng_shared, names, d, read_mode="shared_day")
        run_groups(eng_indep, names, d, read_mode="independent")

    assert eng_shared.data_access().stats.day_read_hits > 0
    assert eng_shared.data_access().stats.day_align_hits > 0

    snap = root.name
    for d in use_days:
        di = d.isoformat()
        for g in names:
            rs = store_shared.receipt(g, di, snap)
            ri = store_indep.receipt(g, di, snap)
            assert rs.status == ri.status == Status.FRESH
            fs, fi = store_shared.read(rs), store_indep.read(ri)
            assert fs["instrument_id"].equals(fi["instrument_id"])
            vs, vi = fs["sig"].to_numpy(), fi["sig"].to_numpy()
            np.testing.assert_array_equal(vs, vi)
            ok = np.isfinite(vs) & np.isfinite(vi)
            assert ok.sum() >= 50
            ic = float(np.corrcoef(rankdata(vs[ok]), rankdata(vi[ok]))[0, 1])
            assert ic == pytest.approx(1.0, abs=1e-12)


def test_cached_sorted_layout_indices_avoid_resort_on_drift(tmp_path, monkeypatch):
    """Layout caches sorted (ids, order) so daily drift exact_map never re-sorts ticker ids."""
    root = tmp_path / "fx"
    days = _multi_family_fixture(root, days_n=8, tickers=50, seed=41)
    reg = FamilyRegistry.load(root / "families")
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")
    acc = DataAccess(cat, cal, registry=reg)
    fam = reg["d/px"]
    ref = cat.entries("d/px", days[2])[0]
    lay = acc.layout(fam, ref, cal.cutoff(days[3]))
    assert lay.sorted_ids is not None
    assert (np.diff(lay.sorted_ids) > 0).all()

    argsort_calls = 0
    real_argsort = np.argsort

    def counting_argsort(*args, **kwargs):
        nonlocal argsort_calls
        argsort_calls += 1
        return real_argsort(*args, **kwargs)

    # Map the same partition onto 3 different drifting axes; must use cached sorted_ids with 0 argsorts.
    axes = [acc.axis(np.arange(1 + offset, 55 + offset, dtype=np.int64), f"drift_{offset}") for offset in range(3)]
    expected = [_match(axis.ids, lay.ids, lay.rows) for axis in axes]
    monkeypatch.setattr(np, "argsort", counting_argsort)
    for axis, want in zip(axes, expected):
        got = acc.exact_map(axis, fam, ref, lay)
        np.testing.assert_array_equal(got, want)
    assert argsort_calls == 0


def test_layout_ring_explicit_budget_and_preload_guard(tmp_path):
    """layout_ring has an explicit bounded budget, and preload_refs never self-evicts loaded halo."""
    root = tmp_path / "fx"
    days = _multi_family_fixture(root, days_n=14, tickers=400, seed=51)
    reg = FamilyRegistry.load(root / "families")
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")

    # Explicit layout_budget_mb is decoupled from raw_budget_mb.
    default_acc = DataAccess(cat, cal, registry=reg)
    assert default_acc.raw.budget_bytes == int(512.0 * MB)
    assert default_acc.layouts.budget_bytes == int(128.0 * MB)

    custom_acc = DataAccess(cat, cal, registry=reg, raw_budget_mb=64.0, layout_budget_mb=16.0)
    assert custom_acc.raw.budget_bytes == int(64.0 * MB)
    assert custom_acc.layouts.budget_bytes == int(16.0 * MB)
    assert custom_acc.snapshot_stats()["layout_budget_mb"] == pytest.approx(16.0)

    # Tight raw_budget_mb: each d/px partition (~400 rows x (3 keys + 2 cols) x 8B) is ~16 KB.
    # Set budget to 55 KB (~3 partitions): preload 2 halo partitions first, then request 10 partitions.
    tight = DataAccess(cat, cal, registry=reg, raw_budget_mb=55 / 1024, layout_budget_mb=1.0)
    fam = reg["d/px"]
    refs = [cat.entries("d/px", d)[0] for d in days[:10]]
    halo_reqs = [(fam, r, ("close", "ret"), "read") for r in refs[:2]]
    all_reqs = [(fam, r, ("close", "ret"), "read") for r in refs]

    assert tight.preload_refs(halo_reqs) == 2
    assert tight.raw.stats.evictions == 0
    token, _ = tight._filter(fam, refs[0])
    halo_keys = [("keys", r.snapshot_id, token) for r in refs[:2]]
    assert all(k in tight.raw for k in halo_keys)

    loaded_more = tight.preload_refs(all_reqs)
    assert loaded_more < len(refs) - 2
    assert tight.stats.preload_skipped > 0
    # Zero halo self-eviction: both halo partitions remain resident in the raw ring.
    assert tight.raw.stats.evictions == 0
    assert all(k in tight.raw for k in halo_keys)
