"""Daily rolling panels against independent M2 reads and committed workload outputs."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mock.generate import trading_calendar
from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, resolve_day
from quant_engine.eval.access.workload import compare_stores_numeric, load_config
from quant_engine.eval.access.workload_alphas import make_multi_alpha
from quant_engine.eval.access.workload_fixture import D4_EVENTS, build_workload_fixture
from quant_engine.utils.execution import run_groups

SOURCE = "daily/prices"
FIELDS = ("price", "qty")
W = 3


def _fixture(root, listings, *, late=False):
    days = trading_calendar(len(listings) + 1, "2023-01-03")
    writer = Writer(root)
    writer.calendar(days)
    writer.family(SOURCE, {"di_index": "day", "ii_index": "id", "di_shift_back_days": 0,
                           "instrument_mapping": "identity"})
    for t, ids in enumerate(listings):
        d = days[t]
        known = [stamp(d)] * len(ids)
        if late and t == 2:
            known[0] = stamp(days[3], 12)
        frame = pl.DataFrame({"day": [d] * len(ids), "id": ids, "available_time": known,
                              "price": [float(i + 1000 * t) for i in ids],
                              "qty": [np.nan if i == 20 else float(i) for i in ids]})
        writer.partition(SOURCE, d, frame, stamp(d))
    reg = FamilyRegistry.load(root / "families")
    return days, DataAccess(Catalog(root, reg), Calendar.from_json(root / "calendar.json"))


def _read(access, day, *, shared=True):
    meta = AlphaMeta("probe", "1", "L1", ("x",), (ReadDecl(SOURCE, FIELDS, W),))
    plan = resolve_day(day, Alpha(meta).spec(access.registry), access.catalog, access.calendar)
    if shared:
        access.share_day_axis(day, [plan])
    ctx = access.context(plan, meta=meta)
    result = ctx.read(SOURCE, lookback=W, fields=FIELDS)
    access.release_day(day)
    return result


def _equal(actual, expected):
    np.testing.assert_array_equal(actual.axis.ids, expected.axis.ids)
    assert actual.dates == expected.dates and actual.lineage == expected.lineage
    assert actual.file_days == expected.file_days and actual.dtype == expected.dtype
    for name in ("values", "key_coverage", "observed_valid", "filled", "domain",
                 "structural_absent", "observed_invalid", "effective_valid"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_append_and_compact_without_overwriting_old_views(tmp_path):
    days, acc = _fixture(tmp_path, [[20, 10]] * 3 + [[30, 20, 10]] * 8)
    cold = DataAccess(acc.catalog, acc.calendar)
    first = None
    for t, day in enumerate(days[W:], W):
        before = acc.maps.stats.builds + acc.maps.stats.hits
        got = _read(acc, day)
        assert acc.maps.stats.builds + acc.maps.stats.hits - before == (W if first is None else 1)
        assert acc.stats.panel_rows == t
        panel = acc._panels[SOURCE, FIELDS]
        assert panel.head == (t if t <= 2 * W else W + (t - W - 1) % W + 1)
        for name in ("values", "key_coverage", "observed_valid"):
            view = getattr(got, name)
            assert np.shares_memory(view, getattr(panel, name))
            with pytest.raises(ValueError, match="read-only"):
                view[0, 0] = 0
        if first is None:
            first = got
            assert first.axis.ids.tolist() == [10, 20]
            assert all(days[W].isoformat() not in sid for sid, _ in acc.catalog.read_log)
        _equal(got, _read(cold, day, shared=False))
    _equal(first, _read(cold, days[W], shared=False))
    _equal(_read(acc, days[W]), first)
    assert acc.stats.panel_rows == len(days) - 1 + W


def test_drift_subset_suspension_and_chunk_growth(tmp_path):
    initial = [10, 20, *range(100, 354)]
    days, acc = _fixture(tmp_path, [initial] * 3 + [[30, 20], [10, 30], [30, 10], [10, 30]])
    cold = DataAccess(acc.catalog, acc.calendar)
    for day in days[W:]:
        got = _read(acc, day)
        _equal(got, _read(cold, day, shared=False))
    assert acc.stats.panel_rows == len(days) - 1
    assert got.axis.ids.tolist() == [10, 30]
    assert acc._panels[SOURCE, FIELDS].ids[-1] == 30


def test_gap_and_shared_fill_keep_observation_masks(tmp_path):
    days, acc = _fixture(tmp_path, [[10, 20], [10], [20], [10, 20], [10]])
    _read(acc, days[3])
    meta = AlphaMeta("probe", "1", "L1", ("x",), (ReadDecl(SOURCE, FIELDS, W),))
    plan = resolve_day(days[5], Alpha(meta).spec(acc.registry), acc.catalog, acc.calendar)
    acc.share_day_axis(days[5], [plan], anchors=[np.array([30])])
    ctx = acc.context(plan, meta=meta)
    raw = ctx.read(SOURCE, lookback=W, fields=FIELDS)
    assert acc.stats.panel_rows == W + 2
    keep = ctx.align(raw, coverage="union")
    assert np.shares_memory(keep.values, raw.values)
    price, qty = raw.field("price"), raw.field("qty")
    zero = ctx.align(raw, coverage="union", fill_value=0.0, sample="include_filled")
    assert zero.filled[0, 1, 1] and zero.effective_valid[0, 1, 1]
    assert zero.observed_invalid[0, 1, 1] and not zero.observed_valid[0, 1, 1]
    assert zero.structural_absent[0, 0, 0] and not zero.filled[0, 0, 0]
    assert np.isnan(zero.values[:, 2]).all() and not zero.domain[:, 2].any()
    _equal(ctx.align(zero, coverage="union", sample="observed"), keep)
    assert np.isnan(qty.values[0, 1, 0]) and np.isfinite(price.values[0, 1, 0])


def test_cutoff_and_historical_revision_rebuild(tmp_path):
    days, acc = _fixture(tmp_path, [[10, 20]] * 6, late=True)
    assert not _read(acc, days[3]).key_coverage[-1, 0]
    assert _read(acc, days[4]).key_coverage[-2, 0]
    assert acc.stats.panel_rows == 2 * W
    day = days[2]
    frame = pl.DataFrame({"day": [day], "id": [10], "price": [99.0], "qty": [1.0],
                          "available_time": [stamp(days[4])]})
    Writer(tmp_path).partition(SOURCE, day, frame, stamp(days[4]), revision="r1")
    acc.catalog.refresh()
    revised = _read(acc, days[5])
    assert revised.values[0, 0, 0] == 99 and revised.lineage[0].endswith(":r1")
    assert acc.stats.panel_rows == 3 * W
    replay = _read(acc, days[4])
    assert replay.values[1, 0, 0] == 2010 and replay.lineage[1].endswith(":r0")


def test_tight_budget_bypasses_panel(tmp_path):
    days, normal = _fixture(tmp_path, [[10, 20]] * 6)
    tight = DataAccess(normal.catalog, normal.calendar, raw_budget_mb=0.01)
    for day in days[W:]:
        _equal(_read(tight, day), _read(normal, day))
    assert tight.stats.panel_bypasses == len(days) - W
    assert not tight._panels and tight.snapshot_stats()["panel_bytes"] == 0
    assert tight.raw.stats.evictions == 0


def test_workload_tiny_matches_independent_execution(tmp_path):
    spec = load_config(Path(__file__).parents[2] / "configs/access/workload_tiny.yaml").fixture
    root = tmp_path / "fixture"
    build_workload_fixture(root, spec)
    reg = FamilyRegistry.load(root / "families")
    cal = Calendar.from_json(root / "calendar.json")
    alpha = make_multi_alpha(spec.backdays, name="signals")
    dag = Dag((alpha.spec(reg),))
    start = spec.backdays + 1
    days = cal.sessions[start:start + spec.days]
    names = [alpha.meta.name]
    for mode in ("shared_day", "independent"):
        eng = Engine(Catalog(root, reg), cal, dag, OutputStore(tmp_path / mode))
        for day in days:
            run_groups(eng, names, day, read_mode=mode)
        acc = eng.data_access()
        if mode == "shared_day":
            assert len(acc._panels) == 4
            assert all(key[0] != D4_EVENTS for key in acc._panels)
            assert acc.stats.panel_rows == 4 * (spec.backdays + spec.days - 1)
            assert acc.snapshot_stats()["panel_bytes"] + acc.raw.stats.held_bytes <= acc._raw_budget
        else:
            assert not acc._panels
    result = compare_stores_numeric(tmp_path / "shared_day", names, tmp_path / "independent", names, days, root.name)
    assert result["parity_ok"] and result["fresh_compared"] == spec.days
    assert result["max_abs_diff"] == 0 and result["min_rank_ic"] == pytest.approx(1.0, abs=1e-14)
    stores = [OutputStore(tmp_path / mode) for mode in ("shared_day", "independent")]
    for day in days:
        frames = [store.read(store.receipt(alpha.meta.name, day.isoformat(), root.name)) for store in stores]
        for name in alpha.meta.outputs:
            left, right = (frame[name].to_numpy() for frame in frames)
            finite = np.isfinite(left)
            np.testing.assert_array_equal(left[finite].view(np.uint64), right[finite].view(np.uint64))
