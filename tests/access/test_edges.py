"""Edge cases of keys, masks, anchors and the daily runner."""
from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import (
    Alpha,
    AlphaContext,
    AlphaMeta,
    AlphaMetaError,
    DataAccess,
    FamilyRegistry,
    FrameInput,
    ReadDecl,
    load_alpha,
    parse_meta,
)
from quant_engine.api import (
    Calendar,
    Catalog,
    Dag,
    Engine,
    OutputStore,
    Refusal,
    Status,
    output_frame,
    read_partition,
    run_use_day,
)
from quant_engine.segmented import SegmentedBlock

from . import oracle
from .helpers import EXAMPLE, S5_DAYS, S5_IDS, _fill_fixture, engine_for, plan_ctx, probe_meta, s5_fixture, tc03
from .tc03_alphas import WindowSum, random_metas

DAYS = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)]


def _family(root, spec, frame):
    w = Writer(root)
    w.calendar(DAYS)
    w.family("t/e", spec)
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for t, i in (("AA", 1), ("BB", 2))])
    w.partition("t/e", DAYS[1], frame, stamp(DAYS[1]))
    return root


@pytest.mark.acceptance("A01", variant="event_key_all_columns")
def test_a01_event_key_uses_every_declared_column(tmp_path):
    d, at = DAYS[1], stamp(DAYS[1])
    seasonal = {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0, "grain": "sparse_event",
                "key": ["day", "tk", "report_period", "revision_id"]}
    dup = pl.DataFrame({"day": [d, d], "tk": ["AA", "AA"], "report_period": ["2019Q4"] * 2,
                        "revision_id": ["r0", "r0"], "v": [1.0, 2.0], "available_time": [at, at]})
    root = _family(tmp_path / "dup", seasonal, dup)
    with pytest.raises(Refusal) as err:                    # identical full key: refused, never FRESH
        plan_ctx(root, probe_meta(("t/e", ("v",), 1)), DAYS[2])
    assert err.value.evidence["duplicate_full_key"] == [1]
    two = dup.with_columns(pl.Series("revision_id", ["r0", "r1"]))
    _, ctx = plan_ctx(_family(tmp_path / "rev", seasonal, two), probe_meta(("t/e", ("v",), 1)), DAYS[2])
    assert ctx.read("t/e.v").rows()[1][:, 0].tolist() == [2.0]   # highest declared key wins (r1)
    venue = {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0, "key": ["day", "tk", "seq", "venue"],
             "tie_breaker": "seq"}
    big = 2 ** 53
    frame = pl.DataFrame({"day": [d] * 4, "tk": ["AA", "AA", "BB", "BB"],
                          "seq": pl.Series([5, 5, big, big + 1], dtype=pl.Int64), "venue": ["X", "Y", "X", "X"],
                          "v": [1.0, 2.0, 3.0, 4.0], "available_time": [at] * 4})
    _, ctx = plan_ctx(_family(tmp_path / "venue", venue, frame), probe_meta(("t/e", ("v",), 1)), DAYS[2])
    # distinct venues sharing a seq are distinct events (venue orders them); 2**53 + 1 > 2**53 exactly
    assert ctx.read("t/e.v").rows()[1][:, 0].tolist() == [2.0, 4.0]


@pytest.mark.acceptance("A05", variant="realign_and_math")
def test_a05_realign_starts_from_observation_and_math_masks(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    meta = load_alpha(EXAMPLE).meta
    _, ctx = plan_ctx(root, meta, S5_DAYS[2])
    a, b = ctx.read("example/a.value"), ctx.read("example/b.value")
    pos = {t: list(ctx.axis.ids).index(i) for t, i in S5_IDS.items() if i in ctx.axis.ids}
    a0, b0 = ctx.align(a, b, coverage="union", fill_values=[0, 0])
    a1, _ = ctx.align(a0, b0, coverage="union")                                # zero -> keep NaN
    assert np.isnan(a1.values[-1, pos["D"], 0]) and not a1.filled[-1, pos["D"], 0]
    i0, _ = ctx.align(a, b, coverage="intersection")
    u1, _ = ctx.align(i0, b, coverage="union", fill_values=[0, 0])           # intersection -> union + zero
    direct, _ = ctx.align(a, b, coverage="union", fill_values=[0, 0])
    np.testing.assert_array_equal(u1.values, direct.values)
    np.testing.assert_array_equal(u1.effective_valid, direct.effective_valid)
    assert u1.values[-1, pos["A"], 0] == 10 and u1.values[-1, pos["E"], 0] == 50
    nan = (a - a) / (a - a)                                                    # undefined everywhere
    assert np.isnan(nan.values[-1]).all() and not nan.effective_valid.any() and not nan.observed_valid.any()


class TwoOutputs(Alpha):
    def compute(self, ctx):
        a, b = ctx.align(ctx.read("example/a.value"), ctx.read("example/b.value"), coverage="union",
                         fill_values=[0, 0])
        ctx.emit(x=a, y=b)


class ReadParent(Alpha):
    def compute(self, ctx):
        r = self.meta.reads[0]
        s = ctx.read(f"up.{self.meta.params['field']}")
        ctx.emit(out=s)
        ctx.seen = s


@pytest.mark.acceptance("A05", variant="fill_survives_commit")
def test_a05_upstream_fill_is_not_an_observation_downstream(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    reg = FamilyRegistry.load(root / "families")
    up = TwoOutputs(AlphaMeta("up", "1", "L1", ("x", "y"), (ReadDecl("example/a", ("value",)),
                                                             ReadDecl("example/b", ("value",)))))
    seen = {}

    class Down(ReadParent):
        def compute(self, ctx):
            s = ctx.read("up.x")
            seen["s"] = s
            ctx.emit(out=s)
    down = Down(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("up", ("x",), kind="alpha"),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((up.spec(reg), down.spec())), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, S5_DAYS[2])
    assert {k: r.status for k, r in rec.items()} == {"up": Status.FRESH, "down": Status.FRESH}
    frame = eng.store.read(rec["up"])
    assert frame.filter(pl.col("instrument_id") == S5_IDS["D"])["x__filled"].item() is True
    s = seen["s"]
    d = list(s.axis.ids).index(S5_IDS["D"])
    assert s.values[0, d, 0] == 0.0 and s.filled[0, d, 0] and not s.effective_valid[0, d, 0]
    a = list(s.axis.ids).index(S5_IDS["A"])
    assert s.effective_valid[0, a, 0]


@pytest.mark.acceptance("A05", variant="declared_parent_fields")
def test_a05_parent_fields_limited_to_declaration(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    reg = FamilyRegistry.load(root / "families")
    up = TwoOutputs(AlphaMeta("up", "1", "L1", ("x", "y"), (ReadDecl("example/a", ("value",)),
                                                             ReadDecl("example/b", ("value",)))))
    down = ReadParent(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("up", ("x",), kind="alpha"),),
                                params={"field": "y"}))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((up.spec(reg), down.spec())), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, S5_DAYS[2])
    assert rec["up"].status == Status.FRESH and rec["down"].status == Status.QUARANTINED
    assert rec["down"].diagnostics["evidence"]["declared"] == ["x"]


@pytest.mark.acceptance("A04", variant="anchor_window")
def test_a04_symbol_master_anchor_covers_every_window_row(tc03_root):
    S = oracle.sessions(tc03_root)
    meta = probe_meta(("tc03/events", ("size",), 2), anchor={"symbol_master": True})
    for di in S[14:19]:
        plan, ctx = plan_ctx(tc03_root, meta, di)
        s = ctx.read("tc03/events.size", lookback=2)
        mask = ctx.align(s, coverage="anchor").domain
        for k, d in enumerate(s.dates):
            assert set(ctx.axis.ids[mask[k]].tolist()) == set(oracle.ticker_table(tc03_root, d).values())


@pytest.mark.acceptance("A08", variant="daily_runner")
def test_a08_run_use_day_shares_one_scan(tc03_root, tmp_path):
    """The normal daily runner plans the whole DI first: one open and one map per partition, one axis."""
    S = oracle.sessions(tc03_root)
    registry, catalog, calendar = tc03(tc03_root)
    metas = random_metas(1000, seed=8)
    eng = Engine(catalog, calendar, Dag(tuple(WindowSum(m).spec(registry) for m in metas)),
                 OutputStore(tmp_path / "out"), access=DataAccess(catalog, calendar))
    run_use_day(eng, S[24])
    plans = [eng.planner.resolve(m.name, S[24]) for m in metas]
    partitions = {r.snapshot_id for p in plans for n in p.needs for r in n.chosen}
    acc = eng.access
    assert acc.scan.opens == len(partitions) and acc.maps.stats.builds == len(partitions)
    assert acc.stats.axes == 1


@pytest.mark.acceptance("A11", variant="bad_family_quarantines_only_its_group")
def test_a11_one_duplicate_family_does_not_abort_the_day(tmp_path):
    root = tmp_path / "mixed"
    w = Writer(root)
    w.calendar(DAYS)
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for t, i in (("AA", 1), ("BB", 2))])
    d, at = DAYS[1], stamp(DAYS[1])
    w.family("t/bad", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0})
    w.family("t/ok", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0})
    w.partition("t/bad", d, pl.DataFrame({"day": [d, d], "tk": ["AA", "AA"], "v": [1.0, 2.0],
                                          "available_time": [at, at]}), at)
    w.partition("t/ok", d, pl.DataFrame({"day": [d, d], "tk": ["AA", "BB"], "v": [1.0, 2.0],
                                         "available_time": [at, at]}), at)
    reg = FamilyRegistry.load(root / "families")
    bad = WindowSum(AlphaMeta("bad", "1", "L1", ("value",), (ReadDecl("t/bad", ("v",)),)))
    ok = WindowSum(AlphaMeta("ok", "1", "L1", ("value",), (ReadDecl("t/ok", ("v",)),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((bad.spec(reg), ok.spec(reg))), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, DAYS[2])
    assert rec["bad"].status == Status.QUARANTINED and rec["ok"].status == Status.FRESH
    assert rec["bad"].diagnostics["evidence"]["duplicate_ids"] == [1]


@pytest.mark.acceptance("A05", variant="realign_computed_with_fills")
def test_a05_realign_keeps_results_computed_from_fills(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    meta = load_alpha(EXAMPLE).meta
    _, ctx = plan_ctx(root, meta, S5_DAYS[2])
    a, b = ctx.align(ctx.read("example/a.value"), ctx.read("example/b.value"), coverage="union",
                     fill_values=[0, 0], sample="include_filled")
    total = a + b
    want = [10.0, 22.0, 33.0, 4.0, 50.0]
    assert total.rows()[1][:, 0].tolist() == want and total.effective_valid[-1, :5, 0].all()
    again = ctx.align(total, coverage="union", fill_value=0)
    assert again.rows()[1][:, 0].tolist() == want                                # fills are not redone
    np.testing.assert_array_equal(again.filled, total.filled)
    left, _ = ctx.align(total, a, coverage="left", fill_values=[0, 0])
    assert left.rows()[1][:, 0].tolist() == want


@pytest.mark.acceptance("A05", variant="absence_survives_commit")
def test_a05_structural_absence_and_null_stay_distinct_downstream(tmp_path):
    root, days = _fill_fixture(tmp_path / "fill")
    reg = FamilyRegistry.load(root / "families")

    class Up(Alpha):
        def compute(self, ctx):
            x, z = ctx.align(ctx.read("f/a.x"), ctx.read("f/b.z"), coverage="union", fill_values=[0, 0])
            ctx.emit(x=x)
    seen = {}

    class Down(Alpha):
        def compute(self, ctx):
            seen["s"] = s = ctx.read("up.x")
            ctx.emit(out=s)
    up = Up(AlphaMeta("up", "1", "L1", ("x",), (ReadDecl("f/a", ("x",)), ReadDecl("f/b", ("z",)))))
    down = Down(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("up", ("x",), kind="alpha"),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"), Dag((up.spec(reg), down.spec())),
                 OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, days[2])
    assert rec["up"].status == Status.FRESH and rec["down"].status == Status.FRESH
    s = seen["s"]
    pos = {t: list(s.axis.ids).index(i) for i, t in enumerate("PQRS", start=1)}
    assert s.observed_invalid[0, pos["Q"], 0] and not s.structural_absent[0, pos["Q"]]     # null field upstream
    assert s.structural_absent[0, pos["S"]] and not s.observed_invalid[0, pos["S"], 0]     # no key upstream
    assert s.filled[0, pos["Q"], 0] and s.filled[0, pos["S"], 0]
    assert s.observed_valid[0, pos["P"], 0] and s.values[0, pos["P"], 0] == 0.0           # a real zero


@pytest.mark.acceptance("A05", variant="l2_realign_keeps_committed_sums")
def test_a05_l2_realign_of_committed_sum(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    reg = FamilyRegistry.load(root / "families")
    up = load_alpha(EXAMPLE)
    got = {}

    class Down(Alpha):
        def compute(self, ctx):
            s = ctx.read("example_union_sum.alpha_001")
            got["union0"] = ctx.align(s, coverage="union", fill_value=0)
            got["keep"] = ctx.align(s, coverage="union")
            ctx.emit(out=got["union0"])
    down = Down(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("example_union_sum", ("alpha_001",), kind="alpha"),),
                          sample_policy="include_filled"))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"), Dag((up.spec(reg), down.spec())),
                 OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, S5_DAYS[2])
    want = [10.0, 22.0, 33.0, 4.0, 50.0]
    assert got["union0"].rows()[1][:, 0].tolist() == want == got["keep"].rows()[1][:, 0].tolist()
    assert got["union0"].effective_valid[0, :5, 0].all()
    assert eng.store.read(rec["down"])["out"].to_list() == want


@pytest.mark.acceptance("A05", variant="per_field_absence")
def test_a05_two_outputs_read_together_keep_per_field_absence(tmp_path):
    root, days = _fill_fixture(tmp_path / "fill")
    reg = FamilyRegistry.load(root / "families")

    class Up(Alpha):
        def compute(self, ctx):
            x, z = ctx.align(ctx.read("f/a.x"), ctx.read("f/b.z"), coverage="union", fill_values=[0, 0])
            ctx.emit(x=x, z=z)
    seen = {}

    class Down(Alpha):
        def compute(self, ctx):
            seen["both"] = s = ctx.read("up", fields=["x", "z"])
            seen["x"] = ctx.read("up.x")
            ctx.emit_rows(*seen["x"].rows())
    up = Up(AlphaMeta("up", "1", "L1", ("x", "z"), (ReadDecl("f/a", ("x",)), ReadDecl("f/b", ("z",)))))
    down = Down(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("up", ("x", "z"), kind="alpha"),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"), Dag((up.spec(reg), down.spec())),
                 OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, days[2])
    assert rec["down"].status == Status.FRESH
    for s in (seen["both"], seen["x"]):
        pos = {t: list(s.axis.ids).index(i) for i, t in enumerate("PQRS", start=1)}
        assert s.observed_invalid[0, pos["Q"], 0] and not s.structural_absent[0, pos["Q"], 0]    # x null at Q
        assert s.structural_absent[0, pos["S"], 0] and not s.observed_invalid[0, pos["S"], 0]    # no x key at S
    both = seen["both"]
    pos = {t: list(both.axis.ids).index(i) for i, t in enumerate("PQRS", start=1)}
    assert both.structural_absent[0, pos["P"], 1] and both.observed_valid[0, pos["S"], 1]       # z: absent at P


MASKS = ("structural_absent", "observed_invalid", "observed_valid", "filled")
OPS = (lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a / b)


def _absence_dag(tmp_path, compute, outputs=("out",)):
    """L1 emits x, y (f/a) and z (f/b) on union coverage with fill 0; `compute` is the L2 body."""
    root, days = _fill_fixture(tmp_path / "fill")
    reg = FamilyRegistry.load(root / "families")

    class Up(Alpha):
        def compute(self, ctx):
            a, z = ctx.align(ctx.read("f/a", fields=("x", "y")), ctx.read("f/b.z"), coverage="union",
                             fill_values=[0, 0])
            ctx.emit(x=a.field("x"), y=a.field("y"), z=z)

    class Down(Alpha):
        pass
    Down.compute = lambda self, ctx: compute(ctx)
    up = Up(AlphaMeta("up", "1", "L1", ("x", "y", "z"), (ReadDecl("f/a", ("x", "y")), ReadDecl("f/b", ("z",)))))
    down = Down(AlphaMeta("down", "1", "L2", outputs, (ReadDecl("up", ("x", "y", "z"), kind="alpha"),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"), Dag((up.spec(reg), down.spec())),
                 OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, days[2])
    assert rec["up"].status == Status.FRESH and rec["down"].status == Status.FRESH
    return eng, rec


@pytest.mark.acceptance("A05", variant="l2_sum_absence_ignores_co_read_fields")
def test_a05_l2_sum_absence_does_not_depend_on_co_read_fields(tmp_path):
    seen = {}

    def compute(ctx):
        x, y = ctx.read("up.x"), ctx.read("up.y")
        xz = ctx.read("up", fields=["x", "z"])
        x, xz, y = ctx.align(x, xz, y, coverage="union", fill_values=[0, 0, 0])
        seen.update(alone=x + y, grouped=(xz + y).field("x"), reversed=(y + xz).field("x"), pos=ctx.axis.ids)
        ctx.emit(alone=seen["alone"], grouped=seen["grouped"], reversed=seen["reversed"])
    eng, rec = _absence_dag(tmp_path, compute, ("alone", "grouped", "reversed"))
    s = list(seen["pos"]).index(4)                      # ticker S: only z has a source key
    for name in ("alone", "grouped", "reversed"):
        got = seen[name]
        assert got.structural_absent[0, s, 0] and not got.observed_invalid[0, s, 0], name
        for m in MASKS:
            np.testing.assert_array_equal(getattr(got, m), getattr(seen["alone"], m), err_msg=f"{name} {m}")
    frame = eng.store.read(rec["down"]).sort("instrument_id")
    row = frame.filter(pl.col("instrument_id") == 4)
    assert [row[f"{o}__absent"][0] for o in ("alone", "grouped", "reversed")] == [True, True, True]
    for o in ("grouped", "reversed"):
        assert frame[f"{o}__absent"].to_list() == frame["alone__absent"].to_list()
        assert frame[f"{o}__filled"].to_list() == frame["alone__filled"].to_list()


@pytest.mark.acceptance("A05", variant="co_read_invariance")
def test_a05_every_co_read_grouping_matches_single_field_math(tmp_path):
    checked = []

    def compute(ctx):
        one = {f: ctx.read(f"up.{f}") for f in "xyz"}
        for group in (("x", "y"), ("x", "z"), ("y", "z"), ("z", "x"), ("x", "y", "z")):
            both = ctx.read("up", fields=list(group))
            for f in group:                               # a field picked from a group is the single read
                for m in MASKS + ("key_coverage",):
                    np.testing.assert_array_equal(getattr(both.field(f), m), getattr(one[f], m), err_msg=f"{group} {f} {m}")
                np.testing.assert_array_equal(both.field(f).values, one[f].values)
            for other in "xyz":
                for k, op in enumerate(OPS):
                    for flip in (False, True):
                        got = op(one[other], both) if flip else op(both, one[other])
                        for f in group:
                            want = op(one[other], one[f]) if flip else op(one[f], one[other])
                            label = f"{group} {f} op{k} {other} flip={flip}"
                            np.testing.assert_array_equal(got.field(f).values, want.values, err_msg=label)
                            for m in MASKS:
                                np.testing.assert_array_equal(getattr(got.field(f), m), getattr(want, m),
                                                              err_msg=f"{label} {m}")
                            checked.append(label)
        ctx.emit(out=one["x"])
    _absence_dag(tmp_path, compute)
    assert len(checked) == 11 * 3 * 4 * 2


def test_frame_map_checks_order_even_for_same_lineage(tc03_root):
    _, catalog, calendar = tc03(tc03_root)
    access = DataAccess(catalog, calendar)
    day = calendar.sessions[1]
    for ids in ([1, 2], [2, 1], [2, 1]):
        frame = pl.DataFrame({"instrument_id": ids, "v": np.array(ids) * 10, "v__filled": np.array(ids) == 1})
        inp = FrameInput("f", frame, "same")
        series = AlphaContext(access, [], [inp], calendar.cutoff(day), day).read("f.v")
        np.testing.assert_array_equal(series.vector(), [10, 20])
        np.testing.assert_array_equal(series.filled[0, :, 0], [True, False])
    assert access.maps.stats.builds == 2 and access.maps.stats.hits == 1


@pytest.mark.parametrize("key", ["use_day", "instrument_id", "segment_pos"])
def test_reserved_output_cannot_replace_keys(key):
    day = date(2020, 1, 7)
    with pytest.raises(AlphaMetaError, match="reserved"):
        parse_meta(dict(name="x", version="1", level="L1", outputs=[key], reads=[dict(family="f", fields=["v"])]))
    with pytest.raises(Refusal, match="reserved"):
        output_frame(day, np.array([1, 2]), np.array([[22.], [11.]]), (key,))
    with pytest.raises(Refusal, match="reserved"):
        output_frame(day, np.array([1]), np.array([[22.]]), ("v",), {key: [True]})
    block = SegmentedBlock.build([1], [1], [[22.]], (key,), ("analyst",),
                                 dict(analyst=[1], revision=[1], sequence=[1], event_ns=[0], known_ns=[0], file_day=[0]))
    with pytest.raises(Refusal, match="reserved"):
        block.to_frame(day)


def test_fractional_cutoff_and_bad_time_are_isolated(tmp_path):
    day, di = date(2020, 1, 6), date(2020, 1, 7)
    writer = Writer(tmp_path / "fixture")
    writer.calendar([day, di])
    times = {"ok": ["2020-01-07T08:29:59.999999999+08:00", "2020-01-07T00:30:00Z",
                    "2020-01-07T08:30:00.000000001+08:00", "2020-01-07T08:30:00.001+08:00"],
             "bad": ["bad-time"], "naive": ["2020-01-07T08:30:00"],
             "precision": ["2020-01-07T08:30:00.0000000001+08:00"], "overflow": ["2299-01-07T08:30:00Z"]}
    for name, stamps in times.items():
        writer.family(name, dict(di_index="day", ii_index="instrument_id", di_shift_back_days=0,
                                 instrument_mapping="identity"))
        ids = list(range(1, len(stamps) + 1))
        frame = pl.DataFrame(dict(day=[day] * len(ids), instrument_id=ids, v=ids, available_time=stamps))
        writer.partition(name, day, frame, stamp(day))
    registry, catalog, calendar = tc03(writer.root)
    specs = tuple(WindowSum(probe_meta((name, ("v",), 1), name=name)).spec(registry) for name in times)
    engine = engine_for(writer.root, tmp_path / "store", specs)
    receipts = run_use_day(engine, di)
    assert receipts["ok"].status == Status.FRESH
    assert engine.store.read(receipts["ok"])["instrument_id"].to_list() == [1, 2]
    frame, late = read_partition(catalog, catalog.entries("ok", day)[0], ("v",), calendar.cutoff(di))
    assert frame["instrument_id"].to_list() == [1, 2] and late == 2
    for name in times.keys() - {"ok"}:
        assert receipts[name].status == Status.QUARANTINED
        with pytest.raises(Refusal):
            read_partition(catalog, catalog.entries(name, day)[0], ("v",), calendar.cutoff(di))
