"""TC03 A04 (coverage over N sources), A05 (fill policies and masks), A06 (map signatures and reuse)."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import DataAccess
from quant_engine.api import Refusal

from . import oracle
from .helpers import plan_ctx, probe_meta, tc03

READS = (("tc03/market", ("close",), 1), ("tc03/risk", ("beta",), 1), ("tc03/flow", ("net_flow",), 1))


def _three(root, di, **kw):
    meta = probe_meta(*READS, anchor={"symbol_master": True}, **kw)
    plan, ctx = plan_ctx(root, meta, di)
    return plan, ctx, [ctx.read(f"{f}.{c[0]}") for f, c, _ in READS]


def _keys(root, plan, s) -> list[set]:
    out = []
    for (fam, cols, _), series in zip(READS, s):
        out.append(set(oracle.daily(root, fam, series.file_days[-1], plan.cutoff, cols)))
    return out


@pytest.mark.acceptance("A04")
def test_a04_coverage_n_sources(tc03_root, access_evidence):
    S = oracle.sessions(tc03_root)
    rows = []
    for di in (S[5], S[11], S[19], S[26]):
        plan, ctx, s = _three(tc03_root, di)
        a, b, c = _keys(tc03_root, plan, s)
        listed = set(oracle.ticker_table(tc03_root, plan.data_day).values())
        expected = {"intersection": a & b & c, "union": a | b | c, "left": a, "right": c, "anchor": listed}
        for cov, want in expected.items():
            out = ctx.align(*s, coverage=cov, base={"left": 0, "right": 2}.get(cov))
            for series in out:
                ids, _ = series.rows()
                assert ids.tolist() == sorted(want)                         # key and order
            for before, after in zip(s, out):                               # original masks unchanged
                np.testing.assert_array_equal(before.key_coverage, after.key_coverage)
                np.testing.assert_array_equal(before.observed_valid, after.observed_valid)
            rows.append({"use_day": di, "coverage": cov, "rows": len(want)})
        with pytest.raises(Refusal, match="explicit base"):
            ctx.align(*s, coverage="left")                                  # N > 2 needs an explicit base
        two = ctx.align(s[0], s[2], coverage="right")                       # N = 2: right = second input
        assert two[0].rows()[0].tolist() == sorted(c)
    access_evidence("a04_coverage.json", {"families": [r[0] for r in READS], "cases": rows})


@pytest.mark.acceptance("A04", variant="anchor_mismatch")
def test_a04_different_axes_never_combine_by_position(tc03_root):
    S = oracle.sessions(tc03_root)
    _, _, s1 = _three(tc03_root, S[5])
    _, _, s2 = _three(tc03_root, S[26])
    with pytest.raises(Refusal, match="anchor_mismatch"):
        s1[0] + s2[0]


def _fill_fixture(root):
    """One family with a real 0.0, a null field and an absent key; a second family on other keys."""
    days = [oracle_day(1), oracle_day(2), oracle_day(3)]
    w = Writer(root)
    w.calendar(days)
    w.family("f/a", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0})
    w.family("f/b", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0})
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for i, t in enumerate("PQRSTU", start=1)])
    d = days[1]
    w.partition("f/a", d, pl.DataFrame({"d": [d] * 3, "t": ["P", "Q", "R"], "x": [0.0, None, 3.0],
                                        "y": [1.0, 2.0, None], "available_time": [stamp(d)] * 3}), stamp(d))
    w.partition("f/b", d, pl.DataFrame({"d": [d] * 2, "t": ["R", "S"], "z": [5.0, 6.0],
                                        "available_time": [stamp(d)] * 2}), stamp(d))
    return root, days


def oracle_day(k):
    from datetime import date
    return [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)][k - 1]


@pytest.mark.acceptance("A05")
def test_a05_fill_policies_and_masks(tmp_path):
    root, days = _fill_fixture(tmp_path / "fill")
    meta = probe_meta(("f/a", ("x", "y"), 1), ("f/b", ("z",), 1), anchor={"symbol_master": True})
    _, ctx = plan_ctx(root, meta, days[2])
    a, b = ctx.read("f/a", fields=("x", "y")), ctx.read("f/b.z")
    pos = {t: list(ctx.axis.ids).index(i) for i, t in enumerate("PQRSTU", start=1)}
    # keep NaN: union coverage, nothing written
    ka, kb = ctx.align(a, b, coverage="union")
    assert np.isnan(ka.values[-1, pos["S"]]).all() and not ka.filled.any()
    # zero for every field of a, constant for b
    za, cb = ctx.align(a, b, coverage="union", fill_values=[0, -1.5])
    assert za.values[-1, pos["P"], 0] == 0.0 and za.observed_valid[-1, pos["P"], 0]       # real zero: observed
    assert za.values[-1, pos["S"], 0] == 0.0 and za.filled[-1, pos["S"], 0]              # filled zero: not observed
    assert za.structural_absent[-1, pos["S"], 0] and not za.observed_valid[-1, pos["S"], 0]
    assert za.filled[-1, pos["Q"], 0] and za.observed_invalid[-1, pos["Q"], 0]           # null field, key present
    assert not za.structural_absent[-1, pos["Q"], 0]
    assert cb.values[-1, pos["P"], 0] == -1.5 and cb.filled[-1, pos["P"], 0]
    # per field: x -> 0, y -> keep NaN
    fa, _ = ctx.align(a, b, coverage="union", fill_values=[{"x": 0.0, "y": None}, None])
    assert fa.values[-1, pos["R"], 1] != fa.values[-1, pos["R"], 1] and fa.values[-1, pos["S"], 0] == 0.0
    # anchor: T and U are in neither family; filled 0 keeps the "never observed" marks
    xa, xb = ctx.align(a, b, coverage="anchor", fill_values=[0, 0])
    for t in "TU":
        assert xa.values[-1, pos[t], 0] == 0 and xb.values[-1, pos[t], 0] == 0
        assert xa.structural_absent[-1, pos[t], 0] and xb.structural_absent[-1, pos[t], 0]
        assert not xa.effective_valid[-1, pos[t], 0]                                      # default: observed only
    inc = ctx.align(a, b, coverage="anchor", fill_values=[0, 0], sample="include_filled")[0]
    assert inc.effective_valid[-1, pos["T"], 0]
    with pytest.raises(Refusal):
        ctx.align(a, b, fill_values=[{"nope": 1.0}, None])


@pytest.mark.acceptance("A06")
def test_a06_maps_follow_signatures_not_policies(tc03_root, access_evidence):
    S = oracle.sessions(tc03_root)
    registry, catalog, calendar = tc03(tc03_root)
    access = DataAccess(catalog, calendar)
    meta = probe_meta(("tc03/market", ("close", "volume"), 1), ("tc03/risk", ("beta",), 1),
                      anchor={"symbol_master": True})
    _, ctx = plan_ctx(tc03_root, meta, S[12], access)
    close, beta = ctx.read("tc03/market.close"), ctx.read("tc03/risk.beta")
    builds = access.maps.stats.builds
    for cov in ("intersection", "union", "left", "right", "anchor"):
        for fill in (None, 0, 2.5):
            ctx.align(close, beta, coverage=cov, fill_value=fill)
    assert access.maps.stats.builds == builds                       # coverage / fill switches build no map
    blocks = access.blocks.stats.builds
    ctx.read("tc03/market.volume")                                  # another field of the same layout
    assert access.maps.stats.builds == builds and access.blocks.stats.builds == blocks + 1
    _, again = plan_ctx(tc03_root, meta, S[12], access)            # same signature again: hits only
    hits = access.maps.stats.hits
    again.read("tc03/market.close")
    assert access.maps.stats.builds == builds and access.maps.stats.hits > hits
    # layout change: S[5] has one market row known after the next cutoff -> its own layout token, own map
    _, late = plan_ctx(tc03_root, meta, S[6], access)
    late.read("tc03/market.close")
    tokens = {k[4] for k in access.maps._items if k[0] == "exact" and k[2].startswith("tc03/market")}
    assert any(t.startswith("known<=") for t in tokens) and "all" in tokens
    access_evidence("a06_map_reuse.json", {"map_builds": access.maps.stats.builds, "map_hits": access.maps.stats.hits,
                                           "block_builds": access.blocks.stats.builds,
                                           "policy_switches_without_new_map": 15, "layout_tokens": sorted(tokens)})


@pytest.mark.acceptance("A06", variant="snapshot_change")
def test_a06_new_revision_invalidates(tc03_root):
    """The as-of map over fundamental changes key when r1 replaces r0; replay at the old cutoff reuses r0."""
    S = oracle.sessions(tc03_root)
    registry, catalog, calendar = tc03(tc03_root)
    access = DataAccess(catalog, calendar)
    meta = probe_meta(("tc03/fundamental", ("eps",), 1))
    old = plan_ctx(tc03_root, meta, S[7], access)[1].read("tc03/fundamental.eps")
    builds = access.maps.stats.builds
    new = plan_ctx(tc03_root, meta, S[9], access)[1].read("tc03/fundamental.eps")
    assert access.maps.stats.builds == builds + 1 and old.lineage != new.lineage
    replay = plan_ctx(tc03_root, meta, S[7], access)[1].read("tc03/fundamental.eps")
    np.testing.assert_array_equal(replay.values, old.values)        # the newer revision never leaks backwards
