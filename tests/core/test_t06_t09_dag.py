"""T-06..T-09: sparse carry-in, window gaps, same-use_day L1->L2->L3, degraded parents."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from quant_engine.api import AlphaSpec, Dag, Reason, Refusal, Status, load_aligned_day, resolve_training_day, run_use_day

from .. import fixtures as fx
from ..toy_ops import LINCOMB, barra_l1, engine, registry, ridge_dag


def _by_id(frame: pl.DataFrame, col: str) -> dict[int, float]:
    return dict(zip(frame["instrument_id"].to_list(), frame[col].to_list()))


@pytest.mark.acceptance("T-06")
def test_t06_sparse_source_carry_in_not_fallback(mock_root, tmp_path, capfd):
    src = mock_root("barra", "base")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry(), seasonal=True),)))
    receipts = [eng.run("barra_l1", d) for d in S[1:9]]
    assert all(r.status == Status.FRESH for r in receipts)  # no event day is not a missing partition
    assert not (eng.store.root / "fallback.jsonl").exists()
    assert "FALLBACK" not in capfd.readouterr().err
    ev0 = fx.read_raw(src, "aux/seasonal", S[0])
    ev5 = fx.read_raw(src, "aux/seasonal", S[5])
    for di, expect in ((S[3], _by_id(ev0, "value")), (S[6], _by_id(ev0, "value"))):
        plan = eng.planner.resolve("barra_l1", di)
        block = load_aligned_day(plan, eng.dag["barra_l1"], eng.catalog)
        got = dict(zip(block.ids.tolist(), block.arrays["aux/seasonal"][-1][:, 0].tolist()))
        assert set(expect) & set(got)
        for i, v in expect.items():
            if i in got:
                assert got[i] == v
    # S[5] event becomes known S[6] 11:00 -> first used at DI=S[7], never at DI=S[6]
    plan7 = eng.planner.resolve("barra_l1", S[7])
    seasonal = next(n for n in plan7.needs if n.spec.dataset == "aux/seasonal")
    assert [r.file_day for r in seasonal.chosen] == [S[0], S[5]]
    block7 = load_aligned_day(plan7, eng.dag["barra_l1"], eng.catalog)
    got7 = dict(zip(block7.ids.tolist(), block7.arrays["aux/seasonal"][-1][:, 0].tolist()))
    assert set(_by_id(ev5, "value")) & set(got7)
    for i, v in _by_id(ev5, "value").items():
        if i in got7:
            assert got7[i] == v
    # a known but corrupt event is not skipped silently: the whole group falls back
    bad = fx.copy_fixture(src, tmp_path / "corrupt")
    fx.partition_path(bad, "aux/seasonal", S[5]).write_bytes(b"garbage")
    eng2 = engine(bad, tmp_path / "out2", Dag((barra_l1(registry(), seasonal=True),)))
    assert eng2.run("barra_l1", S[6]).status == Status.FRESH          # S[5] event not yet known
    r7 = eng2.run("barra_l1", S[7])
    assert (r7.status, r7.fallback_reason) == (Status.FALLBACK, Reason.CORRUPT_PARTITION.value)


def _window_engine(root, store):
    return engine(root, store, Dag((barra_l1(registry(), lookback=2),)))


@pytest.mark.acceptance("T-07")
def test_t07_internal_window_gap_never_shortens(mock_root, tmp_path):
    src = mock_root("barra", "base")
    S = fx.sessions(src)
    root = fx.copy_fixture(src, tmp_path / "gap")
    fx.mark_missing(root, "barra/raw_alpha", S[3])
    eng = _window_engine(root, tmp_path / "out")
    rec = {i: eng.run("barra_l1", S[i]) for i in range(1, 8)}
    assert [rec[i].status for i in (1, 2)] == [Status.UNAVAILABLE, Status.UNAVAILABLE]  # window before history
    assert rec[3].status == Status.FRESH
    assert (rec[4].status, rec[4].fallback_reason, rec[4].fallback_depth) == (Status.FALLBACK, "missing_partition", 1)
    for i, depth in ((5, 2), (6, 3)):
        assert (rec[i].status, rec[i].fallback_reason, rec[i].fallback_depth) == \
            (Status.FALLBACK, Reason.HISTORY_WINDOW_INCOMPLETE.value, depth)
        assert rec[i].resolved_di == S[3].isoformat()
    assert rec[7].status == Status.FRESH
    events = [json.loads(line) for line in (eng.store.root / "fallback.jsonl").read_text().splitlines()]
    assert [event["requested_di"] for event in events] == [S[i].isoformat() for i in (4, 5, 6)]
    for event, i in zip(events, (4, 5, 6)):
        source, = event["trigger"]["sources"]
        assert source["file_days"] == [d.isoformat() for d in S[i - 3:i]]
        assert source["failed_file_day"] == S[3].isoformat()
        assert source["reason"] == rec[i].fallback_reason
        assert event["source_file_days"] == rec[3].source_file_days
    # FRESH day uses the full 3-session window: hand mean of the three raw files
    out = eng.store.read(rec[7])
    raw = [_by_id(fx.read_raw(root, "barra/raw_alpha", S[k]), "alpha_000") for k in (4, 5, 6)]
    assert out.height > 0
    for i, v in _by_id(out, "roll").items():
        vals = [r.get(i, np.nan) for r in raw]
        want = np.mean(vals)
        assert (np.isnan(v) and np.isnan(want)) or v == want
    # corrupt latest file: same fallback discipline, reason recorded
    bad = fx.copy_fixture(src, tmp_path / "corrupt")
    fx.partition_path(bad, "barra/raw_alpha", S[4]).write_bytes(b"not a parquet file")
    eng2 = _window_engine(bad, tmp_path / "out2")
    r5, r6 = eng2.run("barra_l1", S[5]), eng2.run("barra_l1", S[6])
    assert (r5.status, r5.fallback_reason) == (Status.FALLBACK, Reason.CORRUPT_PARTITION.value)
    assert (r6.status, r6.fallback_reason) == (Status.FALLBACK, Reason.HISTORY_WINDOW_INCOMPLETE.value)


@pytest.mark.acceptance("T-08")
def test_t08_l1_l2_l3_same_use_day(mock_root, tmp_path):
    src = mock_root("ridge", "base")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", ridge_dag(registry()))
    for d in S[2:9]:
        run_use_day(eng, d)
    di = S[5]
    p_pv, p_alt = eng.planner.resolve("l1_pv", di), eng.planner.resolve("l1_alt", di)
    p_l2, p_l3 = eng.planner.resolve("l2_a", di), eng.planner.resolve("l3", di)
    assert p_pv.source_file_days() == {"ridge/raw/pv": [S[4].isoformat()]}      # offset 1, shift 0
    assert p_alt.source_file_days() == {"ridge/raw/alt": [S[3].isoformat()]}    # offset 1, shift 1
    assert p_l2.needs == () and p_l3.needs == ()                                 # no raw read, no second shift
    assert {p.requested_di for p in p_l2.parents + p_l3.parents} == {di}
    l2 = _by_id(eng.store.read(eng.store.receipt("l2_a", di.isoformat(), eng.catalog.snapshot)), "s")
    l3 = _by_id(eng.store.read(eng.store.receipt("l3", di.isoformat(), eng.catalog.snapshot)), "final")
    pv = _by_id(fx.read_raw(src, "ridge/raw/pv", S[4]), "alpha_000")
    alt = _by_id(fx.read_raw(src, "ridge/raw/alt", S[3]), "alpha_001")
    for i, v in l2.items():
        want = 2.0 * pv[i] - alt.get(i, np.nan)
        assert (np.isnan(v) and np.isnan(want)) or v == want
        want3 = (want + (0.5 * pv[i] + 0.5 * alt.get(i, np.nan))) / 2
        assert (np.isnan(l3[i]) and np.isnan(want3)) or np.isclose(l3[i], want3, rtol=0, atol=1e-15)
    order = [a for a, d in eng.kernel_runs if d == di.isoformat()]
    assert order.index("l3") > max(order.index("l2_a"), order.index("l2_b")) > max(order.index("l1_pv"), order.index("l1_alt"))
    with pytest.raises(Refusal):  # an L2 that re-applies alpha_offset is refused at DAG build time
        Dag((eng.dag["l1_pv"], AlphaSpec("bad", "L2", 1, (), ("l1_pv",), ("s",), LINCOMB)))
    with pytest.raises(Refusal):  # L3 consumes L2 only, never L1 directly
        Dag((eng.dag["l1_pv"], AlphaSpec("bad", "L3", 0, (), ("l1_pv",), ("s",), LINCOMB)))


@pytest.mark.acceptance("T-09")
def test_t09_degraded_parent_whole_child_carry(mock_root, tmp_path, capfd):
    src = mock_root("ridge", "timing")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", ridge_dag(registry()))
    rec = {d: run_use_day(eng, d) for d in S[2:9]}
    audit = eng.store.root / "fallback.jsonl"
    lines = audit.read_text().splitlines()
    events = {e["commit_seq"]: e for e in map(json.loads, lines)}
    assert capfd.readouterr().err.count("WARNING") == len(events) == len(lines)
    for i, depth in ((3, 1), (4, 2)):
        day = rec[S[i]]
        assert day["l1_pv"].status == Status.FALLBACK and day["l1_alt"].status == Status.FRESH
        for child in ("l2_a", "l2_b", "l3"):
            r = day[child]
            assert (r.status, r.fallback_reason, r.fallback_depth, r.resolved_di) == \
                (Status.FALLBACK, Reason.PARENT_DEGRADED.value, depth, S[2].isoformat())
            same = eng.store.read(rec[S[2]][child]).drop("use_day")
            assert eng.store.read(r).drop("use_day").equals(same)
            parents = events[r.commit_seq]["trigger"]["parents"]
            expected = {"l2_a", "l2_b"} if child == "l3" else {"l1_pv"}
            assert {p["output_group"]: p["status"] for p in parents} == {p: "FALLBACK" for p in expected}
    # training: a sample day whose features fell back is EXCLUDED and counted nowhere
    fit_cutoff = eng.calendar.cutoff(S[12])
    needs = [resolve_training_day(S[t], "ridge/label", "ridge/weight", eng.catalog, eng.calendar, fit_cutoff,
                                  feature_plans=_features(eng, S[t + 1])) for t in range(1, 7)]
    status = {n.sample_data_day: (n.status, n.reason) for n in needs}
    assert status[S[2]] == (Status.EXCLUDED, Reason.FEATURE_DEGRADED)
    assert status[S[3]] == (Status.EXCLUDED, Reason.FEATURE_DEGRADED)
    assert "FALLBACK" not in capfd.readouterr().err
    assert run_use_day(eng, S[3]) == rec[S[3]]
    replay = capfd.readouterr().err.splitlines()
    assert len(replay) == 1 and "FALLBACK reuse count=4" in replay[0]
    assert audit.read_text().splitlines() == lines
    assert status[S[1]][0] == Status.FRESH
    used = [n.sample_data_day for n in needs if n.status == Status.FRESH]
    assert len(used) == len(set(used)) and S[2] not in used and S[3] not in used
    # any degraded required feature excludes the day: here only l1_alt falls back (alt file S[0] missing)
    root = fx.copy_fixture(mock_root("ridge", "base"), tmp_path / "alt")
    fx.mark_missing(root, "ridge/raw/alt", S[0])
    eng2 = engine(root, tmp_path / "out2", ridge_dag(registry()))
    assert eng2.planner.resolve("l1_pv", S[2]).status == Status.FRESH
    need = resolve_training_day(S[1], "ridge/label", "ridge/weight", eng2.catalog, eng2.calendar, fit_cutoff,
                                feature_plans=_features(eng2, S[2]))
    assert (need.status, need.reason) == (Status.EXCLUDED, Reason.FEATURE_DEGRADED)
    with pytest.raises(Refusal):  # the gate cannot be switched off by passing no features
        resolve_training_day(S[1], "ridge/label", "ridge/weight", eng2.catalog, eng2.calendar, fit_cutoff,
                             feature_plans=())


def _features(eng, use_day):
    return tuple(eng.planner.resolve(n, use_day) for n in ("l1_pv", "l1_alt"))
