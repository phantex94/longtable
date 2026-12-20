"""TC04 M-01 no information loss, M-03 revisions / staleness, M-06 aggregators chosen downstream."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quant_engine.operators.multivalue.alphas import load_multivalue_alpha, trimmed_mean
from quant_engine.operators.multivalue.case import case_engine
from quant_engine.utils.execution import release_engine

from . import oracle
from .helpers import frame_of, okw, records, run_all, strip, universe


@pytest.fixture(scope="module")
def base_run(tc04_root, tmp_path_factory, P):
    return run_all(tc04_root, tmp_path_factory.mktemp("m01") / "store", P)


def test_projected_segmented_parent_keeps_record_columns_and_source_type(tc04_root, tmp_path, P):
    params = replace(P, aggregates={k: P.aggregates[k] for k in ("mean", "median")})
    engine = case_engine(tc04_root, tmp_path / "store", params)
    try:
        day = engine.calendar.sessions[P.lookback + 2]
        parent = engine.run("mv_active", day)
        frame = engine.store.read(parent, ["eps"])
        assert "price_target" not in frame.columns
        assert {"segment_pos", "key.analyst_id", "key.fiscal_period", "known_at", "revision", "eps"} <= set(frame.columns)
        agg = engine.run("mv_agg", day)
        direct = engine.run("mv_direct", day)
        assert engine.store.read(agg).equals(engine.store.read(direct))
        data = json.loads((engine.store.root / "alpha_dictionary.json").read_text())
        assert data["groups"][agg.alpha_id]["inherited_tags"] == {"data_source_type": ["analyst_estimate"]}
        assert data["fields"][agg.alpha_id + ".mean"]["parents"] == [parent.alpha_id + ".eps"]
    finally:
        release_engine(engine)


@pytest.mark.acceptance("M-01")
def test_m01_active_set_equals_raw_reference_every_day_and_instrument(tc04_root, base_run, mv_evidence, P):
    eng, checked, cells, statuses = base_run, 0, 0, {}
    for di in eng.calendar.sessions:
        r, frame = frame_of(eng, "mv_active", di)
        status, resolved, depth, _ = oracle.expected_status(tc04_root, di, **okw(P))
        statuses[r.status.value] = statuses.get(r.status.value, 0) + 1
        assert r.status.value == status, di
        if status == "UNAVAILABLE":
            assert frame is None
            continue
        assert r.resolved_di == resolved.isoformat() and r.fallback_depth == depth
        _, want = oracle.active_set(tc04_root, resolved, **okw(P))
        got = records(frame)
        assert strip(got) == strip(want), di
        for inst in universe(tc04_root):                     # every (DI, instrument), absent = 0 records on both sides
            cells += 1
            assert len(got.get(inst, [])) == len(want.get(inst, []))
        checked += 1
    assert checked >= len(eng.calendar.sessions) - P.lookback - 1
    mv_evidence("m01_no_information_loss.json", {"days_checked": checked, "instrument_cells": cells,
                                                  "statuses": statuses, "equal": True})


@pytest.mark.acceptance("M-03")
def test_m03_newer_revision_replaces_older_and_history_keeps_both(tc04_root, base_run, mv_evidence, P):
    eng = base_run
    found = None
    for di in eng.calendar.sessions[P.lookback + 2:]:
        _, hist = oracle.active_set(tc04_root, di, view="history", **okw(P))
        if not isinstance(hist, dict):
            continue
        for inst, recs in hist.items():
            keys = {}
            for rec in recs:
                keys.setdefault((rec["analyst_id"], rec["fiscal_period"]), []).append(rec["revision"])
            multi = [k for k, v in keys.items() if len(v) > 1]
            if multi:
                found = (di, inst, multi[0], keys[multi[0]])
                break
        if found:
            break
    assert found, "fixture holds no in-window revision"
    di, inst, rkey, revs = found
    _, frame = frame_of(eng, "mv_active", di)
    got = [r for r in records(frame)[inst] if (r["analyst_id"], r["fiscal_period"]) == rkey]
    if got:   # the record may also be stale; then it has left the view entirely
        assert [r["revision"] for r in got] == [max(revs)]
    plan = eng.planner.resolve("mv_active", di)
    probe_alpha = load_multivalue_alpha(
        "mv_active",
        overrides={"outputs": ["eps"], "reads": [{"family": "analyst/eps", "fields": ["eps"], "lookback": P.lookback}],
                   "params": {"staleness_days": P.staleness_days}},
    )
    ctx = eng.data_access().context(plan, meta=probe_alpha.meta)
    ctx.params = {"staleness_days": P.staleness_days}
    history = ctx.read_multi("analyst/eps", ("eps",), view="history").block.segment(inst)
    pairs = list(zip(history["analyst_id"], history["fiscal_period"]))
    kept = sorted(int(r) for (a, f), r in zip(pairs, history["revision"]) if (a, f) == rkey)
    assert kept == sorted(revs)
    mv_evidence("m03_revision.json", {"use_day": di, "instrument": inst, "record": rkey, "history_revisions": kept,
                                      "asof_revisions": [r["revision"] for r in got]})


@pytest.mark.acceptance("M-03", variant="staleness")
def test_m03_staleness_window_drops_old_records(tc04_root, tmp_path, mv_evidence, P):
    rows = {}
    days = oracle.sessions(tc04_root)[P.lookback + 4:P.lookback + 10]
    for stale in (0, P.staleness_days // 2, P.staleness_days):
        p = replace(P, staleness_days=stale)
        eng = run_all(tc04_root, tmp_path / f"s{stale}", p, days=days)
        for di in days:
            _, frame = frame_of(eng, "mv_active", di)
            _, want = oracle.active_set(tc04_root, di, **okw(p))
            assert strip(records(frame)) == strip(want)
            ref = oracle.window(tc04_root, di, 0, P.lookback)[-1]
            ages = [(ref - r["event_time"].astimezone(oracle._tz(tc04_root)).date()).days
                    for recs in records(frame).values() for r in recs]
            assert all(a <= stale for a in ages)
            rows.setdefault(stale, []).append(frame.height)
    s = sorted(rows)
    assert sum(rows[s[0]]) < sum(rows[s[1]]) < sum(rows[s[2]])
    mv_evidence("m03_staleness.json", {"active_rows_by_staleness_days": rows})


def _l2_reference(root: Path, di, spec: dict, P) -> dict:
    data_day = oracle.sessions(root)[oracle.sessions(root).index(di) - 1]
    _, recs = oracle.active_set(root, di, **okw(P))
    how = spec["how"]
    fn = trimmed_mean if how.startswith("custom:") else how
    out = {}
    for inst, rs in recs.items():
        if spec.get("fiscal") == "fy1":
            rs = [r for r in rs if r["fiscal_period"] == data_day.year]
        out[inst] = oracle.aggregate(rs, fn, spec.get("field", "eps")) if rs or how == "count" else math.nan
    return out


@pytest.mark.acceptance("M-06")
def test_m06_every_aggregator_equals_direct_reference(tc04_root, base_run, mv_evidence, P):
    eng, worst, bitwise, cells = base_run, {}, {}, 0
    for di in eng.calendar.sessions:
        r1, direct = frame_of(eng, "mv_direct", di)
        r2, upstream = frame_of(eng, "mv_agg", di)
        if r2.status.value != "FRESH":
            continue
        assert direct["instrument_id"].to_list() == upstream["instrument_id"].to_list()
        for name, spec in P.aggregates.items():
            want = _l2_reference(tc04_root, di, spec, P)
            for frame in (direct, upstream):
                for inst, got in zip(frame["instrument_id"].to_list(), frame[name].to_list()):
                    ref = want.get(inst, 0.0 if spec["how"] == "count" else math.nan)
                    cells += 1
                    if math.isnan(ref):
                        assert got is None or math.isnan(got), (di, name, inst)
                        continue
                    err = abs(got - ref)
                    worst[name] = max(worst.get(name, 0.0), err)
                    bitwise[name] = bitwise.get(name, True) and got == ref
                    assert err <= 1e-12 * max(1.0, abs(ref)), (di, name, inst, got, ref)
            np.testing.assert_array_equal(direct[name].to_numpy(), upstream[name].to_numpy())
    mv_evidence("m06_aggregators.json", {"cells": cells, "max_abs_err": worst, "bitwise_equal_to_reference": bitwise,
                                         "tolerance": "1e-12 relative", "direct_equals_upstream": "bitwise"})
