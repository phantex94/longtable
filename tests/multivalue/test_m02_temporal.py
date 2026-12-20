"""TC04 M-02: alpha_offset 1 + di_shift_back_days 0/1/2, cutoff, late rows, holidays / year end, whole-output
fallback (depth 1, 2, recovery, no predecessor), parent degraded -> L2/L3 fallback, future-input perturbation."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from mock.tc04 import FAMILY, apply_fault
from quant_engine.access.multivalue import DAY_NS, asof_view
from quant_engine.eval.access.parity import compare_store
from quant_engine.operators.multivalue.case import GROUPS
from quant_engine.segmented import SegmentedBlock

from . import oracle
from .helpers import frame_of, okw, records, run_all, strip

YEAR_END_DIS = (date(2020, 12, 28), date(2021, 1, 4), date(2021, 1, 5))


@pytest.mark.acceptance("M-02", variant="shift")
@pytest.mark.parametrize("shift", [0, 1, 2])
def test_m02_shift_file_days_and_visibility(tc04_root, tmp_path, shift, mv_evidence, P):
    p = replace(P, shift=shift)
    eng = run_all(tc04_root, tmp_path / "store", p)
    cal = eng.calendar
    sample = {}
    for di in cal.sessions:
        r, frame = frame_of(eng, "mv_active", di)
        status, resolved, depth, _ = oracle.expected_status(tc04_root, di, **okw(p))
        assert r.status.value == status, di
        if status != "FRESH":
            continue
        latest = cal.prev_td(cal.prev_td(di, 1), shift)
        want_days = oracle.window(tc04_root, di, shift, P.lookback)
        assert want_days[-1] == latest
        assert r.source_file_days[FAMILY] == {
            "first": want_days[0].isoformat(), "last": want_days[-1].isoformat(), "count": len(want_days), "rev": "r0"}
        _, want = oracle.active_set(tc04_root, di, **okw(p))
        assert strip(records(frame)) == strip(want), di
        if frame.height:
            assert frame["file_day"].max() <= latest                          # no DI / future file visible
            assert frame["known_at"].max() <= cal.cutoff(di)                  # nothing known after the cutoff
        if di in YEAR_END_DIS:
            sample[di.isoformat()] = {"data_day": cal.prev_td(di, 1).isoformat(), "latest_file_day": latest.isoformat(),
                                      "window": r.source_file_days[FAMILY], "rows": frame.height}
    assert set(sample) == {d.isoformat() for d in YEAR_END_DIS}               # holidays and year end covered
    mv_evidence(f"m02_shift{shift}.json", {"shift": shift, "alpha_offset": 1, "year_end_and_holiday_days": sample})


@pytest.mark.acceptance("M-02", variant="late_rows")
def test_m02_row_known_after_cutoff_inside_on_time_file(tc04_root, tmp_path, mv_evidence, P):
    cal = oracle.sessions(tc04_root)
    eng = run_all(tc04_root, tmp_path / "store", P, days=cal)
    shown = None
    for k in range(P.lookback, len(cal) - 2):
        rows, _ = oracle.partition_rows(tc04_root, cal[k], oracle.cutoff(tc04_root, cal[k + 2]))
        late = [r for r in rows if datetime.fromisoformat(r["available_time"]) > oracle.cutoff(tc04_root, cal[k + 1])]
        for r in late:
            key = (r["analyst_id"], r["fiscal_period"], r["revision_id"])
            on_day = lambda di: [(x["analyst_id"], x["fiscal_period"], x["revision"])  # noqa: E731
                                 for x in records(frame_of(eng, "mv_active", di)[1]).get(r["instrument_id"], [])]
            assert key not in on_day(cal[k + 1])                     # on-time file, late row: not visible yet
            _, hist = oracle.active_set(tc04_root, cal[k + 2], **okw(P))
            if key in [(x["analyst_id"], x["fiscal_period"], x["revision"]) for x in hist.get(r["instrument_id"], [])]:
                assert key in on_day(cal[k + 2])                     # visible at the next cutoff
                shown = {"file_day": cal[k], "instrument": r["instrument_id"], "record": key,
                         "available_time": r["available_time"], "hidden_at": cal[k + 1], "visible_at": cal[k + 2]}
        r_on_time = frame_of(eng, "mv_active", cal[k + 1])[0]
        assert r_on_time.status.value == "FRESH"                     # the partition itself stays ready
        if shown:
            break
    assert shown
    mv_evidence("m02_late_row.json", shown)


def _chain(eng, day: date, group: str = "mv_active") -> dict:
    r = eng.store.receipt(group, day.isoformat(), eng.catalog.snapshot)
    return {"status": r.status.value, "requested_di": r.requested_di, "resolved_di": r.resolved_di,
            "depth": r.fallback_depth, "reason": r.fallback_reason, "rows": r.row_count}


@pytest.mark.acceptance("M-02", variant="fallback")
@pytest.mark.parametrize("kind,first_reason", [("late", "not_available_at_cutoff"), ("missing", "missing_partition"),
                                               ("not_committed", "not_committed"), ("corrupt", "corrupt_partition")])
def test_m02_whole_output_fallback_depth_and_recovery(tc04_copy, tmp_path, kind, first_reason, mv_evidence, P):
    k, w = P.lookback + 14, P.lookback
    apply_fault(tc04_copy, kind, k)
    cal = oracle.sessions(tc04_copy)
    eng = run_all(tc04_copy, tmp_path / "store", P, days=cal[k - 2:k + w + 3])
    good = cal[k]                                                  # DI cal[k] reads file day cal[k-1]: fresh
    chain = {d.isoformat(): _chain(eng, d) for d in cal[k:k + w + 3]}
    assert chain[good.isoformat()]["status"] == "FRESH"
    first = chain[cal[k + 1].isoformat()]
    assert (first["status"], first["resolved_di"], first["depth"], first["reason"]) == \
        ("FALLBACK", good.isoformat(), 1, first_reason)
    second = chain[cal[k + 2].isoformat()]
    assert (second["status"], second["resolved_di"], second["depth"], second["reason"]) == \
        ("FALLBACK", good.isoformat(), 2, "history_window_incomplete")
    recover = cal[k + 3] if kind == "late" else cal[k + w + 1]        # late arrives; a hole leaves the 6-day window
    assert chain[recover.isoformat()]["status"] == "FRESH"
    for d in cal[k + 1:k + w + 3]:
        status, resolved, depth, _ = oracle.expected_status(tc04_copy, d, **okw(P))
        assert (chain[d.isoformat()]["status"], chain[d.isoformat()]["depth"]) == (status, depth), d
        if status == "FALLBACK":                                    # carried rows are the resolved day's, unchanged
            assert frame_of(eng, "mv_active", d)[1].drop("use_day").equals(
                frame_of(eng, "mv_active", resolved)[1].drop("use_day"))
            for child in GROUPS[2:]:                                # L2 / L3 on the multi-value L1: parent degraded
                c = _chain(eng, d, child)
                assert (c["status"], c["reason"], c["resolved_di"]) == ("FALLBACK", "parent_degraded", resolved.isoformat())
    mv_evidence(f"m02_fallback_{kind}.json", {"fault": f"{kind}@{cal[k].isoformat()}", "chain": chain,
                                              "children": {d.isoformat(): {g: _chain(eng, d, g) for g in GROUPS[1:]}
                                                           for d in cal[k + 1:k + 3]}})


@pytest.mark.acceptance("M-02", variant="no_predecessor")
def test_m02_no_legal_predecessor_is_unavailable(tc04_copy, tmp_path, mv_evidence, P):
    w = P.lookback
    apply_fault(tc04_copy, "missing", w - 1)                            # file day of the first complete window
    cal = oracle.sessions(tc04_copy)
    eng = run_all(tc04_copy, tmp_path / "store", P, days=cal[:2 * w + 2])
    chain = {d.isoformat(): _chain(eng, d) for d in cal[w - 1:2 * w + 2]}
    first = chain[cal[w].isoformat()]
    assert (first["status"], first["resolved_di"], first["rows"]) == ("UNAVAILABLE", None, 0)
    assert first["reason"] == "missing_partition"
    assert all(chain[d.isoformat()]["status"] == "UNAVAILABLE" for d in cal[w:2 * w])
    assert chain[cal[2 * w].isoformat()]["status"] == "FRESH"
    for g in GROUPS[2:]:
        assert _chain(eng, cal[w], g)["status"] == "UNAVAILABLE"
    mv_evidence("m02_no_predecessor.json", chain)


def _perturb_future(root: Path, di: date) -> int:
    """Rewrite every partition after the latest file day of DI and every row of it known after cutoff(DI)."""
    cal = oracle.sessions(root)
    latest, at = cal[cal.index(di) - 1], oracle.cutoff(root, di)
    lines = [json.loads(t) for t in (root / "partitions.jsonl").read_text().splitlines() if t.strip()]
    changed = 0
    for x in lines:
        day = date.fromisoformat(x["file_day"])
        if x["status"] != "committed" or day < latest:
            continue
        frame = pl.read_parquet(root / x["path"])
        future = pl.lit(day > latest) | (pl.col("available_time").str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
                                          > pl.lit(at))
        frame = frame.with_columns(pl.when(future).then(pl.col("eps") * 3 + 1).otherwise(pl.col("eps")).alias("eps"))
        if day > latest and frame.height:
            frame = pl.concat([frame, frame.head(1).with_columns(pl.col("revision_id") + 100,
                                                                pl.col("sequence_id") + 10**6)])
            x["row_count"] = frame.height
        frame.write_parquet(root / x["path"])
        changed += 1
    (root / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return changed


@pytest.mark.acceptance("M-02", variant="future_perturbation")
def test_m02_future_input_perturbation_leaves_past_outputs_unchanged(tc04_root, tc04_copy, tmp_path, mv_evidence, P):
    cal = oracle.sessions(tc04_root)
    t = P.lookback + 19
    di = cal[t]
    changed = _perturb_future(tc04_copy, di)
    days = cal[:t + 1]
    run_all(tc04_root, tmp_path / "base", P, days=days, snapshot="tc04")
    run_all(tc04_copy, tmp_path / "perturbed", P, days=days, snapshot="tc04")
    report = compare_store(tmp_path / "base", tmp_path / "perturbed")
    assert report["receipts"] == len(days) * len(GROUPS)
    assert report["semantic_exact"] and report["mask_exact"] and report["bitwise_equal"], report["differences"]
    after = run_all(tc04_copy, tmp_path / "perturbed_next", P, days=cal[t + 1:t + 2], snapshot="tc04")
    base_next = run_all(tc04_root, tmp_path / "base_next", P, days=cal[t + 1:t + 2], snapshot="tc04")
    assert not frame_of(after, "mv_active", cal[t + 1])[1].equals(frame_of(base_next, "mv_active", cal[t + 1])[1])
    mv_evidence("m02_future_perturbation.json", {"di": di, "partitions_changed": changed, "compare": report,
                                                 "next_day_differs": True})


def test_bounds_applied_before_latest_revision():
    """Future economic-day or post-cutoff revisions must not shadow earlier eligible revisions."""
    # rev 0 on Jan 1 (valid), rev 1 on Jan 3 (internally valid future day)
    z = SegmentedBlock.build(
        [1], [1, 1], [[10.0], [88.0]], ("eps",), ("analyst",),
        {"analyst": [1, 1], "revision": [0, 1], "sequence": [1, 2],
         "event_ns": [10 * 3600 * 10**9, 2 * DAY_NS + 10 * 3600 * 10**9],
         "known_ns": [19 * 3600 * 10**9, 2 * DAY_NS + 19 * 3600 * 10**9],
         "file_day": [0, 2]},
    )
    view = asof_view(z, date(1970, 1, 1), 7, timezone.utc)
    assert view.values.ravel().tolist() == [10.0]
    assert view.columns["revision"].tolist() == [0]

    # rev 0 known before cutoff, rev 1 known after cutoff (same file_day Jan 1)
    z2 = SegmentedBlock.build(
        [1], [1, 1], [[12.0], [99.0]], ("eps",), ("analyst",),
        {"analyst": [1, 1], "revision": [0, 1], "sequence": [1, 2],
         "event_ns": [10 * 3600 * 10**9, 15 * 3600 * 10**9],
         "known_ns": [19 * 3600 * 10**9, DAY_NS + 9 * 3600 * 10**9],
         "file_day": [0, 0]},
    )
    cutoff = datetime(1970, 1, 2, 8, 30, tzinfo=timezone.utc)
    view2 = asof_view(z2, date(1970, 1, 1), 7, timezone.utc, cutoff=cutoff)
    assert view2.values.ravel().tolist() == [12.0]
    assert view2.columns["revision"].tolist() == [0]


def test_future_event_in_partition_quarantines_engine_and_oracle(tc04_copy, tmp_path, P):
    """Injecting a future event_time into a committed partition quarantines mv_active and matches oracle."""
    cal = oracle.sessions(tc04_copy)
    k = P.lookback + 10
    lines = [json.loads(t) for t in (tc04_copy / "partitions.jsonl").read_text().splitlines() if t.strip()]
    target = next(x for x in lines if x["file_day"] == cal[k].isoformat())
    frame = pl.read_parquet(tc04_copy / target["path"])
    assert frame.height > 0
    future_ev = (datetime.combine(cal[k] + timedelta(days=2), datetime.min.time(), oracle._tz(tc04_copy))
                 .replace(hour=10).isoformat())
    first = frame.head(1).with_columns(pl.lit(future_ev).alias("event_time"))
    frame = pl.concat([first, frame.slice(1)])
    frame.write_parquet(tc04_copy / target["path"])
    di = cal[k + 1]
    ostatus, oreason = oracle.active_set(tc04_copy, di, **okw(P))
    assert ostatus == "QUARANTINED" and oreason in ("event_after_known", "event_after_file_day")
    assert oracle.expected_status(tc04_copy, di, **okw(P))[0] == "QUARANTINED"
    eng = run_all(tc04_copy, tmp_path / "store", P, days=cal[k - 1:k + 2])
    r = frame_of(eng, "mv_active", di)[0]
    assert r.status.value == "QUARANTINED" and r.row_count == 0
    child = frame_of(eng, "mv_agg", di)[0]
    assert (child.status.value, child.fallback_reason) == ("FALLBACK", "parent_degraded")
