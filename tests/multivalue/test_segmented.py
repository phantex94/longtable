"""Segmented block unit tests, multi_value family contract and true-duplicate refusal (O2)."""
from __future__ import annotations

import json
from datetime import date, timezone

import numpy as np
import polars as pl
import pytest

from quant_engine.access import FamilyError, parse_family
from quant_engine.access.multivalue import DAY_NS, asof_view
from quant_engine.api import Refusal
from quant_engine.operators.multivalue.alphas import trimmed_mean
from quant_engine.segmented import SegmentedBlock, aggregate

from . import oracle
from .helpers import frame_of, run_all

KEY = ("analyst_id", "fiscal_period")


def _block(rows, axis=(1, 2, 3)):
    """rows: (instrument, analyst, period, revision, value)."""
    a = np.array(rows, dtype=np.float64).reshape(-1, 5)
    n, seq = a.shape[0], a[:, 0] * 1000 + a[:, 1] * 10 + a[:, 3]          # sequence follows the row content
    cols = {"analyst_id": a[:, 1], "fiscal_period": a[:, 2], "revision": a[:, 3], "sequence": seq,
            "event_ns": seq * 10, "known_ns": seq * 10, "file_day": np.full(n, 18600)}
    return SegmentedBlock.build(np.array(axis), a[:, 0].astype(np.int64), a[:, 4:5], ("eps",), KEY, cols)


def test_build_is_canonical_whatever_the_row_order():
    rows = [(3, 1, 2020, 0, 1.0), (1, 2, 2020, 0, 2.0), (1, 1, 2021, 1, 3.0), (1, 1, 2021, 0, 4.0)]
    a, b = _block(rows), _block(rows[::-1])
    assert a.identical(b)
    assert a.offsets.tolist() == [0, 3, 3, 4] and a.counts().tolist() == [3, 0, 1]
    assert a.segment(1)["analyst_id"].tolist() == [1, 1, 2] and a.segment(2)["eps"].size == 0
    latest = a.latest_revision()
    assert latest.counts().tolist() == [2, 0, 1] and latest.segment(1)["revision"].tolist() == [1, 0]


def test_true_duplicate_and_outside_axis_are_refused():
    with pytest.raises(Refusal, match="duplicate_record_key"):
        _block([(1, 1, 2020, 0, 1.0), (1, 1, 2020, 0, 2.0)])
    with pytest.raises(Refusal, match="ids_outside_axis"):
        _block([(9, 1, 2020, 0, 1.0)])


def test_frame_round_trip_and_empty_block():
    b = _block([(3, 1, 2020, 0, np.nan), (1, 2, 2020, 0, 2.0)])
    from datetime import date
    frame = b.to_frame(date(2021, 1, 4))
    assert SegmentedBlock.from_frame(frame, ("eps",), b.ids).identical(b)
    empty = _block([])
    assert empty.to_frame(date(2021, 1, 4)).height == 0 and empty.counts().tolist() == [0, 0, 0]
    values, has = aggregate(empty, "mean", "eps")
    assert np.isnan(values).all() and not has.any()
    assert aggregate(empty, "count")[0].tolist() == [0.0, 0.0, 0.0]


def test_aggregators_against_statistics_with_empty_and_null_segments():
    rng = np.random.default_rng(3)
    rows = []
    for inst in (1, 3, 4, 6):
        for k in range(int(rng.integers(1, 7))):
            v = np.nan if rng.random() < 0.2 else float(rng.normal())
            rows.append((inst, k, 2020, 0, v))
    b = _block(rows, axis=(1, 2, 3, 4, 5, 6))
    for how in ("count", "mean", "median", "dispersion", "latest", trimmed_mean):
        got, _ = aggregate(b, how, "eps")
        for i, inst in enumerate(b.ids):
            seg = b.segment(int(inst))
            recs = [{"eps": None if np.isnan(v) else float(v), "known_at": kn, "sequence": s}
                    for v, kn, s in zip(seg["eps"], seg["known_ns"], seg["sequence"])]
            want = oracle.aggregate(recs, how)
            assert (np.isnan(got[i]) and np.isnan(want)) or got[i] == pytest.approx(want, rel=1e-12, abs=1e-15)


def test_multi_value_family_contract():
    raw = json.loads(open("configs/families/analyst/eps.json").read())
    fam = parse_family("analyst/eps", raw)
    assert fam.record_key == KEY and fam.revision == "revision_id" and fam.event_key
    with pytest.raises(FamilyError, match="key"):
        parse_family("analyst/eps", {**raw, "key": ["pub_date", "instrument_id", "analyst_id", "revision_id"]})
    with pytest.raises(FamilyError, match="record_key"):
        parse_family("analyst/eps", {k: v for k, v in raw.items() if k != "record_key"})
    with pytest.raises(FamilyError, match="multi_value only"):
        parse_family("x/y", {"di_index": "d", "ii_index": "i", "di_shift_back_days": 0, "revision": "r"})


@pytest.mark.acceptance("M-02", variant="true_duplicate")
@pytest.mark.parametrize("where", ["same_partition", "across_partitions"])
def test_true_duplicate_record_quarantines_and_children_fall_back(tc04_copy, tmp_path, where, mv_evidence, P):
    cal, k = oracle.sessions(tc04_copy), P.lookback + 14
    lines = [json.loads(t) for t in (tc04_copy / "partitions.jsonl").read_text().splitlines() if t.strip()]
    target = next(x for x in lines if x["file_day"] == cal[k].isoformat())
    src = next(x for x in lines if x["file_day"] == (cal[k] if where == "same_partition" else cal[k - 1]).isoformat())
    frame = pl.read_parquet(tc04_copy / target["path"])
    dup = pl.read_parquet(tc04_copy / src["path"]).head(1).with_columns(pl.lit(cal[k]).alias("pub_date"))
    frame = pl.concat([frame, dup])
    frame.write_parquet(tc04_copy / target["path"])
    target["row_count"] = frame.height
    (tc04_copy / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    eng = run_all(tc04_copy, tmp_path / "store", P, days=cal[k - 1:k + 3])
    r = frame_of(eng, "mv_active", cal[k + 1])[0]
    assert r.status.value == "QUARANTINED" and r.row_count == 0
    child = frame_of(eng, "mv_agg", cal[k + 1])[0]
    assert (child.status.value, child.fallback_reason) == ("FALLBACK", "parent_degraded")
    mv_evidence(f"m02_true_duplicate_{where}.json", {"di": cal[k + 1], "status": r.status.value,
                                                     "evidence": r.diagnostics, "child": child.status.value})


def test_impossible_future_forecast_quarantined():
    """Jan 1 view with EPS dated Jan 3 (event > known and event > file_day) is refused."""
    z = SegmentedBlock.build(
        [1], [1], [[88.0]], ("eps",), ("analyst",),
        {"analyst": [1], "revision": [1], "sequence": [1],
         "event_ns": [2 * DAY_NS], "known_ns": [0], "file_day": [0]},
    )
    with pytest.raises(Refusal, match="event_after_known"):
        asof_view(z, date(1970, 1, 1), 7, timezone.utc)


def test_event_after_file_day_quarantined_even_when_known_later():
    """A partition for file_day Jan 1 cannot hold a record whose event_day is Jan 3."""
    z = SegmentedBlock.build(
        [1], [1], [[88.0]], ("eps",), ("analyst",),
        {"analyst": [1], "revision": [1], "sequence": [1],
         "event_ns": [2 * DAY_NS], "known_ns": [2 * DAY_NS + 3600 * 10**9], "file_day": [0]},
    )
    with pytest.raises(Refusal, match="event_after_file_day"):
        asof_view(z, date(1970, 1, 3), 7, timezone.utc)
