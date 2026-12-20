"""T-01..T-05: offset/shift file days, cutoff, whole-group fallback, depth, empty vs missing."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from quant_engine.api import AlphaSpec, Calendar, Catalog, Dag, Planner, Reason, Refusal, Status, load_aligned_day

from .. import fixtures as fx
from ..toy_ops import COPY, barra_l1, engine, registry


def _planner(root, *alphas):
    return Planner(Catalog(root, registry()), Calendar.from_json(root / "calendar.json"), Dag(alphas))


@pytest.mark.acceptance("T-01")
def test_t01_offset_and_shifts_0_1_2(mock_root, evidence):
    root = mock_root("ridge", "base")
    S = fx.sessions(root)
    reg = registry()
    a = AlphaSpec("a", "L1", 1, (reg.spec("ridge/raw/pv", ("alpha_000",)), reg.spec("ridge/raw/alt", ("alpha_001",))),
                  (), ("pv", "alt"), COPY, (("source", "ridge/raw/pv"), ("width", 1)))
    b = AlphaSpec("b", "L1", 1, (reg.spec("ridge/raw/pv", ("alpha_000",), shift_override=2),), (), ("pv2",), COPY,
                  (("source", "ridge/raw/pv"), ("width", 1)))
    c = AlphaSpec("c", "L1", 1, (reg.spec("ridge/raw/alt", ("alpha_001",), shift_override=0),), (), ("alt0",), COPY,
                  (("source", "ridge/raw/alt"), ("width", 1)))
    planner = _planner(root, a, b, c)
    di = S[6]
    pa, pb, pc = planner.resolve("a", di), planner.resolve("b", di), planner.resolve("c", di)
    # hand reference from calendar.json: data_day = S[5]; shift 0 -> S[5], 1 -> S[4], 2 -> S[3]
    assert pa.status == Status.FRESH and pa.data_day == S[5]
    assert pa.source_file_days() == {"ridge/raw/pv": [S[5].isoformat()], "ridge/raw/alt": [S[4].isoformat()]}
    assert pb.status == Status.FRESH and pb.source_file_days() == {"ridge/raw/pv": [S[3].isoformat()]}
    # alt arrives next session 11:00: with shift 0 it is never known by the cutoff -> never visible,
    # and with no earlier legal day the whole group is UNAVAILABLE (not a mixed fresh value)
    assert pc.status == Status.UNAVAILABLE and pc.fallback_reason == Reason.NOT_AVAILABLE_AT_CUTOFF
    catalog = planner.catalog
    block = load_aligned_day(pa, planner.dag["a"], catalog)
    opened = [sid for sid, purpose in catalog.read_log if purpose == "read"]
    assert opened and all(sid.split(":")[1] < di.isoformat() for sid in opened)
    raw = fx.read_raw(root, "ridge/raw/pv", S[5]).sort("instrument_id")
    got = block.arrays["ridge/raw/pv"][-1][:, 0]
    want = raw.filter(pl.col("instrument_id").is_in(block.ids.tolist()))["alpha_000"].to_numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(got[~np.isnan(got)], want[~np.isnan(want)])
    sample = {"fresh": _plan_json(pa), "shift2": _plan_json(pb), "shift0_alt_fallback": _plan_json(pc)}
    (evidence / "source_plan_sample.json").write_text(json.dumps(sample, indent=2))


def _plan_json(p):
    return {"requested_di": p.requested_di.isoformat(), "resolved_di": p.resolved_di and p.resolved_di.isoformat(),
            "status": p.status.value, "data_day": p.data_day and p.data_day.isoformat(),
            "cutoff": p.cutoff.isoformat(), "fallback_depth": p.fallback_depth,
            "fallback_reason": p.fallback_reason and p.fallback_reason.value,
            "sources": [{"dataset": n.spec.dataset, "di_shift_back_days": n.spec.di_shift_back_days,
                         "file_days": [d.isoformat() for d in n.file_days], "ready": n.ready,
                         "reason": n.reason and n.reason.value,
                         "chosen": [{"snapshot_id": r.snapshot_id, "available_time": r.available_time.isoformat()}
                                    for r in n.chosen]} for n in p.needs]}


@pytest.mark.acceptance("T-02")
def test_t02_cutoff_excludes_late_file_and_late_rows(mock_root, tmp_path, capfd):
    src = mock_root("barra", "timing")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry()),)))
    # raw idx 5 arrives S[6] 12:00, after DI=S[6] 08:30 cutoff -> not visible, whole group falls back
    p6 = eng.planner.resolve("barra_l1", S[6])
    assert p6.status == Status.FALLBACK and p6.fallback_reason == Reason.NOT_AVAILABLE_AT_CUTOFF
    assert not (eng.store.root / "fallback.jsonl").exists()
    assert "FALLBACK" not in capfd.readouterr().err
    # raw idx 6 has r0 and a later r1 (known S[8] 12:00): DI=S[7] must read r0 values
    r7 = eng.run("barra_l1", S[7])
    assert r7.source_file_days["barra/raw_alpha"] == {"first": S[6].isoformat(), "last": S[6].isoformat(), "count": 1, "rev": "r0"}
    out = eng.store.read(r7).sort("instrument_id")
    r0 = fx.read_raw(src, "barra/raw_alpha", S[6], "r0").sort("instrument_id")
    np.testing.assert_array_equal(out["a0"].to_numpy(), r0["alpha_000"].to_numpy())
    # row-level: manifest time on schedule but some rows known only after the cutoff
    root = fx.copy_fixture(mock_root("barra", "base"), tmp_path / "rows")
    path = fx.partition_path(root, "barra/weight", S[3])
    frame = pl.read_parquet(path)
    late = f"{S[4].isoformat()}T09:00:00+08:00"
    times = [late if i < 4 else t for i, t in enumerate(frame["available_time"].to_list())]
    frame.with_columns(pl.Series("available_time", times)).write_parquet(path)
    eng2 = engine(root, tmp_path / "out2", Dag((barra_l1(registry()),)))
    plan = eng2.planner.resolve("barra_l1", S[4])
    block = load_aligned_day(plan, eng2.dag["barra_l1"], eng2.catalog)
    assert block.diagnostics["late_rows_dropped"]["barra/weight:%s:r0" % S[3].isoformat()] == 4
    late_ids = set(frame["instrument_id"][:4].to_list())
    seen = set(block.ids[block.present["barra/weight"][-1]].tolist())
    assert not (late_ids & seen)


@pytest.mark.acceptance("T-03")
def test_t03_latest_missing_whole_group_carry(mock_root, tmp_path):
    src = mock_root("barra", "timing")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry()),)))
    r2 = eng.run("barra_l1", S[2])
    eng.catalog.read_log.clear()
    r3 = eng.run("barra_l1", S[3])  # raw_alpha file S[2] declared missing
    assert r3.status == Status.FALLBACK and r3.resolved_di == S[2].isoformat()
    assert r3.fallback_reason == Reason.MISSING_PARTITION.value and r3.fallback_depth == 1
    # no source read for the degraded DI: the weight file of S[2] (present) is not consumed
    assert not [s for s, purpose in eng.catalog.read_log if purpose == "read"]
    # every output column and every source come from the same resolved day
    assert r3.source_snapshots == r2.source_snapshots and r3.origin_data_day == S[1].isoformat()
    a, b = eng.store.read(r2), eng.store.read(r3)
    assert set(b["use_day"].to_list()) == {S[3].isoformat()}
    assert a.drop("use_day").equals(b.drop("use_day"))


def test_explicit_carry_logs_uncommitted_trigger_and_committed_origin(mock_root, tmp_path, capfd):
    src = fx.copy_fixture(mock_root("barra", "base"), tmp_path / "pending")
    S = fx.sessions(src)
    fx.edit_line(src, "barra/weight", S[2], status="staged")
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry()),)))
    plan = eng.planner.resolve("barra_l1", S[3])
    assert plan.fallback_reason == Reason.NOT_COMMITTED
    rec = eng.carry(plan)
    event = json.loads((eng.store.root / "fallback.jsonl").read_text())
    source, = event["trigger"]["sources"]
    assert (source["dataset"], source["file_days"], source["reason"]) == (
        "barra/weight", [S[2].isoformat()], "not_committed")
    assert event["source_file_days"]["barra/weight"] == {"first": S[1].isoformat(), "last": S[1].isoformat(), "count": 1, "rev": "r0"}
    assert event["source_snapshots"] == rec.source_snapshots
    warning = capfd.readouterr().err
    assert warning.count("WARNING") == 1 and "barra/weight" in warning and "not_committed" in warning


@pytest.mark.acceptance("T-04")
def test_t04_depth_and_recovery(mock_root, tmp_path, evidence, capfd):
    src = mock_root("barra", "timing")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry()),)))
    rec = {d: eng.run("barra_l1", d) for d in S[1:9]}
    assert [rec[S[i]].fallback_depth for i in (3, 4, 5)] == [1, 2, 0]
    assert [rec[S[i]].status for i in (3, 4, 5)] == [Status.FALLBACK, Status.FALLBACK, Status.FRESH]
    assert rec[S[4]].resolved_di == S[2].isoformat()
    events = [json.loads(line) for line in (eng.store.root / "fallback.jsonl").read_text().splitlines()]
    assert [(e["requested_di"], e["fallback_depth"]) for e in events] == [
        (S[3].isoformat(), 1), (S[4].isoformat(), 2), (S[6].isoformat(), 1)]
    for event, i in zip(events, (3, 4, 6)):
        source, = event["trigger"]["sources"]
        assert source["dataset"] == "barra/raw_alpha" and source["file_days"] == [S[i - 1].isoformat()]
        assert source["reason"] == rec[S[i]].fallback_reason
        assert event["source_file_days"] == rec[S[i]].source_file_days
    assert capfd.readouterr().err.count("WARNING") == 3
    runs = [d for a, d in eng.kernel_runs]
    assert len(runs) == len(set(runs)) and S[5].isoformat() in runs
    assert S[3].isoformat() not in runs and S[4].isoformat() not in runs
    chain = [{k: getattr(rec[S[i]], k) for k in ("requested_di", "resolved_di", "status", "fallback_depth",
                                                   "fallback_reason", "origin_data_day", "source_snapshots",
                                                   "release_gate", "row_count")} for i in range(2, 7)]
    (evidence / "fallback_receipt_sample.json").write_text(json.dumps(chain, indent=2, default=str))
    # no legal predecessor -> UNAVAILABLE, no rows; first calendar day has no data day at all
    root = fx.copy_fixture(src, tmp_path / "first")
    fx.mark_missing(root, "barra/raw_alpha", S[0])
    eng2 = engine(root, tmp_path / "out2", Dag((barra_l1(registry()),)))
    r0, r1, r2 = (eng2.run("barra_l1", S[i]) for i in (0, 1, 2))
    assert r0.status == Status.UNAVAILABLE and r0.fallback_reason == Reason.OUTSIDE_CALENDAR.value
    assert r1.status == Status.UNAVAILABLE and r1.row_count == 0 and r1.path is None
    assert r2.status == Status.FRESH
    assert not (eng2.store.root / "fallback.jsonl").exists()
    assert "FALLBACK" not in capfd.readouterr().err


@pytest.mark.acceptance("T-05")
def test_t05_committed_empty_vs_missing(mock_root, tmp_path, capfd):
    src = mock_root("barra", "timing")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", Dag((barra_l1(registry()),)))
    empty = eng.run("barra_l1", S[8])     # raw idx 7: committed, zero rows
    assert not (eng.store.root / "fallback.jsonl").exists() and "FALLBACK" not in capfd.readouterr().err
    missing = eng.run("barra_l1", S[3])   # raw idx 2: declared missing
    assert empty.status == Status.FRESH and empty.row_count == 0 and empty.path is not None
    assert eng.store.read(empty).height == 0
    assert missing.status == Status.FALLBACK and missing.row_count > 0
    assert empty.fallback_reason is None and missing.fallback_reason == Reason.MISSING_PARTITION.value


def test_known_ns_rejects_decimal_comma_timestamp():
    """Uniform ISO parser must reject decimal comma (matching Polars TIME_FORMAT) and keep 1 ns precision."""
    from datetime import datetime, timedelta, timezone

    from quant_engine.temporal import known_ns, to_ns

    cutoff = datetime(2020, 1, 7, 8, 30, 0, tzinfo=timezone(timedelta(hours=8)))
    # Decimal comma must be refused, never truncated to cutoff.
    comma = pl.Series("available_time", ["2020-01-07T08:30:00,000000001+08:00"] * 2)
    with pytest.raises(Refusal) as exc:
        known_ns(comma, "test")
    assert exc.value.reason == Reason.INVALID_INPUT

    # Decimal point preserves exact +1 ns (strictly after cutoff).
    dot = pl.Series("available_time", ["2020-01-07T08:30:00.000000001+08:00"] * 2)
    ns = known_ns(dot, "test")
    assert int(ns[0]) == to_ns(cutoff) + 1
    assert not (ns <= to_ns(cutoff)).any()
