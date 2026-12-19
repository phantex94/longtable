"""Regression tests for LTQE-11: O(1) receipts log, crash recovery, commit_batch, bounded rings and block parity."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from datetime import date
from pathlib import Path
from threading import Barrier

import numpy as np
import polars as pl
import pytest

from mock.generate import trading_calendar
from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from quant_engine.access.ring import Ring
from quant_engine.api import (Calendar, Catalog, Dag, Engine, OutputStore, Reason, Receipt, Refusal, Status,
                              frames_identical, run_use_day)
from quant_engine.eval.barra.pipeline import compare_stores
from quant_engine.planner import Planner
from quant_engine.models.ridge import RidgeLab, load_config, run_full, run_incremental, run_sharded
from quant_engine.runtime import partition_blocks
from quant_engine.storage import InjectedCrash

from . import fixtures as fx
from .toy_ops import COPY, barra_l1, engine, registry


def _draft(group: str, day: str, snapshot: str = "snap", kind: str = "alpha", diag: dict | None = None) -> Receipt:
    return Receipt(output_group=group, use_day=day, requested_di=day, resolved_di=day, origin_data_day=day,
                   status=Status.FRESH, fallback_depth=0, fallback_reason=None, source_file_days={},
                   source_snapshots=[], cutoff=f"{day}T08:30:00+08:00", parents=[], operator_version="op@1",
                   model_ref=None, path=None, row_count=0, commit_seq=0, snapshot=snapshot, release_gate=[],
                   kind=kind, diagnostics=diag or {"binding": {"pad": "x" * 1024}})


def _frame(day: str, val: float) -> pl.DataFrame:
    return pl.DataFrame({"use_day": [day, day], "instrument_id": [1, 2], "v": [val, val + 1.0]})


# ---------------------------------------------------------------- O(1) bytes read per commit
def test_o1_bytes_read_per_commit(tmp_path, monkeypatch):
    """Committing to a large receipts.jsonl reads O(1) tail bytes regardless of history length."""
    counts = []

    def measure(n_history: int) -> tuple[int, int, int]:
        root = tmp_path / f"store_{n_history}"
        store = OutputStore(root)
        staged = [store.stage_fast(_draft(f"g{i:04d}", "2020-01-02"), _frame("2020-01-02", float(i)))
                  for i in range(n_history)]
        store.commit_batch(staged)
        log_size = store.log.stat().st_size

        bytes_read = 0
        orig_open = Path.open

        class CountingHandle:
            def __init__(self, inner):
                self._inner = inner

            def read(self, n=-1):
                nonlocal bytes_read
                data = self._inner.read(n)
                bytes_read += len(data)
                return data

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        def wrapped_open(self, *args, **kwargs):
            handle = orig_open(self, *args, **kwargs)
            if self == store.log:
                return CountingHandle(handle)
            return handle

        monkeypatch.setattr(Path, "open", wrapped_open)
        try:
            one = store.stage_fast(_draft("g_new_1", "2020-01-03"), _frame("2020-01-03", 1.0))
            store.commit(one)
            single_bytes = bytes_read

            bytes_read = 0
            batch = [store.stage_fast(_draft(f"g_batch_{k}", "2020-01-04"), _frame("2020-01-04", float(k)))
                     for k in range(5)]
            store.commit_batch(batch)
            batch_bytes = bytes_read
        finally:
            monkeypatch.undo()
        return log_size, single_bytes, batch_bytes

    size_small, single_small, batch_small = measure(25)
    size_large, single_large, batch_large = measure(400)
    assert size_large > 10 * size_small and size_large > 400_000
    assert single_small == single_large <= 16
    assert batch_small == batch_large <= 16
    counts.append((single_small, single_large, batch_small, batch_large))

    # Fresh OutputStore reads via .receipts.idx and also survives missing/corrupt .receipts.idx.
    large_root = tmp_path / "store_400"
    fresh = OutputStore(large_root)
    assert len(fresh.receipts()) == 406
    assert fresh.receipt("g0399", "2020-01-02", "snap").commit_seq == 400
    (large_root / ".receipts.idx").write_text("corrupt\tgarbage\n")
    rebuilt = OutputStore(large_root)
    assert len(rebuilt.receipts()) == 406
    assert rebuilt.receipt("g_new_1", "2020-01-03", "snap").commit_seq == 401
    (large_root / ".receipts.idx").unlink()
    no_idx = OutputStore(large_root)
    assert len(no_idx.receipts()) == 406


# ---------------------------------------------------------------- truncated-tail crash recovery
@pytest.mark.parametrize("tail_payload", ['{"output_group": "g_torn", "use_d', '{"output_group": "' + ("a" * 9000)])
def test_truncated_tail_crash_recovery(tmp_path, tail_payload):
    """Short and multi-chunk (>4 KiB) torn lines are invisible and cleanly truncated on next commit."""
    store = OutputStore(tmp_path / "store")
    staged = [store.stage_fast(_draft(f"g{i:02d}", "2020-01-02"), _frame("2020-01-02", float(i))) for i in range(10)]
    store.commit_batch(staged)
    clean_size = store.log.stat().st_size

    with store.log.open("a", encoding="utf8") as handle:
        handle.write(tail_payload)
    # Also corrupt .receipts.idx tail to ensure recovery never relies on the sidecar cache.
    with (tmp_path / "store" / ".receipts.idx").open("a", encoding="utf8") as handle:
        handle.write("999999\t50\talpha\tbroken")

    reader = OutputStore(tmp_path / "store")
    assert len(reader.receipts()) == 10

    writer = OutputStore(tmp_path / "store")
    next_batch = [writer.stage_fast(_draft("g10", "2020-01-03"), _frame("2020-01-03", 10.0)),
                  writer.stage_fast(_draft("g11", "2020-01-03"), _frame("2020-01-03", 11.0))]
    committed = writer.commit_batch(next_batch)
    assert [r.commit_seq for r in committed] == [11, 12]
    assert writer.log.stat().st_size > clean_size

    verify = OutputStore(tmp_path / "store")
    recs = verify.receipts()
    assert len(recs) == 12
    assert [r.output_group for r in recs[-2:]] == ["g10", "g11"]
    assert frames_identical(verify.read(recs[-1]), _frame("2020-01-03", 11.0))


# ---------------------------------------------------------------- commit_batch atomicity & restart
def test_commit_batch_atomicity_conflict_and_restart(tmp_path):
    """commit_batch uses one log fsync, rejects partial conflicts atomically, and recovers after crash."""
    root = tmp_path / "atomic"
    store = OutputStore(root)
    items = [store.stage_fast(_draft(f"g{i}", "2020-01-02"), _frame("2020-01-02", float(i))) for i in range(5)]
    fsync_before = store.watch.calls["fsync"]
    recs = store.commit_batch(items)
    assert store.watch.calls["fsync"] - fsync_before == 1
    assert [r.commit_seq for r in recs] == [1, 2, 3, 4, 5]
    assert store.commit_count == 5

    # Idempotent retry including duplicate keys inside the same batch adds zero lines.
    retry = [store.stage_fast(_draft("g0", "2020-01-02"), _frame("2020-01-02", 0.0)),
             store.stage_fast(_draft("g5", "2020-01-02"), _frame("2020-01-02", 5.0)),
             store.stage_fast(_draft("g5", "2020-01-02"), _frame("2020-01-02", 5.0))]
    got = store.commit_batch(retry)
    assert got[0].commit_seq == 1 and got[1].commit_seq == got[2].commit_seq == 6
    assert len(OutputStore(root).receipts()) == 6

    # Conflict on one item aborts the whole batch: earlier new items in that batch stay invisible.
    bad = [store.stage_fast(_draft("g_new_abort", "2020-01-03"), _frame("2020-01-03", 99.0)),
           store.stage_fast(_draft("g0", "2020-01-02"), _frame("2020-01-02", 999.0))]
    with pytest.raises(Refusal) as err:
        store.commit_batch(bad)
    assert err.value.reason == Reason.CONTENT_CONFLICT
    assert OutputStore(root).receipt("g_new_abort", "2020-01-03", "snap") is None
    assert len(OutputStore(root).receipts()) == 6

    # Crash after publish leaves 0 new visible receipts and retry never overwrites orphans.
    crashing = OutputStore(root, crash_at="after_publish")
    staged_crash = [crashing.stage_fast(_draft("g_crash_1", "2020-01-04"), _frame("2020-01-04", 1.0)),
                    crashing.stage_fast(_draft("g_crash_2", "2020-01-04"), _frame("2020-01-04", 2.0))]
    with pytest.raises(InjectedCrash):
        crashing.commit_batch(staged_crash)
    assert len(OutputStore(root).receipts()) == 6
    orphans = list((root / "alpha" / "g_crash_1").rglob("commit*.parquet"))
    assert len(orphans) == 1
    orphan_bytes = orphans[0].read_bytes()

    recovered = OutputStore(root)
    res = recovered.commit_batch([
        recovered.stage_fast(_draft("g_crash_1", "2020-01-04"), _frame("2020-01-04", 1.0)),
        recovered.stage_fast(_draft("g_crash_2", "2020-01-04"), _frame("2020-01-04", 2.0)),
    ])
    assert len(OutputStore(root).receipts()) == 8
    assert res[0].path != orphans[0].relative_to(root).as_posix()
    assert orphans[0].read_bytes() == orphan_bytes
    assert frames_identical(recovered.read(res[0]), _frame("2020-01-04", 1.0))


def _stage_fallback(store, group="signal", snapshot="snap", value=1.0):
    draft = replace(_draft(group, "2020-01-06", snapshot), status=Status.FALLBACK, fallback_depth=1,
                    fallback_reason=Reason.MISSING_PARTITION.value, resolved_di="2020-01-03",
                    origin_data_day="2020-01-02", source_file_days={"carried": ["2020-01-02"]})
    return store.stage_fast(draft, _frame(draft.use_day, value))


def _check_fallback_log(store, expected):
    events = [json.loads(line) for line in (store.root / "fallback.jsonl").read_text().splitlines()]
    assert len(events) == len(expected)
    for event, receipt in zip(events, expected):
        assert event["trigger"] is None  # No requested-day plan at the direct store API.
        for field in ("output_group", "requested_di", "snapshot", "commit_seq", "source_file_days"):
            assert event[field] == getattr(receipt, field)


def test_fallback_log_mixed_batch_and_retry(tmp_path, capfd):
    store = OutputStore(tmp_path / "store")
    first = store.commit(_stage_fallback(store))
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    batch = [_stage_fallback(store, snapshot=s) for s in ("snap", "revision", "revision", "snap")]
    batch.append(store.stage(_draft("healthy", first.use_day), _frame(first.use_day, 2.0)))
    receipts = store.commit_batch(batch)
    err = capfd.readouterr().err
    assert err.count("WARNING | FALLBACK ") == 1 and "snapshot=revision" in err
    assert err.count("FALLBACK reuse count=1") == 1
    _check_fallback_log(store, [first, receipts[1]])

    other = OutputStore(tmp_path / "other")
    independent = other.commit(_stage_fallback(other))
    _check_fallback_log(other, [independent])
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    _check_fallback_log(store, [first, receipts[1]])


@pytest.mark.parametrize("crash_at", ["after_stage", "after_publish"])
def test_fallback_log_only_after_successful_commit(tmp_path, capfd, crash_at):
    store = OutputStore(tmp_path, crash_at=crash_at)
    with pytest.raises(InjectedCrash):
        store.commit(_stage_fallback(store))
    assert not store.receipts() and "FALLBACK" not in capfd.readouterr().err
    recovered = OutputStore(tmp_path)
    first = recovered.commit(_stage_fallback(recovered))
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        recovered.commit_batch([_stage_fallback(recovered, "new"), _stage_fallback(recovered, value=5.0)])
    assert "FALLBACK" not in capfd.readouterr().err
    _check_fallback_log(recovered, [first])


def test_fallback_log_concurrent_batches(tmp_path, capfd):
    ready = Barrier(2)

    def publish(group):
        store = OutputStore(tmp_path)
        batch = [_stage_fallback(store), _stage_fallback(store, group)]
        ready.wait(timeout=10)
        return store.commit_batch(batch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(publish, ("left", "right"))
    assert left[0] == right[0]
    err = capfd.readouterr().err
    assert err.count("WARNING | FALLBACK ") == 3 and err.count("FALLBACK reuse count=1") == 1
    store = OutputStore(tmp_path)
    receipts = store.receipts()
    assert sorted(r.output_group for r in receipts) == ["left", "right", "signal"]
    _check_fallback_log(store, receipts)


def test_fallback_log_io_failure_preserves_publication(tmp_path, capfd):
    store = OutputStore(tmp_path)
    (tmp_path / "fallback.jsonl").mkdir()
    receipt = store.commit(_stage_fallback(store))
    err = capfd.readouterr().err
    assert "ERROR | fallback.jsonl" in err and err.count("WARNING | FALLBACK ") == 1
    reopened = OutputStore(tmp_path)
    assert reopened.receipts() == [receipt]
    assert frames_identical(reopened.read(receipt), _frame(receipt.use_day, 1.0))
    assert reopened.commit(_stage_fallback(reopened)) == receipt
    err = capfd.readouterr().err
    assert "FALLBACK reuse count=1" in err and "WARNING" not in err and "ERROR" not in err


# ---------------------------------------------------------------- bounded ring & day axis retention
def test_bounded_ring_and_day_axis_retention(tmp_path):
    """Ring._evicted and DataAccess._day_axis stay strictly bounded across long histories."""
    ring = Ring("test", budget_bytes=1024, evicted_limit=32)
    for i in range(200):
        arr = np.full(32, float(i), dtype=np.float64)   # 256 bytes each -> at most 4 held
        ring.put(("k", i), arr)
    assert len(ring._items) <= 4
    assert ring.stats.held_bytes <= 1024
    assert ring.stats.evictions >= 190
    assert len(ring._evicted) <= 32

    days = trading_calendar(80, "2020-01-01")
    w = Writer(tmp_path / "fx")
    w.calendar(days)
    w.family("f/x", {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    for d in days[:2]:
        w.partition("f/x", d, pl.DataFrame({"d": [d, d], "id": [1, 2], "v": [1.0, 2.0],
                                            "available_time": [stamp(d)] * 2}), stamp(d))
    reg = FamilyRegistry.load(tmp_path / "fx" / "families")
    access = DataAccess(Catalog(tmp_path / "fx", reg), Calendar.from_json(tmp_path / "fx" / "calendar.json"))
    for d in days:
        access.share_day_axis(d, [], anchors=[np.array([1, 2], dtype=np.int64)])
    assert len(access._day_axis) <= access._day_axis_limit
    last = days[-1]
    assert last in access._day_axis
    access.release_day(last)
    assert last not in access._day_axis


# ---------------------------------------------------------------- bounded prefix resolution
def test_planner_stops_at_verified_predecessor_receipt(mock_root, tmp_path, monkeypatch):
    """Resolving a fallback day stops at the immediately preceding committed receipt instead of walking history."""
    src = fx.copy_fixture(mock_root("barra", "base"), tmp_path / "fx")
    S = fx.sessions(src)
    # Remove raw_alpha for 5 consecutive days S[2..6] -> use_days S[3..7] are FALLBACK carrying S[2].
    for d in S[2:7]:
        fx.mark_missing(src, "barra/raw_alpha", d)
    dag = Dag((barra_l1(registry()),))
    store_dir = tmp_path / "out"
    first = engine(src, store_dir, dag)
    for d in S[1:7]:
        run_use_day(first, d)

    # Fresh Engine resolves S[7]: must only inspect S[7] and S[6] (stopping at S[6]'s verified receipt).
    fresh = engine(src, store_dir, dag)
    visited: list[date] = []
    orig = Planner._resolve_one

    def spy(self, name, di):
        if self is fresh.planner:
            visited.append(di)
        return orig(self, name, di)

    monkeypatch.setattr(Planner, "_resolve_one", spy)
    plan = fresh.planner.resolve("barra_l1", S[7])
    assert visited == [S[7], S[6]]
    assert plan.status == Status.FALLBACK and plan.resolved_di == S[2] and plan.fallback_depth == 5

    rec = fresh.run("barra_l1", S[7])
    assert not (set(visited) & set(S[3:6]))
    assert rec.status == Status.FALLBACK and rec.resolved_di == S[2].isoformat() and rec.fallback_depth == 5

    # Exact parity against a cold run over all days.
    cold_dir = tmp_path / "cold"
    cold = engine(src, cold_dir, dag)
    for d in S[1:8]:
        run_use_day(cold, d)
    par = compare_stores(store_dir, cold_dir)
    assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"]


# ---------------------------------------------------------------- month-boundary PIT / fallback / revision parity
class _WindowAvg(Alpha):
    """5-session rolling mean of a family field via ctx (tests lookback halo, PIT, fallback and revision)."""

    def compute(self, ctx) -> None:
        s = ctx.read(self.meta.reads[0].source, lookback=self.meta.reads[0].lookback, fields=self.meta.reads[0].fields)
        vals = np.where(s.observed_valid[..., 0], s.values[..., 0], np.nan)
        count = np.isfinite(vals).sum(axis=0)
        mean = np.where(count > 0, np.nansum(vals, axis=0) / np.maximum(count, 1), np.nan)
        keep = s.key_coverage[-1]
        ctx.emit_rows(ctx.axis.ids[keep], mean[keep][:, None])


def test_month_boundary_pit_fallback_revision_bitwise_parity(tmp_path):
    """Monthly-block Polars preload + commit_batch equals single-day incremental bitwise across 3 months."""
    days = trading_calendar(38, "2020-01-15")   # spans Jan, Feb, Mar 2020
    w = Writer(tmp_path / "fx")
    w.calendar(days)
    for name in ("m/a", "m/b"):
        w.family(name, {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    rng = np.random.default_rng(20261219)
    ids = np.arange(1, 21, dtype=np.int64)

    # Identify month boundaries and mid-month fault days.
    feb_days = [d for d in days if d.month == 2]
    mar_days = [d for d in days if d.month == 3]
    feb_first_data = days[days.index(feb_days[0]) - 1]     # missing -> first day of Feb carries last day of Jan!
    feb_late_row_data = feb_days[4]                        # row-level PIT: half rows arrive after next_td cutoff
    feb_late_use_day = days[days.index(feb_late_row_data) + 1]
    feb_rev_data = feb_days[7]                             # mid-month revision: r0 visible at d1, r1 visible at d2
    feb_rev_use1 = days[days.index(feb_rev_data) + 1]
    feb_rev_use2 = days[days.index(feb_rev_data) + 2]
    mar_bad_data = mar_days[1]                             # inf value on m/b only -> quarantine isolation

    for d in days[:-1]:
        # m/a: missing on feb_first_data -> triggers month-boundary fallback on feb_days[0]
        if d != feb_first_data:
            vals_a = rng.normal(size=ids.size)
            avail = [stamp(d)] * ids.size
            if d == feb_late_row_data:
                late_ts = f"{feb_late_use_day.isoformat()}T09:00:00+08:00"
                avail = [stamp(d) if i < 10 else late_ts for i in range(ids.size)]
            frame_a = pl.DataFrame({"d": [d] * ids.size, "id": ids, "v": vals_a, "available_time": avail})
            w.partition("m/a", d, frame_a, stamp(d))
            if d == feb_rev_data:
                rev_frame = pl.DataFrame({"d": [d] * ids.size, "id": ids, "v": vals_a + 10.0,
                                          "available_time": [f"{feb_rev_use2.isoformat()}T08:00:00+08:00"] * ids.size})
                w.partition("m/a", d, rev_frame, f"{feb_rev_use2.isoformat()}T08:00:00+08:00", revision="r1")
        vals_b = rng.normal(size=ids.size)
        if d == mar_bad_data:
            vals_b[0] = np.inf
        frame_b = pl.DataFrame({"d": [d] * ids.size, "id": ids, "v": vals_b, "available_time": [stamp(d)] * ids.size})
        w.partition("m/b", d, frame_b, stamp(d))

    reg = FamilyRegistry.load(tmp_path / "fx" / "families")
    cal = Calendar.from_json(tmp_path / "fx" / "calendar.json")
    specs = (
        _WindowAvg(AlphaMeta("alpha_a", "1", "L1", ("v",), (ReadDecl("m/a", ("v",), lookback=5),))).spec(reg),
        _WindowAvg(AlphaMeta("alpha_b", "1", "L1", ("v",), (ReadDecl("m/b", ("v",), lookback=5),))).spec(reg),
    )
    dag = Dag(specs)
    use_days = days[5:36]
    months = partition_blocks(use_days, None)
    assert len(months) == 3

    # 1. Monthly-block Polars preload + day-by-day PIT stepping + block commit_batch.
    monthly_store = tmp_path / "monthly"
    eng_m = Engine(Catalog(tmp_path / "fx", reg), cal, dag, OutputStore(monthly_store))
    for blk in months:
        eng_m.prepare_block(blk)
        staged = []
        try:
            for d in blk:
                eng_m.prepare_day(d)
                try:
                    for name in dag.order:
                        _, s = eng_m.stage_group(name, d, fast=True, keep_block_frame=True)
                        if s is not None:
                            staged.append(s)
                finally:
                    eng_m.release_day(d)
            if staged:
                eng_m.store.commit_batch(staged)
        finally:
            eng_m.release_block()

    # 2. Single-day incremental (fresh Engine per day, no block preload).
    inc_store = tmp_path / "incremental"
    for d in use_days:
        eng_i = Engine(Catalog(tmp_path / "fx", reg), cal, dag, OutputStore(inc_store))
        run_use_day(eng_i, d)

    par = compare_stores(monthly_store, inc_store)
    assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"] and par["max_abs_diff"] == 0.0

    # Verify each injected boundary semantics actually fired (non-vacuous parity).
    st = OutputStore(monthly_store)
    snap = eng_m.catalog.snapshot
    # Month-boundary fallback on first day of Feb carries Jan's last day.
    r_feb0 = st.receipt("alpha_a", feb_days[0].isoformat(), snap)
    assert r_feb0.status == Status.FALLBACK and r_feb0.resolved_di == days[days.index(feb_days[0]) - 1].isoformat()
    # Row-level PIT inside Feb: feb_late_use_day sees only 10 rows; next day sees all 20.
    assert st.receipt("alpha_a", feb_late_use_day.isoformat(), snap).row_count == 10
    assert st.receipt("alpha_a", days[days.index(feb_late_use_day) + 1].isoformat(), snap).row_count == 20
    # Mid-month revision: r0 on feb_rev_use1, r1 on feb_rev_use2.
    assert any(s.endswith(":r0") for s in st.receipt("alpha_a", feb_rev_use1.isoformat(), snap).source_snapshots
               if feb_rev_data.isoformat() in s)
    assert any(s.endswith(":r1") for s in st.receipt("alpha_a", feb_rev_use2.isoformat(), snap).source_snapshots
               if feb_rev_data.isoformat() in s)
    # Quarantine isolation on mar_bad_data + 1: alpha_b quarantined, alpha_a still FRESH.
    mar_bad_use = days[days.index(mar_bad_data) + 1]
    assert st.receipt("alpha_b", mar_bad_use.isoformat(), snap).status == Status.QUARANTINED
    assert st.receipt("alpha_a", mar_bad_use.isoformat(), snap).status == Status.FRESH


def test_ridge_block_full_vs_incremental_vs_sharded_bitwise_parity(mock_root, tmp_path):
    """Ridge monthly/block run_full, day-by-day run_incremental and Dask run_sharded match bitwise on timing faults."""
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "timing")
    full_lab = RidgeLab(src, tmp_path / "full", cfg.profile, cfg.series)
    inc_lab = RidgeLab(src, tmp_path / "inc", cfg.profile, cfg.series)
    shd_lab = RidgeLab(src, tmp_path / "shd", cfg.profile, cfg.series)
    run_full(full_lab)
    run_incremental(inc_lab)
    run_sharded(shd_lab, workers=2, shard_days=3, seed=7, scheduler="threads")
    for other in (inc_lab, shd_lab):
        par = compare_stores(full_lab.out / "alpha", other.out / "alpha")
        assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"] and par["max_abs_diff"] == 0.0


# ---------------------------------------------------------------- review fix regressions
def test_known_ns_rejects_decimal_comma_timestamp():
    """Uniform ISO parser must reject decimal comma (matching Polars TIME_FORMAT) and keep 1 ns precision."""
    from datetime import datetime, timezone, timedelta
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


def test_ridge_sharded_respects_shard_and_block_bounds(mock_root, tmp_path, monkeypatch):
    """Ridge Dask workers preload, stage and commit per bounded shard/block rather than flattening all shards."""
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "base")
    lab = RidgeLab(src, tmp_path / "shd", cfg.profile, cfg.series)

    preload_lens: list[int] = []
    alpha_batch_lens: list[int] = []
    orig_prep = Engine.prepare_block
    orig_commit_batch = OutputStore.commit_batch

    def spy_prep(self, days, names=None):
        preload_lens.append(len(days))
        return orig_prep(self, days, names)

    def spy_commit(self, staged_list, *, fsync_files=False):
        if self.root.name == "alpha" and staged_list:
            alpha_batch_lens.append(len(staged_list))
        return orig_commit_batch(self, staged_list, fsync_files=fsync_files)

    monkeypatch.setattr(Engine, "prepare_block", spy_prep)
    monkeypatch.setattr(OutputStore, "commit_batch", spy_commit)

    detail = run_sharded(lab, workers=2, shard_days=2, seed=7, scheduler="threads")
    assert len(detail["blocks"]) == 8
    assert len(preload_lens) == 8 and max(preload_lens) <= 2
    # 2 days x 2 L1 groups = 4 outputs max; 2 days x 3 upper groups = 6 outputs max.
    assert alpha_batch_lens and max(alpha_batch_lens) <= 6


def test_alternating_writers_append_offset_index_without_full_rewrite(tmp_path, monkeypatch):
    """Two alternating long-lived OutputStore writers append .receipts.idx in O(1) without full rewrites."""
    root = tmp_path / "shared"
    w1 = OutputStore(root)
    w2 = OutputStore(root)
    idx_rewrites = 0
    orig_replace = os.replace

    def spy_replace(src, dst):
        nonlocal idx_rewrites
        if Path(dst).name == ".receipts.idx":
            idx_rewrites += 1
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    for i in range(100):
        w = w1 if i % 2 == 0 else w2
        w.commit(w.stage(_draft(f"g{i:03d}", "2024-01-02"), _frame("2024-01-02", float(i))), fsync_files=False)
    assert idx_rewrites == 0
    assert len(OutputStore(root).receipts()) == 100


def test_ridge_fit_day_cache_respects_requested_day(mock_root, tmp_path):
    """Cached _fit_done must not return a future FIT attempt when fit_day is queried for an earlier BLOCKED day."""
    from quant_engine.models.ridge.lab import ATTEMPT, BLOCKED, FIT
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "timing")
    lab = RidgeLab(src, tmp_path / "out", cfg.profile, cfg.series)
    run_full(lab)
    eng = lab.engine()

    # Find a (series, anchor) that was BLOCKED on an earlier day and FIT on a later day.
    found = None
    for s in lab.series:
        atts = [r.diagnostics for r in lab.ridge_store.receipts(ATTEMPT) if r.output_group == s.name]
        by_anchor: dict[str, list[dict]] = {}
        for a in atts:
            by_anchor.setdefault(a["anchor"], []).append(a)
        for anchor, rows in by_anchor.items():
            blocked = [r for r in rows if r["status"] == BLOCKED]
            fit = [r for r in rows if r["status"] == FIT]
            if blocked and fit:
                found = (s, date.fromisoformat(blocked[0]["attempt_day"]), date.fromisoformat(fit[0]["attempt_day"]))
                break
        if found:
            break
    assert found is not None
    s, early_day, fit_day_later = found
    same_lab_early = lab.fit_day(eng, s, early_day)
    fresh_lab = RidgeLab(src, tmp_path / "out", cfg.profile, cfg.series)
    fresh_early = fresh_lab.fit_day(fresh_lab.engine(), s, early_day)
    assert same_lab_early["status"] == BLOCKED == fresh_early["status"]
    assert same_lab_early["attempt_day"] == early_day.isoformat()
    assert lab.fit_day(eng, s, fit_day_later)["status"] == FIT


def test_same_store_artifact_retry_with_tuple_diagnostics(tmp_path):
    """Identical put_artifact retry with tuple diagnostics succeeds both in-process and after restart."""
    store = OutputStore(tmp_path / "out")
    df = pl.DataFrame({"x": [1.0, 2.0]})
    diag = {"features": ("x",), "nested": {"pair": (1, 2)}}
    r1 = store.put_artifact("ridge_test", "g", "2024-01-02", df, snapshot="snap", diagnostics=diag)
    r2 = store.put_artifact("ridge_test", "g", "2024-01-02", df, snapshot="snap", diagnostics=diag)
    r3 = OutputStore(tmp_path / "out").put_artifact("ridge_test", "g", "2024-01-02", df, snapshot="snap", diagnostics=diag)
    assert r1.commit_seq == r2.commit_seq == r3.commit_seq == 1


def test_day_frames_not_retained_across_standalone_run_or_ridge_fit(mock_root, tmp_path):
    """Standalone Engine.run and on-demand Ridge fitting must not retain finished frames in _day_frames."""
    from quant_engine.models.ridge.lab import L1_PV, run_fits
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "base")

    # 1. Fitting from an empty store with one shared Engine leaves _day_frames and _block_frames empty.
    lab = RidgeLab(src, tmp_path / "fit_only", cfg.profile, cfg.series)
    eng = lab.engine()
    run_fits(lab, lab.use_days, _eng=eng)
    assert len(eng._day_frames) == 0 and len(eng._block_frames) == 0

    # 2. Direct Engine.run across all timing days leaves _day_frames empty.
    src_t = mock_root("ridge", "timing")
    lab_t = RidgeLab(src_t, tmp_path / "direct", cfg.profile, cfg.series)
    eng_t = lab_t.engine()
    for d in lab_t.use_days:
        eng_t.run(L1_PV, d)
    assert len(eng_t._day_frames) == 0 and len(eng_t._block_frames) == 0


def test_yaml_block_days_accepted_and_threaded(mock_root, tmp_path, monkeypatch):
    """YAML validators for ridge, pipeline and barra accept run.block_days (and reject < 1) and thread it."""
    import yaml
    from quant_engine.operators.barra.config import parse_config as parse_barra
    from quant_engine.config import ConfigError as CoreConfigError, parse_pipeline
    from quant_engine.models.ridge.config import ConfigError as RidgeConfigError, parse_config as parse_ridge
    from quant_engine.models.ridge.lab import run_pipeline

    # Ridge YAML
    raw_r = yaml.safe_load(Path("configs/ridge/tiny.yaml").read_text())
    raw_r["fixture"] = str(mock_root("ridge", "base"))
    raw_r["out"] = str(tmp_path / "ridge_out")
    raw_r["run"]["block_days"] = 2
    cfg_r = parse_ridge(raw_r, Path("configs/ridge/tiny.yaml"))
    assert cfg_r.run.block_days == 2
    preload_lens: list[int] = []
    orig_prep = Engine.prepare_block
    monkeypatch.setattr(Engine, "prepare_block", lambda self, days, names=None: (preload_lens.append(len(days)), orig_prep(self, days, names))[1])
    run_pipeline(cfg_r)
    assert preload_lens and max(preload_lens) <= 2

    raw_r["run"]["block_days"] = 0
    with pytest.raises(RidgeConfigError):
        parse_ridge(raw_r, Path("configs/ridge/tiny.yaml"))

    # Pipeline YAML
    raw_p = yaml.safe_load(Path("configs/pipeline/tiny.yaml").read_text())
    raw_p["run"]["block_days"] = 5
    cfg_p = parse_pipeline(raw_p, "configs/pipeline/tiny.yaml")
    assert cfg_p.run.block_days == 5
    raw_p["run"]["block_days"] = 0
    with pytest.raises(CoreConfigError):
        parse_pipeline(raw_p, "configs/pipeline/tiny.yaml")

    # Barra YAML
    raw_b = yaml.safe_load(Path("configs/barra/tiny.yaml").read_text())
    raw_b["dask"]["block_days"] = 4
    raw_b["run"]["block_days"] = 3
    cfg_b = parse_barra(raw_b, "configs/barra/tiny.yaml")
    assert cfg_b.dask.block_days == 4 and cfg_b.run.block_days == 3


def test_block_scan_measures_projected_bytes_and_row_group_chunks(tmp_path):
    """Block preload reports exact projected column chunks across row groups and projected bytes < file_bytes."""
    import pyarrow.parquet as pq
    days = trading_calendar(4, "2024-01-02")
    w = Writer(tmp_path / "fx")
    w.calendar(days)
    w.family("f/wide", {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    rng = np.random.default_rng(42)
    ids = np.arange(1, 401, dtype=np.int64)
    refs_meta = []
    for d in days[:2]:
        df = pl.DataFrame({
            "d": [d] * ids.size, "id": ids, "available_time": [stamp(d)] * ids.size,
            **{f"c{i}": rng.standard_normal(ids.size) for i in range(10)},
        })
        rel = f"f/wide/file_day={d.isoformat()}/part-r0.parquet"
        path = tmp_path / "fx" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(df.to_arrow(), path, row_group_size=100)  # 4 row groups per file
        assert pq.read_metadata(path).num_row_groups == 4
        rec = {"dataset": "f/wide", "file_day": d.isoformat(), "revision_id": "r0", "path": rel,
               "row_count": ids.size, "status": "committed", "available_time": stamp(d),
               "snapshot_id": f"f/wide:{d.isoformat()}:r0"}
        with (tmp_path / "fx" / "partitions.jsonl").open("a", encoding="utf8") as h:
            h.write(json.dumps(rec) + "\n")
        refs_meta.append(d)

    reg = FamilyRegistry.load(tmp_path / "fx" / "families")
    cat = Catalog(tmp_path / "fx", reg)
    fam = reg["f/wide"]
    refs = [cat.entries("f/wide", d)[0] for d in refs_meta]

    # Project 1 data col (+ d, id, available_time = 4 cols) x 4 row groups x 2 files = 32 chunks.
    acc4 = DataAccess(cat, reg)
    acc4.preload_refs([(fam, r, ("c0",), "read") for r in refs])
    # Project 2 data cols (+ d, id, available_time = 5 cols) x 4 row groups x 2 files = 40 chunks.
    acc5 = DataAccess(cat, reg)
    acc5.preload_refs([(fam, r, ("c0", "c1"), "read") for r in refs])

    assert acc4.scan.column_chunks == 32
    assert acc5.scan.column_chunks == 40
    assert 0 < acc4.scan.bytes_read < acc5.scan.bytes_read < acc4.scan.file_bytes
    assert acc4.scan.file_bytes == acc5.scan.file_bytes

    # With key_filter matching only IDs in the first row group (1..100), 3 of 4 row groups per file are skipped.
    acc_pruned = DataAccess(cat, reg)
    acc_pruned.preload_refs([(fam, r, ("c0",), "read") for r in refs])
    from quant_engine.access.scan import block_file_stats
    bfs = block_file_stats(cat.path(refs[0]), ("d", "id", "available_time", "c0"),
                           key_filter=("id", frozenset({1, 2, 3})))
    assert bfs.row_groups_skipped == 3 and bfs.column_chunks == 4

