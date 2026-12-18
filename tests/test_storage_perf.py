"""Regression tests for LTQE-11: O(1) receipts log, crash recovery, commit_batch, bounded rings and block parity."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mock.generate import trading_calendar
from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from quant_engine.access.ring import Ring
from quant_engine.api import (Calendar, Catalog, Dag, Engine, OutputStore, Reason, Receipt, Refusal, Status,
                              frames_identical, run_use_day)
from quant_engine.barra.pipeline import compare_stores
from quant_engine.planner import Planner
from quant_engine.ridge import RidgeLab, load_config, run_full, run_incremental, run_sharded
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
