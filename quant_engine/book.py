"""Alpha book: many Barra L1 output groups on one Engine (one planner, catalog, store and basis cache).

daily_update runs every group of one use_day single-process; update_dask spreads
the same groups over Dask workers; backfill runs date shards. All return the
exclusive stage ledger (quant_engine.profiling) so overhead can be named.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .api import AlphaSpec, Calendar, Catalog, Dag, Engine, OutputStore, Status
from .barra.basis import Policy
from .barra.operator import BarraRunner, barra_spec
from .barra.pipeline import cluster_aggregate_rss_mb, current_rss_mb, peak_rss_mb
from .access import FamilyRegistry
from .runtime import partition_blocks
from .scale import FAMILIES, ScaleFixture

READ_MODES = ("shared_day", "shared_rings", "independent")
READ_MODE_TEXT = {
    "shared_day": "Engine.prepare_day (one fused scan + one axis for the day) and the engine's shared access rings",
    "shared_rings": "the engine's shared access rings only (no day-level fused scan)",
    "independent": "a fresh access layer per group: every group reads and key-matches its own sources (baseline)",
}
STAGES = ("open", "prepare", "plan", "preflight", "read", "align", "kernel", "frame", "write", "verify", "commit", "fsync",
          "receipt_index", "output_read")


@dataclass(frozen=True)
class Book:
    """Fixture + kernel path + policy; groups are the fixture's raw-alpha datasets."""
    fixture: ScaleFixture
    path: str = "B3"
    policy: Policy = Policy()
    read_mode: str = "shared_day"   # READ_MODES: how the groups of one day share reads (speed only)

    def group(self, g: int) -> str:
        return f"book_{g:04d}"

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(self.group(g) for g in range(self.fixture.datasets))

    def use_days(self) -> list[date]:
        return Calendar.from_json(Path(self.fixture.root) / "calendar.json").sessions[1:self.fixture.days + 1]


def book_specs(book: Book, registry, runner: BarraRunner) -> tuple[AlphaSpec, ...]:
    """One Barra L1 output group per raw-alpha dataset; all share the runner (basis and factor caches)."""
    fx = book.fixture
    return tuple(barra_spec(registry, runner, p=fx.shape["p"], m=fx.alphas_per_dataset, name=book.group(g),
                            alpha_dataset=fx.dataset(g), alpha_columns=fx.columns(g)) for g in range(fx.datasets))


def open_engine(book: Book, store: Path) -> tuple[Engine, BarraRunner, float]:
    """Engine over every group of the book; returns (engine, runner, open ms: registry, manifest, calendar, DAG)."""
    t0 = time.perf_counter()
    root = Path(book.fixture.root)
    reg = FamilyRegistry.load(root / FAMILIES)
    runner = BarraRunner(path=book.path, policy=book.policy)
    specs = book_specs(book, reg, runner)
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"), Dag(specs), OutputStore(store))
    return eng, runner, (time.perf_counter() - t0) * 1e3


def run_groups(eng: Engine, groups, day: date, *, read_mode: str = "shared_day", release: bool = True) -> dict:
    """Run the given groups at one use_day with atomic commit_batch; statuses and exclusive stage ms."""
    if read_mode not in READ_MODES:
        raise ValueError(f"read_mode {read_mode!r} not in {READ_MODES}")
    before = eng.watch.snapshot()
    calls, logged, scanned = dict(eng.watch.calls), len(eng.catalog.read_log), _scan_opens(eng)
    commits_before = eng.store.commit_count
    t0 = time.perf_counter()
    if read_mode == "shared_day":
        eng.prepare_day(day)
    statuses = {}
    staged_groups = []
    staged_items = []
    try:
        for g in groups:
            if read_mode == "independent":
                _retire_access(eng)
            existing, staged = eng.stage_group(g, day, fast=True)
            if existing is not None:
                statuses[g] = existing.status.value
            elif staged is not None:
                staged_groups.append(g)
                staged_items.append(staged)
        if staged_items:
            for g, rec in zip(staged_groups, eng.store.commit_batch(staged_items, fsync_files=False)):
                statuses[g] = rec.status.value
    finally:
        if release:
            eng.release_day(day)
    wall = (time.perf_counter() - t0) * 1e3
    return {"wall_ms": wall, "stages": eng.watch.since(before), "statuses": statuses, "pid": os.getpid(),
            **_counts(eng, calls, logged, scanned, commits_before)}


def daily_update(book: Book, store: Path, day: date) -> dict:
    """Single-process daily update: open a fresh engine, run every group of `day` once."""
    t0 = time.perf_counter()
    eng, runner, open_ms = open_engine(book, store)
    out = run_groups(eng, book.groups, day, read_mode=book.read_mode)
    out["stages"] = {"open": open_ms, **out["stages"]}
    out["wall_ms"] = (time.perf_counter() - t0) * 1e3
    out["basis_builds"] = runner.basis_builds
    rss_peak = peak_rss_mb()
    out["driver_peak_rss_mb"] = rss_peak
    out["worker_peak_rss_mb"] = rss_peak
    out["simultaneous_aggregate_rss_mb"] = current_rss_mb()
    return out


def _retire_access(eng: Engine) -> None:
    """Drop the engine's access layer (rings, maps, axes); its scan bytes stay counted."""
    if eng.access is not None:
        eng.retired_bytes = getattr(eng, "retired_bytes", 0) + eng.access.scan.bytes_read
        eng.access = None


def _scan_opens(eng: Engine) -> tuple[int, int]:
    """(opens, bytes read) of the engine's data access layers so far (retired ones included)."""
    retired = getattr(eng, "retired_bytes", 0)
    return (eng.access.scan.opens, eng.access.scan.bytes_read + retired) if eng.access is not None else (0, retired)


def _counts(eng: Engine, calls: dict, logged: int, scanned: tuple[int, int] = (0, 0),
            commits_before: int = 0) -> dict:
    """Partition opens by purpose (core and access-layer reads both log to the catalog), access bytes read,
    commits and fsyncs since a mark."""
    opens: dict[str, int] = {}
    for _, purpose in eng.catalog.read_log[logged:]:
        opens[purpose] = opens.get(purpose, 0) + 1
    scan = _scan_opens(eng)
    return {"opens": opens, "bytes_read": scan[1] - scanned[1],
            "commits": eng.store.commit_count - commits_before,
            "fsyncs": eng.watch.calls.get("fsync", 0) - calls.get("fsync", 0)}


def _merge_opens(results: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in results:
        for k, v in r["opens"].items():
            out[k] = out.get(k, 0) + v
    return out


_WORKER: dict = {}   # per worker process: (book, store) -> (engine, runner)


def _worker_task(book: Book, store: str, groups: tuple[str, ...], day: str) -> dict:
    """Dask task: reuse this worker's engine for (book, store), else open one (cost reported)."""
    t0 = time.perf_counter()
    key = (book, store)
    open_ms = 0.0
    if key not in _WORKER:
        _WORKER.clear()
        eng, runner, open_ms = open_engine(book, Path(store))
        _WORKER[key] = (eng, runner)
    eng, runner = _WORKER[key]
    out = run_groups(eng, groups, date.fromisoformat(day), read_mode=book.read_mode)
    out["stages"] = {"open": open_ms, **out["stages"]}
    out["task_ms"] = (time.perf_counter() - t0) * 1e3
    out["worker_peak_rss_mb"] = peak_rss_mb()
    out["worker_current_rss_mb"] = current_rss_mb()
    return out


def update_dask(client, book: Book, store: Path, day: date, *, chunks: int | None) -> dict:
    """Daily update on Dask: one task per group (chunks=None) or `chunks` tasks of contiguous groups.

    scheduling_ms = wall - max busy time of any worker process (submit, transfer, queueing, gather).
    """
    groups = book.groups
    parts = [(g,) for g in groups] if chunks is None else [
        tuple(groups[i::chunks]) for i in range(chunks) if groups[i::chunks]]
    t0 = time.perf_counter()
    futures = [client.submit(_worker_task, book, str(store), part, day.isoformat(), pure=False) for part in parts]
    results = client.gather(futures)
    wall = (time.perf_counter() - t0) * 1e3
    driver_peak = peak_rss_mb()
    sim_agg = cluster_aggregate_rss_mb(client)
    busy: dict[int, float] = {}
    worker_peaks: dict[int, float] = {}
    stages: dict[str, float] = {}
    for r in results:
        busy[r["pid"]] = busy.get(r["pid"], 0.0) + r["task_ms"]
        worker_peaks[r["pid"]] = max(worker_peaks.get(r["pid"], 0.0), r["worker_peak_rss_mb"])
        for k, v in r["stages"].items():
            stages[k] = stages.get(k, 0.0) + v
    statuses = {g: s for r in results for g, s in r["statuses"].items()}
    return {"wall_ms": wall, "tasks": len(parts), "workers_used": len(busy), "max_worker_busy_ms": max(busy.values()),
            "scheduling_ms": wall - max(busy.values()), "stages": stages, "statuses": statuses,
            "commits": sum(r["commits"] for r in results), "opens": _merge_opens(results),
            "bytes_read": sum(r["bytes_read"] for r in results),
            "driver_peak_rss_mb": driver_peak, "worker_peak_rss_mb": max(worker_peaks.values()),
            "worker_peaks_sum_mb": sum(worker_peaks.values()), "simultaneous_aggregate_rss_mb": sim_agg}


def _block_task(book: Book, store: str, days: list[str], block_days: int | None = None) -> dict:
    eng, runner, open_ms = open_engine(book, Path(store))
    calls, logged, scanned = dict(eng.watch.calls), len(eng.catalog.read_log), _scan_opens(eng)
    commits_before = eng.store.commit_count
    t0 = time.perf_counter()
    statuses = {}
    parsed_days = [date.fromisoformat(d) for d in days]
    for blk in partition_blocks(parsed_days, block_days):
        if book.read_mode != "independent" and len(blk) > 1:
            eng.prepare_block(blk, book.groups)
        staged_keys: list[str] = []
        staged_items = []
        try:
            for d in blk:
                d_iso = d.isoformat()
                if book.read_mode == "shared_day":
                    eng.prepare_day(d)
                try:
                    for g in book.groups:
                        if book.read_mode == "independent":
                            _retire_access(eng)
                        existing, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                        if existing is not None:
                            statuses[f"{g}:{d_iso}"] = existing.status.value
                        elif staged is not None:
                            staged_keys.append(f"{g}:{d_iso}")
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                for key, rec in zip(staged_keys, eng.store.commit_batch(staged_items, fsync_files=False)):
                    statuses[key] = rec.status.value
        finally:
            eng.release_block()
    return {"days": days, "elapsed_ms": (time.perf_counter() - t0) * 1e3 + open_ms,
            "stages": {"open": open_ms, **eng.watch.snapshot()}, "statuses": statuses, "pid": os.getpid(),
            "worker_peak_rss_mb": peak_rss_mb(), "worker_current_rss_mb": current_rss_mb(),
            **_counts(eng, calls, logged, scanned, commits_before)}


def backfill(book: Book, store: Path, days: list[date], *, client=None, shard_days: int = 20,
             block_days: int | None = None) -> dict:
    """Backfill `days` in date shards with monthly/block preloading and atomic commit_batch."""
    names = [d.isoformat() for d in days]
    blocks = [names[i:i + shard_days] for i in range(0, len(names), shard_days)]
    t0 = time.perf_counter()
    if client is None:
        results = [_block_task(book, str(store), b, block_days) for b in blocks]
        wall = (time.perf_counter() - t0) * 1e3
        driver_peak = peak_rss_mb()
        worker_peak = driver_peak
        sim_agg = current_rss_mb()
    else:
        results = client.gather([client.submit(_block_task, book, str(store), b, block_days, pure=False)
                                 for b in blocks])
        wall = (time.perf_counter() - t0) * 1e3
        driver_peak = peak_rss_mb()
        worker_peaks: dict[int, float] = {}
        for r in results:
            worker_peaks[r["pid"]] = max(worker_peaks.get(r["pid"], 0.0), r["worker_peak_rss_mb"])
        worker_peak = max(worker_peaks.values())
        sim_agg = cluster_aggregate_rss_mb(client)
    statuses = {k: v for r in results for k, v in r["statuses"].items()}
    stages: dict[str, float] = {}
    for r in results:
        for k, v in r["stages"].items():
            stages[k] = stages.get(k, 0.0) + v
    counts = {s.value: sum(v == s.value for v in statuses.values()) for s in Status}
    return {"wall_ms": wall, "blocks": len(blocks), "stages": stages, "status_counts": counts,
            "commits": sum(r["commits"] for r in results), "driver_peak_rss_mb": driver_peak,
            "worker_peak_rss_mb": worker_peak, "simultaneous_aggregate_rss_mb": sim_agg}
