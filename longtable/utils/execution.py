"""Run independent output groups on a shared Engine or chunked across Dask workers."""
from __future__ import annotations

import inspect
import os
import time
from contextlib import contextmanager
from datetime import date
from typing import Callable, Sequence, TypeVar

from ..api import Engine
from ..records import Status
from ..runtime import partition_blocks
from .config import READ_MODES
from .environment import blas_env, cluster_aggregate_rss_mb, current_rss_mb, peak_rss_mb
from . import fallback_logging

T = TypeVar("T")


@contextmanager
def local_client(workers: int, threads: int = 1, *, set_as_default: bool = True,
                 dashboard_address: str | None = None):
    """Start isolated Dask processes with thread limits in place before worker imports."""
    from distributed import Client, LocalCluster

    with LocalCluster(n_workers=workers, threads_per_worker=1, processes=True,
                      dashboard_address=dashboard_address, env=blas_env(threads), silence_logs=40) as cluster:
        with Client(cluster, set_as_default=set_as_default) as client:
            client.wait_for_workers(workers)
            yield client


def contiguous_ranges(days: Sequence[T], workers: int) -> list[tuple[T, ...]]:
    """Split an ordered sequence into min(workers, len(days)) balanced, contiguous ranges."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    seq = tuple(days)
    if not seq:
        return []
    n = min(workers, len(seq))
    q, r = divmod(len(seq), n)
    out: list[tuple[T, ...]] = []
    start = 0
    for i in range(n):
        end = start + q + (1 if i < r else 0)
        out.append(seq[start:end])
        start = end
    return out


def partition_groups(groups: Sequence[str], chunks: int) -> tuple[tuple[str, ...], ...]:
    """Split group names into deterministic, balanced, non-empty contiguous chunks."""
    if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
        raise ValueError(f"chunks must be an int >= 1, got {chunks!r}")
    return tuple(contiguous_ranges(groups, chunks))


def release_engine(eng: Engine) -> None:
    """Release engine caches and break the Engine <-> Planner reference cycle after a task."""
    eng.release_block()
    if eng.access is not None:
        eng.access._reset_day_cache(None)
        eng.access._day_axis.clear()
        eng.access._day_axis_layouts.clear()
        eng.access._panels.clear()
        eng.access._asof_index.clear()
        for ring in (eng.access.raw, eng.access.layouts, eng.access.maps, eng.access.blocks):
            ring.clear()
        eng.access = None
    eng.planner.verify = None
    eng.planner.committed = None


@fallback_logging.operation()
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
            existing, staged = eng.stage_group(g, day)
            if existing is not None:
                statuses[g] = existing.status.value
            elif staged is not None:
                staged_groups.append(g)
                staged_items.append(staged)
        if staged_items:
            for g, rec in zip(staged_groups, eng.store.commit_batch(staged_items)):
                statuses[g] = rec.status.value
    finally:
        if release:
            eng.release_day(day)
    wall = (time.perf_counter() - t0) * 1e3
    return {"wall_ms": wall, "stages": eng.watch.since(before), "statuses": statuses, "pid": os.getpid(),
            **_counts(eng, calls, logged, scanned, commits_before)}


def run_blocks(
    eng: Engine,
    groups: Sequence[str],
    blocks: Sequence[Sequence[date]],
    *,
    read_mode: str = "shared_day",
    preload: Callable[[Sequence[date]], None] | None = None,
    prepare_days: bool = True,
) -> dict[str, str]:
    """Execute groups over bounded date blocks with preload, day prep/release and per-block commit_batch."""
    statuses: dict[str, str] = {}
    for blk in blocks:
        if preload is not None:
            preload(blk)
        elif read_mode != "independent" and len(blk) > 1:
            eng.prepare_block(blk, groups)
        staged_keys: list[str] = []
        staged_items = []
        try:
            for d in blk:
                d_iso = d.isoformat()
                if prepare_days and read_mode == "shared_day":
                    eng.prepare_day(d)
                try:
                    for g in groups:
                        if prepare_days and read_mode == "independent":
                            _retire_access(eng)
                        existing, staged = eng.stage_group(g, d, keep_block_frame=True)
                        if existing is not None:
                            statuses[f"{g}:{d_iso}"] = existing.status.value
                        elif staged is not None:
                            staged_keys.append(f"{g}:{d_iso}")
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                for key, rec in zip(staged_keys, eng.store.commit_batch(staged_items)):
                    statuses[key] = rec.status.value
        finally:
            eng.release_block()
    return statuses


def _build_engine(engine_factory: Callable, chunk: tuple[str, ...]) -> Engine:
    """Invoke a picklable engine factory as factory(chunk) if it requires a positional arg, else factory()."""
    sig = inspect.signature(engine_factory)
    params = tuple(sig.parameters.values())
    wants_chunk = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL
        or (p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty)
        for p in params
    )
    return engine_factory(chunk) if wants_chunk else engine_factory()


def _run_chunk_span(
    eng: Engine,
    groups: tuple[str, ...],
    days: Sequence[date],
    *,
    read_mode: str = "shared_day",
    block_days: int | None = None,
    preload_blocks: bool = True,
) -> dict:
    """Run one chunk of groups over a contiguous date span on a single reused Engine."""
    if read_mode not in READ_MODES:
        raise ValueError(f"read_mode {read_mode!r} not in {READ_MODES}")
    calls, logged, scanned = dict(eng.watch.calls), len(eng.catalog.read_log), _scan_opens(eng)
    commits_before = eng.store.commit_count
    before = eng.watch.snapshot()
    statuses: dict[str, str] = {}
    status_counts = {s.value: 0 for s in Status}
    day_walls: list[float] = []
    t0 = time.perf_counter()

    for blk in partition_blocks(days, block_days):
        if preload_blocks and read_mode != "independent" and len(blk) > 1:
            eng.prepare_block(blk, groups)
        try:
            for d in blk:
                d_iso = d.isoformat()
                td = time.perf_counter()
                if read_mode == "shared_day":
                    eng.prepare_day(d)
                staged_keys: list[str] = []
                staged_items = []
                try:
                    for g in groups:
                        if read_mode == "independent":
                            _retire_access(eng)
                        existing, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                        if existing is not None:
                            val = existing.status.value
                            statuses[f"{g}:{d_iso}"] = val
                            status_counts[val] += 1
                        elif staged is not None:
                            staged_keys.append(f"{g}:{d_iso}")
                            staged_items.append(staged)
                    if staged_items:
                        for key, rec in zip(staged_keys, eng.store.commit_batch(staged_items)):
                            val = rec.status.value
                            statuses[key] = val
                            status_counts[val] += 1
                finally:
                    eng.release_day(d)
                day_walls.append((time.perf_counter() - td) * 1e3)
        finally:
            eng.release_block()

    wall_ms = (time.perf_counter() - t0) * 1e3
    acc_stats = eng.access.snapshot_stats() if eng.access is not None else {}
    return {
        "groups": groups,
        "days": [d.isoformat() for d in days],
        "wall_ms": wall_ms,
        "day_walls_ms": day_walls,
        "stages": eng.watch.since(before),
        "access_stats": acc_stats,
        "statuses": statuses,
        "status_counts": status_counts,
        "pid": os.getpid(),
        "worker_peak_rss_mb": peak_rss_mb(),
        "worker_current_rss_mb": current_rss_mb(),
        **_counts(eng, calls, logged, scanned, commits_before),
    }


@fallback_logging.worker
def _dask_chunk_task(
    engine_factory: Callable,
    groups: tuple[str, ...],
    day_isos: tuple[str, ...],
    read_mode: str,
    block_days: int | None,
    preload_blocks: bool,
) -> dict:
    """Dask task: open one Engine for this chunk and execute all assigned groups over `day_isos`."""
    t_task = time.perf_counter()
    t_open = time.perf_counter()
    eng = _build_engine(engine_factory, groups)
    open_ms = (time.perf_counter() - t_open) * 1e3
    try:
        days = [date.fromisoformat(d) for d in day_isos]
        out = _run_chunk_span(eng, groups, days, read_mode=read_mode, block_days=block_days,
                              preload_blocks=preload_blocks)
    finally:
        release_engine(eng)
    out["open_ms"] = open_ms
    out["stages"] = {"open": open_ms, **out["stages"]}
    out["task_ms"] = (time.perf_counter() - t_task) * 1e3
    out["worker_peak_rss_mb"] = peak_rss_mb()
    out["worker_current_rss_mb"] = current_rss_mb()
    return out


def _infer_workers(client) -> int:
    """Return active Dask worker count for `client`, falling back to 1."""
    info = client.scheduler_info() if hasattr(client, "scheduler_info") else {}
    return max(len(info.get("workers", {})), 1)


def run_groups_dask(
    client,
    engine_factory: Callable,
    groups: Sequence[str],
    days: Sequence[date] | date,
    *,
    chunks: int | None = None,
    read_mode: str = "shared_day",
    block_days: int | None = None,
    preload_blocks: bool = True,
) -> dict:
    """Run L1 groups over one day or a short date window in chunked alpha-parallel mode on Dask."""
    if read_mode not in READ_MODES:
        raise ValueError(f"read_mode {read_mode!r} not in {READ_MODES}")
    day_list = (days,) if isinstance(days, date) else tuple(days)
    group_list = tuple(groups)
    n_chunks = _infer_workers(client) if chunks is None else chunks
    parts = partition_groups(group_list, n_chunks)
    if not parts or not day_list:
        return {
            "wall_ms": 0.0, "tasks": 0, "workers_used": 0, "chunks": parts,
            "max_worker_busy_ms": 0.0, "scheduling_ms": 0.0,
            "stages": {}, "access_stats": {}, "statuses": {},
            "status_counts": {s.value: 0 for s in Status},
            "opens": {}, "bytes_read": 0, "commits": 0, "fsyncs": 0,
            "day_walls_ms": [], "driver_peak_rss_mb": peak_rss_mb(),
            "worker_peak_rss_mb": peak_rss_mb(), "aggregate_rss_mb": current_rss_mb(),
            "parts": [],
        }

    day_isos = tuple(d.isoformat() for d in day_list)
    t0 = time.perf_counter()
    futures = [
        client.submit(_dask_chunk_task, engine_factory, part, day_isos, read_mode, block_days,
                      preload_blocks, pure=False)
        for part in parts
    ]
    results = fallback_logging.gather(client.gather(futures))
    wall_ms = (time.perf_counter() - t0) * 1e3
    driver_peak = peak_rss_mb()
    agg_rss = cluster_aggregate_rss_mb(client)

    busy: dict[int, float] = {}
    worker_peaks: dict[int, float] = {}
    stages: dict[str, float] = {}
    acc_sum: dict[str, float] = {}
    opens: dict[str, int] = {}
    statuses: dict[str, str] = {}
    status_counts = {s.value: 0 for s in Status}
    day_walls: list[float] = []
    for r in results:
        pid = r["pid"]
        busy[pid] = busy.get(pid, 0.0) + r["task_ms"]
        worker_peaks[pid] = max(worker_peaks.get(pid, 0.0), r["worker_peak_rss_mb"])
        day_walls.extend(r["day_walls_ms"])
        statuses.update(r["statuses"])
        for k, v in r["status_counts"].items():
            status_counts[k] = status_counts.get(k, 0) + v
        for k, v in r["stages"].items():
            stages[k] = stages.get(k, 0.0) + float(v)
        for k, v in r["access_stats"].items():
            if isinstance(v, (int, float)):
                acc_sum[k] = acc_sum.get(k, 0) + v
        for k, v in r["opens"].items():
            opens[k] = opens.get(k, 0) + v

    max_busy = max(busy.values()) if busy else 0.0
    return {
        "wall_ms": wall_ms,
        "tasks": len(parts),
        "workers_used": len(busy),
        "chunks": parts,
        "max_worker_busy_ms": max_busy,
        "scheduling_ms": max(0.0, wall_ms - max_busy),
        "stages": stages,
        "access_stats": acc_sum,
        "statuses": statuses,
        "status_counts": status_counts,
        "opens": opens,
        "bytes_read": sum(r["bytes_read"] for r in results),
        "commits": sum(r["commits"] for r in results),
        "fsyncs": sum(r["fsyncs"] for r in results),
        "day_walls_ms": day_walls,
        "driver_peak_rss_mb": driver_peak,
        "worker_peak_rss_mb": max(worker_peaks.values()) if worker_peaks else driver_peak,
        "aggregate_rss_mb": agg_rss,
        "parts": results,
    }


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
    """Count partition opens, scan bytes, commits and fsyncs since a mark."""
    opens: dict[str, int] = {}
    for _, purpose in eng.catalog.read_log[logged:]:
        opens[purpose] = opens.get(purpose, 0) + 1
    scan = _scan_opens(eng)
    return {"opens": opens, "bytes_read": scan[1] - scanned[1],
            "commits": eng.store.commit_count - commits_before,
            "fsyncs": eng.watch.calls.get("fsync", 0) - calls.get("fsync", 0)}
