"""Run independent output groups on a shared Engine and account for their I/O."""
from __future__ import annotations

import os
import time
from datetime import date
from typing import Sequence, TypeVar

from ..api import Engine
from .config import READ_MODES

T = TypeVar("T")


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
            for g, rec in zip(staged_groups, eng.store.commit_batch(staged_items)):
                statuses[g] = rec.status.value
    finally:
        if release:
            eng.release_day(day)
    wall = (time.perf_counter() - t0) * 1e3
    return {"wall_ms": wall, "stages": eng.watch.since(before), "statuses": statuses, "pid": os.getpid(),
            **_counts(eng, calls, logged, scanned, commits_before)}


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
