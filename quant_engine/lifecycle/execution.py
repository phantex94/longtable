"""Execute the same DAG in full, incremental or sharded order."""
from __future__ import annotations

import random
import time
from copy import copy
from dataclasses import fields
from datetime import date
from functools import partial
from typing import Sequence

import polars as pl

from ..api import Catalog, Engine, OutputStore, Refusal, Reason, Receipt, Status
from ..runtime import partition_blocks
from ..utils import fallback_logging
from ..utils.columns import validate_schema
from ..utils.execution import _retire_access, contiguous_ranges, release_engine, run_groups
from .training import TrainingLifecycle

BACKFILL_TOPOLOGIES = ("contiguous", "shuffled")


def io_counts(eng: Engine) -> dict:
    """Measured raw I/O of one engine: partition opens by purpose and logical bytes of the files read."""
    opens: dict[str, int] = {}
    size = 0
    for snapshot_id, purpose in eng.catalog.read_log:
        opens[purpose] = opens.get(purpose, 0) + 1
        if purpose != "integrity":
            dataset, day, revision = snapshot_id.rsplit(":", 2)
            ref = next(r for r in eng.catalog.entries(dataset, date.fromisoformat(day)) if r.revision_id == revision)
            size += eng.catalog.path(ref).stat().st_size
    return {"opens": opens, "logical_bytes": size}


def l1_groups(eng: Engine) -> tuple[str, ...]:
    """Every L1 output group of the DAG."""
    return tuple(n for n in eng.dag.order if eng.dag[n].level == "L1")


def _preload_alpha_frames(eng: Engine, names: tuple[str, ...], days: Sequence[date]) -> None:
    """Cache only whole frames. Narrow consumers use the Engine's projected parent scan."""
    uniq_days = tuple(dict.fromkeys(days))
    narrow = {p for child in eng.dag.alphas.values() for p in child.parents
              if child.operator.context is not None
              and len(child.operator.context.parent_fields(p)) < len(eng.dag[p].outputs)}
    names = tuple(n for n in names if n not in narrow)
    if not uniq_days or not names:
        return
    snap = eng.catalog.snapshot
    eng.store._refresh()
    eng.store.preload_keys([f"alpha:{n}:{d.isoformat()}:{snap}" for n in names for d in uniq_days
                            if (n, d) not in eng._block_frames and (n, d) not in eng._frames])
    for name in names:
        items: list[tuple[date, Receipt]] = []
        for d in uniq_days:
            if (name, d) in eng._block_frames or (name, d) in eng._frames:
                continue
            rec = eng.store._receipt_loaded(f"alpha:{name}:{d.isoformat()}:{snap}")
            if rec is None:
                continue
            eng._check_receipt(name, d, rec)
            if rec.status == Status.FRESH and rec.path is not None:
                items.append((d, rec))
        if not items:
            continue
        if len(items) == 1:
            d, rec = items[0]
            eng._block_frames[(name, d)] = eng.store.read(rec)
            continue
        paths = [str(eng.store.root / rec.path) for _, rec in items]
        for (_, rec), path in zip(items, paths):
            validate_schema(rec, pl.read_parquet_schema(path), reading=True)
        try:
            with eng.store.watch.section("output_read"):
                combined = pl.scan_parquet(paths, include_file_paths="__qe_path").collect()
                schema = {c: t for c, t in combined.schema.items() if c != "__qe_path"}
                empty = pl.DataFrame(schema=schema)
                parts = (combined.partition_by("__qe_path", as_dict=True, maintain_order=True, include_key=False)
                         if combined.height else {})
            for (d, _), path in zip(items, paths):
                eng._block_frames[(name, d)] = parts.get((path,), empty)
        except pl.exceptions.PolarsError:
            for d, rec in items:
                eng._block_frames[(name, d)] = eng.store.read(rec)


def _exec_l1_blocks(lab: TrainingLifecycle, eng: Engine, blocks: Sequence[Sequence[date]]) -> None:
    """Execute L1 groups one bounded date block at a time with Polars preload and atomic commit_batch."""
    groups = l1_groups(eng)
    for blk in blocks:
        if lab.read_mode != "independent" and len(blk) > 1:
            eng.prepare_block(blk, groups)
        staged_items = []
        try:
            for d in blk:
                if lab.read_mode == "shared_day":
                    eng.prepare_day(d)
                try:
                    for g in groups:
                        if lab.read_mode == "independent":
                            _retire_access(eng)
                        _, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                        if staged is not None:
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items)
        finally:
            eng.release_block()


def _exec_infer_blocks(lab: TrainingLifecycle, eng: Engine, blocks: Sequence[Sequence[date]]) -> None:
    """Execute L2/L3 groups one bounded date block at a time with Polars L1 preload and atomic commit_batch."""
    upper = tuple(n for n in eng.dag.order if eng.dag[n].level != "L1")
    for blk in blocks:
        _preload_alpha_frames(eng, lab.groups, blk)
        staged_items = []
        try:
            for d in blk:
                try:
                    for name in upper:
                        _, staged = eng.stage_group(name, d, fast=True, keep_block_frame=True)
                        if staged is not None:
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items)
        finally:
            eng.release_block()


@fallback_logging.operation()
def run_l1(lab: TrainingLifecycle, days, *, block_days: int | None = None, _catalog_lines=None,
           _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    _exec_l1_blocks(lab, eng, partition_blocks(days, block_days))
    return io_counts(eng)


@fallback_logging.operation()
def prepare(lab: TrainingLifecycle, jobs, *, _catalog_lines=None, _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    try:
        # Chunk into block batches to keep peak memory bounded while batching scan_parquet + commit_batch.
        for i in range(0, len(jobs), 256):
            lab.prepare_batch(eng, jobs[i:i + 256])
        return io_counts(eng)
    finally:
        release_engine(eng)


@fallback_logging.operation()
def run_fits(lab: TrainingLifecycle, days, *, _catalog_lines=None, _catalog_integrity=None, _eng: Engine | None = None) -> dict:
    eng = _eng if _eng is not None else lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    for d in days:
        for s in lab.series:
            lab.fit_day(eng, s, d)
    return {**io_counts(eng), "cache_hits": getattr(eng, "cache_hits", 0)}


@fallback_logging.operation()
def run_infer(lab: TrainingLifecycle, days, *, block_days: int | None = None, _catalog_lines=None,
              _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    _exec_infer_blocks(lab, eng, partition_blocks(days, block_days))
    return {"book_reads": list(eng.book.reads), "raw_reads": list(eng.catalog.read_log), **io_counts(eng)}


@fallback_logging.operation()
def run_full(lab: TrainingLifecycle, days=None, *, block_days: int | None = None) -> dict:
    days = tuple(days or lab.use_days)
    cat = Catalog(lab.fixture, lab.registry, snapshot=lab.snapshot)
    kw = {"_catalog_lines": cat._lines, "_catalog_integrity": cat._integrity}
    return {"l1": run_l1(lab, days, block_days=block_days, **kw), "fit": run_fits(lab, days, **kw),
            "infer": run_infer(lab, days, block_days=block_days, **kw)}


@fallback_logging.operation()
def run_incremental(lab: TrainingLifecycle, days=None) -> None:
    """Day by day: L1, fit decision, L2/L3 for the same use_day (one commit_batch on non-fit days)."""
    eng = lab.engine()
    l1 = l1_groups(eng)
    upper = tuple(n for n in eng.dag.order if eng.dag[n].level != "L1")
    for d in tuple(days or lab.use_days):
        anchor = lab.schedule.anchor_for(d)
        needs_fit = anchor is not None and any(
            (done := lab._fit_done.get((s.name, anchor))) is None or d < date.fromisoformat(done["attempt_day"])
            for s in lab.series
        )
        if needs_fit:
            run_groups(eng, l1, d, read_mode=lab.read_mode, release=False)
            for s in lab.series:
                lab.fit_day(eng, s, d)
            run_upper(eng, d)
        else:
            if lab.read_mode == "shared_day":
                eng.prepare_day(d)
            staged_items = []
            try:
                for g in l1:
                    if lab.read_mode == "independent":
                        _retire_access(eng)
                    _, staged = eng.stage_group(g, d, fast=True)
                    if staged is not None:
                        staged_items.append(staged)
                for name in upper:
                    _, staged = eng.stage_group(name, d, fast=True)
                    if staged is not None:
                        staged_items.append(staged)
                if staged_items:
                    eng.store.commit_batch(staged_items)
            finally:
                eng.release_day(d)


@fallback_logging.operation()
def run_upper(eng: Engine, d: date) -> dict:
    """L2 / L3 groups of one use_day after its L1 lane ran (no second day scan); receipts of every group."""
    out: dict[str, Receipt] = {}
    staged_names: list[str] = []
    staged_items = []
    try:
        for name in eng.dag.order:
            existing, staged = eng.stage_group(name, d, fast=True)
            if existing is not None:
                out[name] = existing
            elif staged is not None:
                staged_names.append(name)
                staged_items.append(staged)
        if staged_items:
            for name, rec in zip(staged_names, eng.store.commit_batch(staged_items)):
                out[name] = rec
    finally:
        eng.release_day(d)
    return out


def _blocks(days, size, seed):
    blocks = [tuple(days[i:i + size]) for i in range(0, len(days), size)]
    random.Random(seed).shuffle(blocks)
    return blocks


def _run_worker_blocks(lab: TrainingLifecycle, lane: str, block_list: list[tuple[date, ...]], _catalog_lines=None,
                       _catalog_integrity=None, _resolved_fits=None):
    """Run one worker's assigned blocks sequentially on one Engine, committing and releasing per block."""
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity,
                     _resolved_fits=_resolved_fits)
    try:
        if lane == "l1":
            _exec_l1_blocks(lab, eng, block_list)
            return io_counts(eng)
        _exec_infer_blocks(lab, eng, block_list)
        return {"book_reads": list(eng.book.reads), "raw_reads": list(eng.catalog.read_log), **io_counts(eng)}
    finally:
        release_engine(eng)


@fallback_logging.worker
def _task(lane: str, factory, arg):
    """Dask process/sync task: rebuild the lab from its picklable spec inside the worker, then run one lane."""
    lab = factory()
    if lane == "prepare":
        return prepare(lab, arg)
    return _run_worker_blocks(lab, lane, arg)


@fallback_logging.worker
def _thread_task(lane: str, lab: TrainingLifecycle, catalog_lines, catalog_integrity, arg, resolved_fits=None):
    """Dask thread task: share immutable registry/calendar/catalog lines, keep per-worker Engine and stores."""
    worker_lab = copy(lab)
    worker_lab.timings = []
    worker_lab._completed = set()
    worker_lab._fit_done = {}
    worker_lab.store = OutputStore(lab.out / lab.family)
    worker_lab._contributions = {}
    if lane == "prepare":
        io = prepare(worker_lab, arg, _catalog_lines=catalog_lines, _catalog_integrity=catalog_integrity)
        return io, worker_lab._contributions
    return _run_worker_blocks(worker_lab, lane, arg, _catalog_lines=catalog_lines,
                              _catalog_integrity=catalog_integrity, _resolved_fits=resolved_fits)


@fallback_logging.operation()
def run_backfill(lab: TrainingLifecycle, days=None, *, workers: int = 4, topology: str = "contiguous",
                 shard_days: int = 3, seed: int = 0, scheduler: str = "threads",
                 block_days: int | None = None) -> dict:
    """Dask backfill in P contiguous date ranges (default) or shuffled small shards: L1/prepare/infer parallel, fits in date order."""
    import dask
    if topology not in BACKFILL_TOPOLOGIES:
        raise ValueError(f"topology {topology!r} not in {BACKFILL_TOPOLOGIES}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    if topology == "shuffled" and (isinstance(shard_days, bool) or not isinstance(shard_days, int) or shard_days < 1):
        raise ValueError(f"shard_days must be >= 1, got {shard_days!r}")
    days = tuple(lab.use_days if days is None else days)
    opts = {"scheduler": scheduler, "num_workers": workers}
    if not days:
        return {"topology": topology, "blocks": [], "prepared": 0,
                "lane_ms": {"l1": 0.0, "plan": 0.0, "prepare": 0.0, "fit": 0.0, "infer": 0.0}, **opts}
    if topology == "contiguous":
        blocks = contiguous_ranges(days, workers)
        worker_blocks = [partition_blocks(r, block_days) for r in blocks]
    else:
        blocks = _blocks(days, shard_days, seed)
        exec_blocks = [sub for b in blocks for sub in partition_blocks(b, block_days)] if block_days is not None else blocks
        n_groups = max(1, min(workers, len(exec_blocks)))
        worker_blocks = [exec_blocks[i::n_groups] for i in range(n_groups) if exec_blocks[i::n_groups]]
    spec = partial(type(lab), **{f.name: getattr(lab, f.name) for f in fields(lab)
                                if f.init and f.name != "timings"})
    use_threads = scheduler == "threads"
    cat = Catalog(lab.fixture, lab.registry, snapshot=lab.snapshot) if use_threads else None
    cat_lines = cat._lines if cat is not None else None
    cat_int = cat._integrity if cat is not None else None
    lane_ms, t0 = {}, time.perf_counter()

    def compute(tasks):
        return fallback_logging.gather(dask.compute(*tasks, **opts))

    def lap(name):
        nonlocal t0
        now = time.perf_counter()
        lane_ms[name] = (now - t0) * 1e3
        t0 = now

    if use_threads:
        compute([dask.delayed(_thread_task)("l1", lab, cat_lines, cat_int, wb) for wb in worker_blocks])
    else:
        compute([dask.delayed(_task)("l1", spec, wb) for wb in worker_blocks])
    lap("l1")
    fit_eng = lab.engine(_catalog_lines=cat_lines, _catalog_integrity=cat_int)
    try:
        jobs = lab.fit_plan(fit_eng, days) if lab.cache_daily else ()
        # A retry can precede the next planned cutoff. Only prepare each sample's first use eagerly.
        first = {}
        for t, cutoff in sorted(jobs):
            first.setdefault(t, cutoff)
        if topology == "contiguous":
            chunks = [list(c) for c in contiguous_ranges(list(first.items()), workers)]
        else:
            shuffled = list(first.items())
            random.Random(seed + 1).shuffle(shuffled)
            chunks = [shuffled[i::workers] for i in range(workers)]
        lap("plan")
        if use_threads:
            prep_res = compute([dask.delayed(_thread_task)("prepare", lab, cat_lines, cat_int, c)
                                for c in chunks if c])
            for _, contribs in prep_res:
                lab._contributions.update(contribs)
        else:
            compute([dask.delayed(_task)("prepare", spec, c) for c in chunks if c])
        lap("prepare")
        run_fits(lab, days, _eng=fit_eng)
        lap("fit")
        resolved_fits = None
        if use_threads:
            # Pre-resolve immutable pinned models once per anchor so worker threads skip duplicate version checks.
            anchors = lab.schedule.anchors
            last_day = max(days)
            for s in lab.series:
                for i, a in enumerate(anchors):
                    if a > last_day:
                        break
                    span_end = min(last_day, lab.calendar.prev_td(anchors[i + 1], 1)) if i + 1 < len(anchors) else last_day
                    try:
                        fit_eng.book.model_for(s.name, span_end)
                    except Refusal as exc:
                        if exc.reason == Reason.CONTENT_CONFLICT:
                            raise
                    except RuntimeError:
                        pass
            resolved_fits = dict(fit_eng.book._resolved_fit)
    finally:
        release_engine(fit_eng)
    if use_threads:
        compute([dask.delayed(_thread_task)("infer", lab, cat_lines, cat_int, wb, resolved_fits)
                 for wb in worker_blocks])
    else:
        compute([dask.delayed(_task)("infer", spec, wb) for wb in worker_blocks])
    lap("infer")
    return {"topology": topology, "blocks": [[d.isoformat() for d in b] for b in blocks],
            "prepared": len(first), "lane_ms": lane_ms, **opts}


def run_sharded(lab: TrainingLifecycle, days=None, *, workers: int = 4, shard_days: int = 3, seed: int = 0,
                scheduler: str = "threads", block_days: int | None = None,
                topology: str = "shuffled") -> dict:
    """Dask date shards in random order (default for order-invariance tests) or contiguous date ranges."""
    return run_backfill(lab, days, workers=workers, topology=topology, shard_days=shard_days, seed=seed,
                        scheduler=scheduler, block_days=block_days)
