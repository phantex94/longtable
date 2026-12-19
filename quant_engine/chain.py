"""Combined chain: Barra L1 groups + Ridge L1 -> L2 -> L3 on one fixture, Engine, planner and store.

run (full | incremental | sharded), daily (one use_day) and backfill (date range on Dask)
take one PipelineConfig. Without a ridge part the chain is the Barra alpha book alone.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path

from .api import Calendar, OutputStore, Status
from .utils.environment import current_rss_mb, peak_rss_mb
from .book import Book, backfill as book_backfill, daily_update
from .config import ROOT, ConfigError, PipelineConfig
from .owned import clear, fresh, mark
from .scale import FAMILIES, ScaleFixture, build as build_scale, complete, write_families
from .utils import fallback_logging

PARTS = "parts"


def fixture_name(cfg: PipelineConfig) -> str:
    """Readable fixture folder name; it is also the snapshot label of every receipt."""
    parts = [cfg.profile, cfg.scenario, f"{cfg.days}d"]
    if cfg.barra is not None:
        parts.append(f"barra{cfg.barra.datasets}x{cfg.barra.alphas_per_dataset}-{cfg.barra.barra_profile}")
    if cfg.ridge is not None:
        parts.append("ridge")
    return "-".join(parts)


def fixture_root(cfg: PipelineConfig) -> Path:
    return cfg.work_dir / "fixtures" / fixture_name(cfg)


def store_root(cfg: PipelineConfig) -> Path:
    return cfg.work_dir / "store"


def _policy(cfg: PipelineConfig):
    from .operators.barra.config import load_config
    return load_config(cfg.barra.policy_from).policy


def _ridge_cfg(cfg: PipelineConfig):
    from .models.ridge import load_config
    rc = load_config(cfg.ridge, base=ROOT)
    if rc.profile.days != cfg.days:
        raise ConfigError(f"{cfg.source}: 'days' = {cfg.days} must equal the ridge profile days {rc.profile.days} "
                          f"of {cfg.ridge}")
    return rc


def scale_fixture(cfg: PipelineConfig, root: Path) -> ScaleFixture:
    b = cfg.barra
    return ScaleFixture(root, b.barra_profile, cfg.days, b.datasets, b.alphas_per_dataset, cfg.scenario)


def book_of(cfg: PipelineConfig) -> Book | None:
    if cfg.barra is None:
        return None
    return Book(scale_fixture(cfg, fixture_root(cfg)), cfg.barra.path, _policy(cfg), cfg.read_mode)


def build_fixture(cfg: PipelineConfig) -> Path:
    """Generate (or reuse when complete) the chain fixture; Barra + Ridge parts are merged into one root."""
    root = fixture_root(cfg)
    if cfg.ridge is None:
        return build_scale(scale_fixture(cfg, root))
    rc = _ridge_cfg(cfg)
    if complete(root) and (cfg.barra is None or (root / FAMILIES).is_dir()):
        return root
    parts = cfg.work_dir / "fixtures" / PARTS
    ridge_part = parts / f"{fixture_name(cfg)}-ridge"
    if not complete(ridge_part):
        clear(ridge_part)
        subprocess.run([sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "ridge", "--profile",
                        rc.profile.profile, "--scenario", cfg.scenario, "--out", str(ridge_part)],
                       cwd=ROOT, check=True, capture_output=True)
        mark(ridge_part)
    if cfg.barra is None:
        clear(root)
        shutil.copytree(ridge_part, root, symlinks=True)
        mark(root)
        return root
    barra_part = build_scale(scale_fixture(cfg, parts / f"{fixture_name(cfg)}-barra"))
    return merge(root, barra_part, ridge_part, scale_fixture(cfg, root))


def merge(root: Path, barra_part: Path, ridge_part: Path, fx: ScaleFixture) -> Path:
    """One catalog root: dataset folders linked from both parts, one manifest, the ridge calendar."""
    if json.loads((barra_part / "calendar.json").read_text())["sessions"] != \
            json.loads((ridge_part / "calendar.json").read_text())["sessions"]:
        raise ConfigError(f"calendars of {barra_part.name} and {ridge_part.name} differ")
    fresh(root)
    lines = []
    for part in (barra_part, ridge_part):
        for top in sorted(p for p in part.iterdir() if p.is_dir() and p.name != FAMILIES):
            (root / top.name).symlink_to(top.resolve(), target_is_directory=True)
        lines.append((part / "partitions.jsonl").read_text())
    (root / "partitions.jsonl").write_text("".join(lines))
    shutil.copy(ridge_part / "calendar.json", root / "calendar.json")
    write_families(root, fx)
    (root / "run_manifest.json").write_text(json.dumps({
        "status": "complete", "case": "chain", "parts": [barra_part.name, ridge_part.name],
        "actual_data_kind": "synthetic"}, indent=1))
    return root


def _book_specs(book, registry):
    from .operators.barra.operator import BarraRunner
    from .book import book_specs
    return book_specs(book, registry, BarraRunner(path=book.path, policy=book.policy))


def lab_of(cfg: PipelineConfig):
    """RidgeLab over the chain fixture; the Barra book joins its DAG as extra L1 groups."""
    from .models.ridge.lab import RidgeLab
    rc = _ridge_cfg(cfg)
    root = fixture_root(cfg)
    profile = rc.profile
    if cfg.barra is not None:
        profile = replace(profile, inputs=replace(profile.inputs, registry=root / FAMILIES))
    return RidgeLab(root, store_root(cfg), profile, rc.series, read_mode=cfg.read_mode,
                    extra_l1=partial(_book_specs, book_of(cfg)) if cfg.barra else None)


def use_days(cfg: PipelineConfig) -> list[date]:
    return Calendar.from_json(fixture_root(cfg) / "calendar.json").sessions[1:cfg.days + 1]


def status_counts(cfg: PipelineConfig) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in OutputStore(store_root(cfg) / "alpha").receipts():
        key = f"{r.output_group.split('_')[0]}:{r.status.value}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _cluster(workers: int):
    from distributed import Client, LocalCluster
    from .utils.environment import blas_env
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True, dashboard_address=None,
                           env=blas_env(1), silence_logs=40)
    return cluster, Client(cluster)


@fallback_logging.operation()
def run(cfg: PipelineConfig) -> dict:
    """Every use_day of the fixture in run.mode; returns status counts and wall time."""
    build_fixture(cfg)
    t0 = time.perf_counter()
    days = use_days(cfg)
    if cfg.ridge is not None:
        from .lifecycle import run_full, run_incremental, run_sharded
        lab = lab_of(cfg)
        if cfg.run.mode == "full":
            run_full(lab, days, block_days=cfg.run.block_days)
        elif cfg.run.mode == "incremental":
            run_incremental(lab, days)
        else:
            run_sharded(lab, days, workers=cfg.run.workers, shard_days=cfg.run.shard_days, seed=cfg.run.seed,
                        scheduler=cfg.run.scheduler, block_days=cfg.run.block_days)
    else:
        book, store = book_of(cfg), store_root(cfg) / "alpha"
        if cfg.run.mode == "full":
            book_backfill(book, store, days, block_days=cfg.run.block_days)
        elif cfg.run.mode == "incremental":
            for d in days:
                daily_update(book, store, d)
        else:
            _book_sharded(cfg, book, store, days, topology="cold_shards")
    return {"command": "pipeline", "mode": cfg.run.mode, "fixture": fixture_name(cfg), "store": str(store_root(cfg)),
            "use_days": len(days), "elapsed_ms": (time.perf_counter() - t0) * 1e3, "status_counts": status_counts(cfg)}


def _book_sharded(cfg, book, store, days, *, topology: str = "contiguous") -> dict:
    cluster, client = _cluster(cfg.run.workers)
    try:
        return book_backfill(book, store, days, client=client, shard_days=cfg.run.shard_days,
                             block_days=cfg.run.block_days, topology=topology, workers=cfg.run.workers)
    finally:
        client.close()
        cluster.close()


@fallback_logging.operation()
def daily(cfg: PipelineConfig, day: date) -> dict:
    """Single-day incremental update in this process: L1 groups, fit decision, L2/L3 of `day`."""
    build_fixture(cfg)
    if day not in use_days(cfg):
        raise ConfigError(f"{cfg.source}: --date {day} is not a use_day of fixture {fixture_name(cfg)}")
    t0 = time.perf_counter()
    if cfg.ridge is None:
        out = daily_update(book_of(cfg), store_root(cfg) / "alpha", day)
    else:
        from .lifecycle.execution import l1_groups, run_upper
        from .utils.execution import run_groups
        lab = lab_of(cfg)
        eng = lab.engine()
        run_groups(eng, l1_groups(eng), day, read_mode=cfg.read_mode)
        for s in lab.series:
            lab.fit_day(eng, s, day)
        receipts = run_upper(eng, day)
        out = {"stages": eng.watch.snapshot(), "statuses": {k: r.status.value for k, r in receipts.items()}}
    statuses = out["statuses"]
    return {"command": "daily", "date": day.isoformat(), "fixture": fixture_name(cfg), "pid": os.getpid(),
            "wall_ms": (time.perf_counter() - t0) * 1e3, "stages_ms": {k: round(v, 3) for k, v in out["stages"].items()},
            "peak_rss_mb": round(peak_rss_mb(), 1), "current_rss_mb": round(current_rss_mb(), 1),
            "status_counts": {s.value: sum(v == s.value for v in statuses.values()) for s in Status
                              if any(v == s.value for v in statuses.values())}}


def backfill(cfg: PipelineConfig, start: date | None, end: date | None) -> dict:
    """Date range [start, end] (default: every use_day) in P contiguous date ranges (default) or cold shards."""
    build_fixture(cfg)
    days = [d for d in use_days(cfg) if (start is None or d >= start) and (end is None or d <= end)]
    if not days:
        raise ConfigError(f"{cfg.source}: no use_day of {fixture_name(cfg)} in [{start}, {end}]")
    t0 = time.perf_counter()
    topo = cfg.run.topology
    if cfg.ridge is not None:
        from .lifecycle import run_backfill
        lc_topo = "contiguous" if topo == "contiguous" else "shuffled"
        run_backfill(lab_of(cfg), days, workers=cfg.run.workers, topology=lc_topo, shard_days=cfg.run.shard_days,
                     seed=cfg.run.seed, scheduler=cfg.run.scheduler, block_days=cfg.run.block_days)
    else:
        book_topo = "contiguous" if topo == "contiguous" else "cold_shards"
        _book_sharded(cfg, book_of(cfg), store_root(cfg) / "alpha", days, topology=book_topo)
    return {"command": "backfill", "topology": topo, "first": days[0].isoformat(), "last": days[-1].isoformat(),
            "use_days": len(days), "workers": cfg.run.workers, "shard_days": cfg.run.shard_days,
            "elapsed_ms": (time.perf_counter() - t0) * 1e3, "status_counts": status_counts(cfg)}
