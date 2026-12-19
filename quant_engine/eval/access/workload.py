"""Issue #5 realistic rolling-window & multi-output workload benchmark harness (TC-B1..B5).

Runs against the real Layer 0 Engine, DataAccess, Planner, and OutputStore without altering
Layer 0/1/2 code. Produces workload_metrics.csv and workload_summary.json under work_dir.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
from scipy.stats import rankdata

from ...access.context import DataAccess
from ...access.family import FamilyRegistry
from ...catalog import Catalog
from ...planner import Dag, Planner
from ...records import Status
from ...runtime import Engine, partition_blocks
from ...storage import OutputStore
from ...temporal import Calendar
from ...utils.config import ConfigError, list_of, path_of, read_yaml, take, typed
from ...utils.environment import blas_env, cluster_aggregate_rss_mb, current_rss_mb, environment, peak_rss_mb
from ...utils.execution import contiguous_ranges, release_engine
from .workload_alphas import BASE_OUTPUTS, make_multi_alpha, make_single_alphas
from .workload_fixture import D4_EVENTS, FixtureSpec, build_workload_fixture

VALID_CASES = ("TC-B1", "TC-B2", "TC-B3", "TC-B4", "TC-B5")
CSV_COLUMNS = (
    "case_id", "variant", "topology", "alphas", "outputs_per_alpha", "total_outputs",
    "use_days", "backdays", "tickers", "workers", "shards",
    "total_wall_ms", "median_day_ms", "p95_day_ms",
    "read_ms", "layout_map_ms", "gather_ms", "align_ms", "kernel_ms", "frame_ms", "write_commit_ms", "other_ms",
    "opens", "ideal_opens", "halo_ratio", "bytes_read_mb",
    "output_files", "output_bytes",
    "driver_peak_rss_mb", "worker_peak_rss_mb", "aggregate_rss_mb",
    "raw_hits", "raw_misses", "raw_evictions", "raw_rebuilds",
    "map_hits", "map_builds", "map_evictions", "block_hits", "block_builds",
    "fresh_group_days", "quarantined_group_days", "fallback_group_days", "unavailable_group_days",
    "max_abs_diff", "min_rank_ic", "mean_rank_ic", "parity_ok", "notes",
)


@dataclass(frozen=True)
class WorkloadConfig:
    """Validated YAML configuration for a TC-B1..B5 realistic workload benchmark run."""
    source: str
    profile: str
    work_dir: Path
    fixture: FixtureSpec
    cases: tuple[str, ...]
    b2_alpha_counts: tuple[int, ...]
    raw_budget_mb: float
    map_budget_mb: float
    block_budget_mb: float
    b4_raw_budget_mb: float
    b4_parity_days: int
    dask_workers: int
    cold_shard_days: int
    block_days: int | None
    threads: int


def parse_config(raw: dict, src: str = "<dict>") -> WorkloadConfig:
    """Validate a YAML mapping into a WorkloadConfig; names the file and dotted field on error."""
    take(raw, ("case", "profile", "work_dir", "fixture", "cases", "b2_alpha_counts", "access", "b4", "dask"),
         "", src, optional=("threads", "block_days"))
    typed(raw["case"], str, "case", src, choices=("access_workload",))
    profile = typed(raw["profile"], str, "profile", src)
    work_dir = path_of(raw["work_dir"], "work_dir", src)

    fx = take(raw["fixture"], ("tickers", "days", "backdays", "seed", "start"), "fixture.", src,
              optional=("instrument_mapping", "events_per_day_min", "events_per_day_max",
                        "late_row_rate", "d2_zero_vol_days"))
    tickers = typed(fx["tickers"], int, "fixture.tickers", src, low=20)
    days = typed(fx["days"], int, "fixture.days", src, low=5)
    backdays = typed(fx["backdays"], int, "fixture.backdays", src, low=2)
    seed = typed(fx["seed"], int, "fixture.seed", src, low=0)
    start = typed(fx["start"], str, "fixture.start", src)
    try:
        date.fromisoformat(start)
    except ValueError as exc:
        raise ConfigError(f"{src}: 'fixture.start' must be an ISO date, got {start!r}") from exc
    mapping = typed(fx.get("instrument_mapping", "identity"), str, "fixture.instrument_mapping", src,
                    choices=("identity", "symbol_master"))
    ev_min = typed(fx.get("events_per_day_min", 150), int, "fixture.events_per_day_min", src, low=1)
    ev_max = typed(fx.get("events_per_day_max", 300), int, "fixture.events_per_day_max", src, low=ev_min)
    late_rate = typed(fx.get("late_row_rate", 0.035), float, "fixture.late_row_rate", src, low=0.0)
    if late_rate >= 1.0:
        raise ConfigError(f"{src}: 'fixture.late_row_rate' must be < 1.0, got {late_rate!r}")
    zero_days = typed(fx.get("d2_zero_vol_days", 3), int, "fixture.d2_zero_vol_days", src, low=1)

    cases = list_of(raw["cases"], str, "cases", src, choices=VALID_CASES)
    b2_counts = list_of(raw["b2_alpha_counts"], int, "b2_alpha_counts", src, low=1)

    acc = take(raw["access"], ("raw_budget_mb", "map_budget_mb", "block_budget_mb"), "access.", src)
    raw_mb = typed(acc["raw_budget_mb"], float, "access.raw_budget_mb", src, low=1.0)
    map_mb = typed(acc["map_budget_mb"], float, "access.map_budget_mb", src, low=1.0)
    blk_mb = typed(acc["block_budget_mb"], float, "access.block_budget_mb", src, low=1.0)

    b4 = take(raw["b4"], ("raw_budget_mb", "parity_days"), "b4.", src)
    b4_raw_mb = typed(b4["raw_budget_mb"], float, "b4.raw_budget_mb", src, low=0.5)
    b4_parity_days = typed(b4["parity_days"], int, "b4.parity_days", src, low=2)

    dk = take(raw["dask"], ("workers", "cold_shard_days"), "dask.", src)
    workers = typed(dk["workers"], int, "dask.workers", src, low=1)
    cold_shard_days = typed(dk["cold_shard_days"], int, "dask.cold_shard_days", src, low=1)

    threads = typed(raw.get("threads", 1), int, "threads", src, low=1)
    block_days = raw.get("block_days")
    if block_days is not None:
        block_days = typed(block_days, int, "block_days", src, low=1)

    spec = FixtureSpec(tickers=tickers, days=days, backdays=backdays, seed=seed, start=start,
                       instrument_mapping=mapping, events_per_day_min=ev_min, events_per_day_max=ev_max,
                       late_row_rate=late_rate, d2_zero_vol_days=zero_days)
    return WorkloadConfig(src, profile, work_dir, spec, cases, b2_counts, raw_mb, map_mb, blk_mb,
                          b4_raw_mb, b4_parity_days, workers, cold_shard_days, block_days, threads)


def load_config(path: Path | str) -> WorkloadConfig:
    """Load and validate a workload YAML file."""
    raw, _ = read_yaml(path)
    return parse_config(raw, str(path))


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _use_days(calendar: Calendar, spec: FixtureSpec) -> list[date]:
    start = spec.backdays + 1
    return list(calendar.sessions[start:start + spec.days])


def _ideal_opens(fixture_root: Path, alphas, use_days: Sequence[date]) -> int:
    """Distinct physical partitions required across the full use_day span (ideal single-pass opens)."""
    reg = FamilyRegistry.load(fixture_root / "families")
    cat = Catalog(fixture_root, reg)
    cal = Calendar.from_json(fixture_root / "calendar.json")
    specs = tuple(a.spec(reg) for a in alphas)
    planner = Planner(cat, cal, Dag(specs))
    seen: set[str] = set()
    for d in use_days:
        for sp in specs:
            plan = planner.resolve_one(sp.name, d)
            if plan.status == Status.FRESH:
                for need in plan.needs:
                    for ref in need.chosen:
                        seen.add(ref.snapshot_id)
    return len(seen)


def _stage_split(watch_delta: dict[str, float], acc_delta: dict[str, float], wall_ms: float) -> dict[str, float]:
    """Decompose exclusive wall time into canonical workload stages without double-counting."""
    read_ms = float(watch_delta.get("read", 0.0))
    layout_ms = float(acc_delta.get("layout_ms", 0.0))
    map_ms = float(acc_delta.get("map_ms", 0.0))
    layout_map_ms = layout_ms + map_ms
    raw_gather_ms = float(acc_delta.get("gather_ms", 0.0))
    align_ms = float(acc_delta.get("align_ms", 0.0))
    watch_kernel_ms = float(watch_delta.get("kernel", 0.0))
    # DataAccess.gather_ms wraps _read_daily/_read_sparse (which include map_ms and any uncached scan_ms).
    in_kernel_gather = min(watch_kernel_ms, raw_gather_ms)
    gather_ms = max(0.0, in_kernel_gather - map_ms)
    kernel_ms = max(0.0, watch_kernel_ms - min(watch_kernel_ms, in_kernel_gather + align_ms))
    frame_ms = float(watch_delta.get("frame", 0.0))
    write_commit_ms = sum(float(watch_delta.get(k, 0.0)) for k in ("write", "verify", "commit", "fsync", "receipt_index"))
    accounted = read_ms + layout_map_ms + gather_ms + align_ms + kernel_ms + frame_ms + write_commit_ms
    other_ms = max(0.0, wall_ms - accounted)
    return {
        "read_ms": read_ms, "layout_map_ms": layout_map_ms, "gather_ms": gather_ms,
        "align_ms": align_ms, "kernel_ms": kernel_ms, "frame_ms": frame_ms,
        "write_commit_ms": write_commit_ms, "other_ms": other_ms,
    }


def _access_delta(after: dict, before: dict) -> dict:
    return {k: after[k] - before[k] for k in after if isinstance(after[k], (int, float))}


def _store_disk_stats(store_root: Path) -> tuple[int, int]:
    """Count committed Parquet files and bytes written under store_root."""
    files = list(store_root.rglob("*.parquet"))
    return len(files), sum(p.stat().st_size for p in files)


def _open_engine(fixture_root: Path, store_root: Path, alphas, *,
                 raw_budget_mb: float, map_budget_mb: float, block_budget_mb: float) -> Engine:
    reg = FamilyRegistry.load(fixture_root / "families")
    cat = Catalog(fixture_root, reg)
    cal = Calendar.from_json(fixture_root / "calendar.json")
    specs = tuple(a.spec(reg) for a in alphas)
    access = DataAccess(cat, cal, registry=reg, raw_budget_mb=raw_budget_mb,
                        map_budget_mb=map_budget_mb, block_budget_mb=block_budget_mb)
    return Engine(cat, cal, Dag(specs), OutputStore(store_root), access=access)


def _run_span(fixture_root: Path, store_root: Path, alphas, days: Sequence[date], *,
              raw_budget_mb: float, map_budget_mb: float, block_budget_mb: float,
              block_days: int | None, preload_blocks: bool = True) -> dict:
    """Run one Engine over `days` in blocks, collecting per-day stage splits and ring/IO counters."""
    t_total = time.perf_counter()
    eng = _open_engine(fixture_root, store_root, alphas, raw_budget_mb=raw_budget_mb,
                       map_budget_mb=map_budget_mb, block_budget_mb=block_budget_mb)
    names = [a.meta.name for a in alphas]
    day_walls: list[float] = []
    day_stages: list[dict[str, float]] = []
    status_counts = {s.value: 0 for s in Status}

    try:
        for blk in partition_blocks(days, block_days):
            if preload_blocks and len(blk) > 1:
                eng.prepare_block(blk, names)
            try:
                for d in blk:
                    w0 = eng.watch.snapshot()
                    a0 = eng.data_access().snapshot_stats()
                    t0 = time.perf_counter()
                    eng.prepare_day(d)
                    staged_names, staged_items = [], []
                    try:
                        for g in names:
                            existing, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                            if existing is not None:
                                status_counts[existing.status.value] += 1
                            elif staged is not None:
                                staged_names.append(g)
                                staged_items.append(staged)
                        if staged_items:
                            for rec in eng.store.commit_batch(staged_items):
                                status_counts[rec.status.value] += 1
                    finally:
                        eng.release_day(d)
                    d_wall = (time.perf_counter() - t0) * 1e3
                    w_delta = eng.watch.since(w0)
                    a_delta = _access_delta(eng.data_access().snapshot_stats(), a0)
                    day_walls.append(d_wall)
                    day_stages.append(_stage_split(w_delta, a_delta, d_wall))
            finally:
                eng.release_block()

        total_wall_ms = (time.perf_counter() - t_total) * 1e3
        acc_stats = eng.data_access().snapshot_stats()
        watch_all = eng.watch.snapshot()
        total_stages = _stage_split(watch_all, acc_stats, total_wall_ms)
        return {
            "total_wall_ms": total_wall_ms,
            "day_walls_ms": day_walls,
            "day_stages": day_stages,
            "total_stages": total_stages,
            "watch_raw": watch_all,
            "access_stats": acc_stats,
            "status_counts": status_counts,
            "pid": os.getpid(),
            "peak_rss_mb": peak_rss_mb(),
            "current_rss_mb": current_rss_mb(),
        }
    finally:
        release_engine(eng)


def _dask_worker_span(fixture_root: str, store_root: str, kind: str, backdays: int, day_isos: list[str],
                      raw_budget_mb: float, map_budget_mb: float, block_budget_mb: float,
                      block_days: int | None) -> dict:
    """Dask task running one Engine over a shard/range of use_days."""
    alphas = make_single_alphas(1, backdays, prefix="b1") if kind == "b1" else [
        make_multi_alpha(backdays, name="b3_vec", variant="vec", allow_inf=False)
    ]
    days = [date.fromisoformat(d) for d in day_isos]
    return _run_span(Path(fixture_root), Path(store_root), alphas, days, raw_budget_mb=raw_budget_mb,
                     map_budget_mb=map_budget_mb, block_budget_mb=block_budget_mb,
                     block_days=block_days, preload_blocks=True)


def _spearman_ic(a: np.ndarray, b: np.ndarray) -> float | None:
    """Cross-sectional Spearman rank correlation over finite common values."""
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 3:
        return None
    ra = rankdata(a[ok])
    rb = rankdata(b[ok])
    sa, sb = ra.std(), rb.std()
    if sa == 0.0 or sb == 0.0:
        return 1.0 if np.allclose(a[ok], b[ok], rtol=1e-12, atol=1e-12) else 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def compare_stores_numeric(
    store_a_root: Path, groups_a: Sequence[str],
    store_b_root: Path, groups_b: Sequence[str],
    days: Sequence[date], snapshot: str,
    *, col_pairs: Sequence[tuple[str, str, str, str]] | None = None,
) -> dict:
    """Compare committed outputs across two stores (same or 10x1 vs 1x10 layout): statuses, max_abs_diff, Rank IC."""
    sa, sb = OutputStore(store_a_root), OutputStore(store_b_root)
    status_exact = True
    keys_exact = True
    nan_exact = True
    max_abs = 0.0
    ics: list[float] = []
    fresh_compared = 0
    status_mismatches: list[dict] = []

    if col_pairs is None:
        assert len(groups_a) == len(groups_b)
        for d in days:
            di = d.isoformat()
            for ga, gb in zip(groups_a, groups_b):
                ra, rb = sa.receipt(ga, di, snapshot), sb.receipt(gb, di, snapshot)
                if ra is None or rb is None or ra.status != rb.status:
                    status_exact = False
                    status_mismatches.append({"day": di, "a": ra.status.value if ra else None,
                                              "b": rb.status.value if rb else None})
                    continue
                if ra.status != Status.FRESH:
                    continue
                fa, fb = sa.read(ra), sb.read(rb)
                if not fa["instrument_id"].equals(fb["instrument_id"]):
                    keys_exact = False
                    continue
                out_cols = [c for c in fa.columns if c not in ("use_day", "instrument_id")
                            and not c.endswith(("__filled", "__absent"))]
                for c in out_cols:
                    va, vb = fa[c].to_numpy(), fb[c].to_numpy()
                    if not np.array_equal(np.isnan(va), np.isnan(vb)):
                        nan_exact = False
                    fin = np.isfinite(va) & np.isfinite(vb)
                    if fin.any():
                        diff = float(np.max(np.abs(va[fin] - vb[fin])))
                        if diff > max_abs:
                            max_abs = diff
                    ic = _spearman_ic(va, vb)
                    if ic is not None:
                        ics.append(ic)
                fresh_compared += 1
    else:
        # Cross-layout compare: e.g. 10 single-output groups vs 1 multi-output group
        for d in days:
            di = d.isoformat()
            frames_a: dict[str, pl.DataFrame] = {}
            frames_b: dict[str, pl.DataFrame] = {}
            for ga, ca, gb, cb in col_pairs:
                ra, rb = sa.receipt(ga, di, snapshot), sb.receipt(gb, di, snapshot)
                if ra is None or rb is None or ra.status != rb.status:
                    status_exact = False
                    continue
                if ra.status != Status.FRESH:
                    continue
                if ga not in frames_a:
                    frames_a[ga] = sa.read(ra)
                if gb not in frames_b:
                    frames_b[gb] = sb.read(rb)
                fa, fb = frames_a[ga], frames_b[gb]
                if not fa["instrument_id"].equals(fb["instrument_id"]):
                    keys_exact = False
                    continue
                va, vb = fa[ca].to_numpy(), fb[cb].to_numpy()
                if not np.array_equal(np.isnan(va), np.isnan(vb)):
                    nan_exact = False
                fin = np.isfinite(va) & np.isfinite(vb)
                if fin.any():
                    diff = float(np.max(np.abs(va[fin] - vb[fin])))
                    if diff > max_abs:
                        max_abs = diff
                ic = _spearman_ic(va, vb)
                if ic is not None:
                    ics.append(ic)
                fresh_compared += 1

    min_ic = min(ics) if ics else None
    mean_ic = float(np.mean(ics)) if ics else None
    parity_ok = (status_exact and keys_exact and nan_exact and max_abs <= 1e-10
                 and (min_ic is None or min_ic >= 0.999999))
    return {
        "status_exact": status_exact, "keys_exact": keys_exact, "nan_mask_exact": nan_exact,
        "fresh_compared": fresh_compared, "max_abs_diff": max_abs,
        "min_rank_ic": min_ic, "mean_rank_ic": mean_ic, "parity_ok": parity_ok,
        "status_mismatches": status_mismatches[:10],
    }


def _row_from_run(
    *, case_id: str, variant: str, topology: str, alphas_n: int, outputs_per_alpha: int,
    cfg: WorkloadConfig, workers: int, shards: int, run: dict, ideal_opens: int,
    store_root: Path, parity: dict | None = None, notes: str = "",
) -> dict:
    acc = run["access_stats"]
    walls = run["day_walls_ms"]
    total_stages = run["total_stages"]
    n_days = max(len(walls), cfg.fixture.days, 1)
    per_day_stage = {k: round(float(total_stages.get(k, 0.0)) / n_days, 3)
                     for k in ("read_ms", "layout_map_ms", "gather_ms", "align_ms",
                               "kernel_ms", "frame_ms", "write_commit_ms", "other_ms")}
    out_files, out_bytes = _store_disk_stats(store_root)
    opens = int(acc["opens"])
    st = run["status_counts"]
    return {
        "case_id": case_id, "variant": variant, "topology": topology,
        "alphas": alphas_n, "outputs_per_alpha": outputs_per_alpha,
        "total_outputs": alphas_n * outputs_per_alpha,
        "use_days": cfg.fixture.days, "backdays": cfg.fixture.backdays, "tickers": cfg.fixture.tickers,
        "workers": workers, "shards": shards,
        "total_wall_ms": round(run["total_wall_ms"], 2),
        "median_day_ms": round(float(np.median(walls)), 3) if walls else 0.0,
        "p95_day_ms": round(float(np.percentile(walls, 95)), 3) if walls else 0.0,
        **per_day_stage,
        "opens": opens, "ideal_opens": ideal_opens,
        "halo_ratio": round(opens / max(ideal_opens, 1), 3),
        "bytes_read_mb": round(acc["bytes_read"] / 2**20, 2),
        "output_files": out_files, "output_bytes": out_bytes,
        "driver_peak_rss_mb": round(run.get("driver_peak_rss_mb", run["peak_rss_mb"]), 1),
        "worker_peak_rss_mb": round(run.get("worker_peak_rss_mb", run["peak_rss_mb"]), 1),
        "aggregate_rss_mb": round(run.get("aggregate_rss_mb", run["current_rss_mb"]), 1),
        "raw_hits": int(acc["raw_hits"]), "raw_misses": int(acc["raw_misses"]),
        "raw_evictions": int(acc["raw_evictions"]), "raw_rebuilds": int(acc["raw_rebuilds"]),
        "map_hits": int(acc["map_hits"]), "map_builds": int(acc["map_builds"]),
        "map_evictions": int(acc["map_evictions"]),
        "block_hits": int(acc["block_hits"]), "block_builds": int(acc["block_builds"]),
        "fresh_group_days": int(st.get("FRESH", 0)),
        "quarantined_group_days": int(st.get("QUARANTINED", 0)),
        "fallback_group_days": int(st.get("FALLBACK", 0)),
        "unavailable_group_days": int(st.get("UNAVAILABLE", 0)),
        "max_abs_diff": "" if parity is None else f"{parity['max_abs_diff']:.3e}",
        "min_rank_ic": "" if parity is None or parity["min_rank_ic"] is None else round(parity["min_rank_ic"], 6),
        "mean_rank_ic": "" if parity is None or parity["mean_rank_ic"] is None else round(parity["mean_rank_ic"], 6),
        "parity_ok": "" if parity is None else parity["parity_ok"],
        "notes": notes,
    }


def _merge_dask_results(parts: list[dict], wall_ms: float, driver_peak: float, agg_rss: float) -> dict:
    """Aggregate per-shard worker metrics into one summary dict."""
    acc_sum: dict[str, float] = {}
    stage_sum: dict[str, float] = {}
    status_sum = {s.value: 0 for s in Status}
    day_walls: list[float] = []
    day_stages: list[dict[str, float]] = []
    worker_peaks: dict[int, float] = {}
    for p in parts:
        day_walls.extend(p["day_walls_ms"])
        day_stages.extend(p["day_stages"])
        worker_peaks[p["pid"]] = max(worker_peaks.get(p["pid"], 0.0), p["peak_rss_mb"])
        for k, v in p["total_stages"].items():
            stage_sum[k] = stage_sum.get(k, 0.0) + float(v)
        for k, v in p["access_stats"].items():
            if isinstance(v, (int, float)):
                acc_sum[k] = acc_sum.get(k, 0) + v
        for k, v in p["status_counts"].items():
            status_sum[k] = status_sum.get(k, 0) + v
    return {
        "total_wall_ms": wall_ms,
        "day_walls_ms": day_walls,
        "day_stages": day_stages,
        "total_stages": stage_sum,
        "access_stats": acc_sum,
        "status_counts": status_sum,
        "peak_rss_mb": driver_peak,
        "driver_peak_rss_mb": driver_peak,
        "worker_peak_rss_mb": max(worker_peaks.values()) if worker_peaks else driver_peak,
        "aggregate_rss_mb": agg_rss,
        "current_rss_mb": agg_rss,
    }


def _verify_b4_pit_checks(fixture_root: Path, store_root: Path, group_name: str, manifest: dict) -> dict:
    """Verify mid-month D4 revision PIT boundary and late known_at row exclusion/inclusion."""
    reg = FamilyRegistry.load(fixture_root / "families")
    cat = Catalog(fixture_root, reg)
    cal = Calendar.from_json(fixture_root / "calendar.json")
    store = OutputStore(store_root)
    snap = fixture_root.name

    # 1) Mid-month D4 revision boundary check against committed receipts
    rev_checks = []
    for rev in manifest.get("d4_revisions", [])[:3]:
        before_rec = store.receipt(group_name, rev["before_use_day"], snap)
        after_rec = store.receipt(group_name, rev["first_visible_use_day"], snap)
        before_snaps = set(before_rec.source_snapshots) if before_rec else set()
        after_snaps = set(after_rec.source_snapshots) if after_rec else set()
        ok = (rev["snapshot_r0"] in before_snaps and rev["snapshot_r1"] not in before_snaps
              and rev["snapshot_r1"] in after_snaps and rev["snapshot_r0"] not in after_snaps)
        rev_checks.append({
            "orig_day": rev["orig_day"], "before_use_day": rev["before_use_day"],
            "first_visible_use_day": rev["first_visible_use_day"], "pit_ok": ok,
        })

    # 2) Late known_at > cutoff row filtering check via DataAccess.layout
    late_checks = []
    access = DataAccess(cat, cal, registry=reg)
    fam = reg[D4_EVENTS]
    for item in manifest.get("d4_late_sample_days", [])[:3]:
        fday = date.fromisoformat(item["file_day"])
        blocked_d = date.fromisoformat(item["blocked_use_day"])
        visible_d = date.fromisoformat(item["visible_use_day"])
        ref_b, _ = cat.resolve(D4_EVENTS, fday, cal.cutoff(blocked_d))
        ref_v, _ = cat.resolve(D4_EVENTS, fday, cal.cutoff(visible_d))
        lay_b = access.layout(fam, ref_b, cal.cutoff(blocked_d))
        lay_v = access.layout(fam, ref_v, cal.cutoff(visible_d))
        ok = (lay_b.late == item["late_count"] and lay_v.late == 0
              and lay_v.ids.size == lay_b.ids.size + item["late_count"])
        late_checks.append({
            "file_day": item["file_day"], "blocked_use_day": item["blocked_use_day"],
            "visible_use_day": item["visible_use_day"],
            "late_excluded_before": lay_b.late, "late_excluded_after": lay_v.late, "pit_ok": ok,
        })

    # 3) +/-inf zero-volume day behavior check (Before M4: whole-group QUARANTINED)
    inf_days = []
    for item in manifest.get("d2_zero_vol_days", []):
        rec = store.receipt(group_name, item["use_day"], snap)
        inf_days.append({
            "use_day": item["use_day"], "zero_vol_rows": item["count"],
            "status": rec.status.value if rec else None,
            "inf_values": (rec.diagnostics.get("evidence", {}).get("inf_values") if rec else None),
        })

    return {
        "d4_revision_checks": rev_checks,
        "d4_revision_pit_ok": bool(rev_checks) and all(c["pit_ok"] for c in rev_checks),
        "d4_late_known_at_checks": late_checks,
        "d4_late_known_at_pit_ok": bool(late_checks) and all(c["pit_ok"] for c in late_checks),
        "d2_zero_vol_inf_days": inf_days,
        "inf_group_quarantined": bool(inf_days) and all(d["status"] == "QUARANTINED" for d in inf_days),
    }


def _select_b4_parity_days(use_days: list[date], manifest: dict, limit: int) -> list[date]:
    """Select a contiguous slice of `limit` use_days covering a D4 revision and a zero-vol inf day when possible."""
    if limit >= len(use_days):
        return list(use_days)
    anchors = []
    for item in manifest.get("d2_zero_vol_days", []):
        d = date.fromisoformat(item["use_day"])
        if d in use_days:
            anchors.append(use_days.index(d))
    for item in manifest.get("d4_revisions", []):
        d = date.fromisoformat(item["first_visible_use_day"])
        if d in use_days:
            anchors.append(use_days.index(d))
    if not anchors:
        return use_days[:limit]
    center = anchors[0]
    lo = max(0, min(center - limit // 2, len(use_days) - limit))
    return use_days[lo:lo + limit]


def _run_dask_topology(
    *, fixture_root: Path, store_root: Path, kind: str, cfg: WorkloadConfig,
    use_days: list[date], topology: str, client,
) -> tuple[dict, int]:
    """Execute TC-B5 Dask topology (cold small shards or contiguous date ranges)."""
    shutil.rmtree(store_root, ignore_errors=True)
    isos = [d.isoformat() for d in use_days]
    if topology == "dask_cold_shards":
        step = cfg.cold_shard_days
        slices = [isos[i:i + step] for i in range(0, len(isos), step)]
    elif topology == "dask_contiguous_ranges":
        slices = [list(r) for r in contiguous_ranges(isos, cfg.dask_workers)]
    else:
        raise ValueError(f"unknown topology {topology}")

    t0 = time.perf_counter()
    futures = [
        client.submit(_dask_worker_span, str(fixture_root), str(store_root), kind, cfg.fixture.backdays, sl,
                      cfg.raw_budget_mb, cfg.map_budget_mb, cfg.block_budget_mb, cfg.block_days, pure=False)
        for sl in slices
    ]
    parts = client.gather(futures)
    wall_ms = (time.perf_counter() - t0) * 1e3
    agg_rss = cluster_aggregate_rss_mb(client)
    merged = _merge_dask_results(parts, wall_ms, peak_rss_mb(), agg_rss)
    return merged, len(slices)


def run_workload(cfg: WorkloadConfig) -> dict:
    """Execute configured TC-B1..B5 benchmark cases and write CSV + JSON outputs under work_dir."""
    t_suite = time.perf_counter()
    for k, v in blas_env(cfg.threads).items():
        os.environ[k] = v

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    fx = cfg.fixture
    fixture_root = cfg.work_dir / f"fixture_n{fx.tickers}_d{fx.days}_w{fx.backdays}"
    _log(f"[workload] building/reusing fixture at {fixture_root} ...")
    manifest = build_workload_fixture(fixture_root, fx)
    cal = Calendar.from_json(fixture_root / "calendar.json")
    use_days = _use_days(cal, fx)
    snap = fixture_root.name

    # Compute ideal single-pass opens once (all 5 datasets share the same physical partition set)
    b1_alphas = make_single_alphas(1, fx.backdays, prefix="b1")
    ideal_opens = _ideal_opens(fixture_root, b1_alphas, use_days)
    _log(f"[workload] fixture ready ({manifest['parquet_files']} files, "
         f"{manifest['parquet_bytes'] / 2**20:.1f} MB, ideal_opens={ideal_opens})")

    rows: list[dict] = []
    details: dict[str, dict] = {}
    stores: dict[str, Path] = {}
    single_runs: dict[str, dict] = {}
    all_checks_ok = True

    def clean_store(tag: str) -> Path:
        p = cfg.work_dir / f"store_{tag}"
        shutil.rmtree(p, ignore_errors=True)
        stores[tag] = p
        return p

    # ------------------------------------------------------------------ TC-B1
    if "TC-B1" in cfg.cases or "TC-B5" in cfg.cases:
        _log("[workload] running TC-B1 (1 alpha x 1 output, single_process)...")
        s_b1 = clean_store("tc_b1")
        r_b1 = _run_span(fixture_root, s_b1, b1_alphas, use_days, raw_budget_mb=cfg.raw_budget_mb,
                         map_budget_mb=cfg.map_budget_mb, block_budget_mb=cfg.block_budget_mb,
                         block_days=cfg.block_days)
        single_runs["b1"] = r_b1
        if "TC-B1" in cfg.cases:
            row = _row_from_run(case_id="TC-B1", variant="1x1", topology="single_process",
                                alphas_n=1, outputs_per_alpha=1, cfg=cfg, workers=1, shards=1,
                                run=r_b1, ideal_opens=ideal_opens, store_root=s_b1)
            rows.append(row)
            details["TC-B1"] = row
            if row["fresh_group_days"] != fx.days:
                all_checks_ok = False
            _log(f"[workload] TC-B1 done: {row['total_wall_ms']:.0f} ms total, "
                 f"{row['median_day_ms']:.1f} ms/day, opens={row['opens']} (halo={row['halo_ratio']}x)")

    # ------------------------------------------------------------------ TC-B2
    b2_10_store: Path | None = None
    b2_10_names: list[str] = []
    if "TC-B2" in cfg.cases:
        details["TC-B2"] = {}
        for count in cfg.b2_alpha_counts:
            _log(f"[workload] running TC-B2 ({count} independent alphas x 1 output)...")
            alphas_b2 = make_single_alphas(count, fx.backdays, prefix=f"b2_{count}")
            s_b2 = clean_store(f"tc_b2_{count}")
            r_b2 = _run_span(fixture_root, s_b2, alphas_b2, use_days, raw_budget_mb=cfg.raw_budget_mb,
                             map_budget_mb=cfg.map_budget_mb, block_budget_mb=cfg.block_budget_mb,
                             block_days=cfg.block_days)
            row = _row_from_run(case_id="TC-B2", variant=f"{count}x1", topology="single_process",
                                alphas_n=count, outputs_per_alpha=1, cfg=cfg, workers=1, shards=1,
                                run=r_b2, ideal_opens=ideal_opens, store_root=s_b2)
            rows.append(row)
            details["TC-B2"][f"{count}x1"] = row
            if count == 10:
                b2_10_store = s_b2
                b2_10_names = [a.meta.name for a in alphas_b2]
            if row["fresh_group_days"] != count * fx.days:
                all_checks_ok = False
            _log(f"[workload] TC-B2 {count}x1 done: {row['total_wall_ms']:.0f} ms total, "
                 f"{row['median_day_ms']:.1f} ms/day, files={row['output_files']}")

    # ------------------------------------------------------------------ TC-B3
    if "TC-B3" in cfg.cases or "TC-B5" in cfg.cases:
        details["TC-B3"] = {}
        variants = ("loop", "vec") if "TC-B3" in cfg.cases else ("vec",)
        b3_stores: dict[str, Path] = {}
        for variant in variants:
            _log(f"[workload] running TC-B3 (1 alpha x 10 outputs, {variant})...")
            alpha_b3 = make_multi_alpha(fx.backdays, name=f"b3_{variant}", variant=variant, allow_inf=False)
            s_b3 = clean_store(f"tc_b3_{variant}")
            r_b3 = _run_span(fixture_root, s_b3, [alpha_b3], use_days, raw_budget_mb=cfg.raw_budget_mb,
                             map_budget_mb=cfg.map_budget_mb, block_budget_mb=cfg.block_budget_mb,
                             block_days=cfg.block_days)
            b3_stores[variant] = s_b3
            if variant == "vec":
                single_runs["b3"] = r_b3
            if "TC-B3" in cfg.cases:
                parity = None
                notes = ""
                if b2_10_store is not None and len(b2_10_names) == 10:
                    pairs = [(b2_10_names[j], f"sig_{j:02d}", f"b3_{variant}", BASE_OUTPUTS[j]) for j in range(10)]
                    parity = compare_stores_numeric(b2_10_store, b2_10_names, s_b3, [f"b3_{variant}"],
                                                    use_days, snap, col_pairs=pairs)
                    notes = f"vs_TC-B2_10x1"
                    if not parity["parity_ok"]:
                        all_checks_ok = False
                elif variant == "vec" and "loop" in b3_stores:
                    parity = compare_stores_numeric(b3_stores["loop"], ["b3_loop"], s_b3, ["b3_vec"],
                                                    use_days, snap)
                    notes = "vs_TC-B3_loop"
                    if not parity["parity_ok"]:
                        all_checks_ok = False
                row = _row_from_run(case_id="TC-B3", variant=f"1x10_{variant}", topology="single_process",
                                    alphas_n=1, outputs_per_alpha=10, cfg=cfg, workers=1, shards=1,
                                    run=r_b3, ideal_opens=ideal_opens, store_root=s_b3, parity=parity, notes=notes)
                rows.append(row)
                details["TC-B3"][f"1x10_{variant}"] = {**row, "parity_detail": parity}
                if row["fresh_group_days"] != fx.days:
                    all_checks_ok = False
                _log(f"[workload] TC-B3 {variant} done: {row['total_wall_ms']:.0f} ms total, "
                     f"{row['median_day_ms']:.1f} ms/day, files={row['output_files']}, parity_ok={row['parity_ok']}")
        if "TC-B3" in cfg.cases and "loop" in b3_stores and "vec" in b3_stores:
            loop_vs_vec = compare_stores_numeric(b3_stores["loop"], ["b3_loop"], b3_stores["vec"], ["b3_vec"],
                                                 use_days, snap)
            details["TC-B3"]["loop_vs_vec_parity"] = loop_vs_vec
            if not loop_vs_vec["parity_ok"]:
                all_checks_ok = False

    # ------------------------------------------------------------------ TC-B4
    if "TC-B4" in cfg.cases:
        _log(f"[workload] running TC-B4 (edge-case stress: D4 rev, late known_at, +/-inf, "
             f"raw_budget={cfg.b4_raw_budget_mb} MB)...")
        alpha_b4 = make_multi_alpha(fx.backdays, name="b4_stress", variant="vec", allow_inf=True)
        s_b4_full = clean_store("tc_b4_full")
        r_b4_full = _run_span(fixture_root, s_b4_full, [alpha_b4], use_days, raw_budget_mb=cfg.b4_raw_budget_mb,
                              map_budget_mb=cfg.map_budget_mb, block_budget_mb=cfg.block_budget_mb,
                              block_days=cfg.block_days)
        pit_checks = _verify_b4_pit_checks(fixture_root, s_b4_full, "b4_stress", manifest)

        # Daily-incremental parity arm: fresh Engine per day on selected stress slice
        parity_days = _select_b4_parity_days(use_days, manifest, cfg.b4_parity_days)
        s_b4_inc = clean_store("tc_b4_incremental")
        t_inc = time.perf_counter()
        inc_walls, inc_stages, inc_statuses = [], [], {s.value: 0 for s in Status}
        inc_acc_sum: dict[str, float] = {}
        for d in parity_days:
            r_day = _run_span(fixture_root, s_b4_inc, [alpha_b4], [d], raw_budget_mb=cfg.b4_raw_budget_mb,
                              map_budget_mb=cfg.map_budget_mb, block_budget_mb=cfg.block_budget_mb,
                              block_days=1, preload_blocks=False)
            inc_walls.extend(r_day["day_walls_ms"])
            inc_stages.extend(r_day["day_stages"])
            for k, v in r_day["status_counts"].items():
                inc_statuses[k] += v
            for k, v in r_day["access_stats"].items():
                if isinstance(v, (int, float)):
                    inc_acc_sum[k] = inc_acc_sum.get(k, 0) + v
        b4_parity = compare_stores_numeric(s_b4_full, ["b4_stress"], s_b4_inc, ["b4_stress"], parity_days, snap)
        b4_ok = (pit_checks["d4_revision_pit_ok"] and pit_checks["d4_late_known_at_pit_ok"]
                 and b4_parity["parity_ok"])
        if not b4_ok:
            all_checks_ok = False
        b4_note = (f"raw_budget_mb={cfg.b4_raw_budget_mb}; inf_quarantined={pit_checks['inf_group_quarantined']}; "
                   f"parity_days={len(parity_days)}")
        row_b4 = _row_from_run(case_id="TC-B4", variant="1x10_stress", topology="single_process",
                               alphas_n=1, outputs_per_alpha=10, cfg=cfg, workers=1, shards=1,
                               run=r_b4_full, ideal_opens=ideal_opens, store_root=s_b4_full,
                               parity=b4_parity, notes=b4_note)
        rows.append(row_b4)
        details["TC-B4"] = {
            **row_b4,
            "pit_checks": pit_checks,
            "incremental_parity": b4_parity,
            "incremental_days": [d.isoformat() for d in parity_days],
            "incremental_wall_ms": round((time.perf_counter() - t_inc) * 1e3, 2),
            "incremental_median_day_ms": round(float(np.median(inc_walls)), 3) if inc_walls else 0.0,
        }
        _log(f"[workload] TC-B4 done: {row_b4['total_wall_ms']:.0f} ms, quarantined={row_b4['quarantined_group_days']}, "
             f"raw_evictions={row_b4['raw_evictions']}, rev_pit={pit_checks['d4_revision_pit_ok']}, "
             f"late_pit={pit_checks['d4_late_known_at_pit_ok']}, parity_ok={b4_parity['parity_ok']}")

    # ------------------------------------------------------------------ TC-B5
    if "TC-B5" in cfg.cases:
        from dask.distributed import Client, LocalCluster

        details["TC-B5"] = {}
        _log(f"[workload] starting LocalCluster(workers={cfg.dask_workers}, processes=True) for TC-B5...")
        cluster = LocalCluster(n_workers=cfg.dask_workers, threads_per_worker=1, processes=True,
                               dashboard_address=None, env=blas_env(cfg.threads), silence_logs=40)
        client = Client(cluster)
        client.run(lambda: __import__("quant_engine.eval.access.workload"))
        try:
            for kind, label, out_n, ref_tag, group_name in (
                ("b1", "B1_1x1", 1, "tc_b1", "b1_000"),
                ("b3", "B3_1x10_vec", 10, "tc_b3_vec", "b3_vec"),
            ):
                # Record single-process reference row for TC-B5 table
                ref_run = single_runs[kind]
                ref_row = _row_from_run(case_id="TC-B5", variant=label, topology="single_process",
                                        alphas_n=1, outputs_per_alpha=out_n, cfg=cfg, workers=1, shards=1,
                                        run=ref_run, ideal_opens=ideal_opens, store_root=stores[ref_tag],
                                        notes="baseline_single_process")
                rows.append(ref_row)
                details["TC-B5"][f"{label}:single_process"] = ref_row

                for topo in ("dask_cold_shards", "dask_contiguous_ranges"):
                    _log(f"[workload] running TC-B5 {label} / {topo}...")
                    s_topo = clean_store(f"tc_b5_{kind}_{topo}")
                    merged, n_shards = _run_dask_topology(
                        fixture_root=fixture_root, store_root=s_topo, kind=kind, cfg=cfg,
                        use_days=use_days, topology=topo, client=client,
                    )
                    parity = compare_stores_numeric(stores[ref_tag], [group_name], s_topo, [group_name],
                                                    use_days, snap)
                    if not parity["parity_ok"]:
                        all_checks_ok = False
                    row_t = _row_from_run(case_id="TC-B5", variant=label, topology=topo,
                                          alphas_n=1, outputs_per_alpha=out_n, cfg=cfg,
                                          workers=cfg.dask_workers, shards=n_shards,
                                          run=merged, ideal_opens=ideal_opens, store_root=s_topo,
                                          parity=parity, notes=f"vs_single_process; shards={n_shards}")
                    rows.append(row_t)
                    details["TC-B5"][f"{label}:{topo}"] = {**row_t, "parity_detail": parity}
                    _log(f"[workload] TC-B5 {label}/{topo} done: {row_t['total_wall_ms']:.0f} ms, "
                         f"opens={row_t['opens']} (halo={row_t['halo_ratio']}x), "
                         f"agg_rss={row_t['aggregate_rss_mb']} MB, parity_ok={parity['parity_ok']}")
        finally:
            client.close()
            cluster.close()

    csv_path = cfg.work_dir / "workload_metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "benchmark": "Issue #5 realistic rolling-window & multi-output workload (TC-B1..B5)",
        "profile": cfg.profile,
        "ok": all_checks_ok,
        "suite_wall_s": round(time.perf_counter() - t_suite, 2),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
        "fixture_manifest": manifest,
        "ideal_opens": ideal_opens,
        "metrics_csv": str(csv_path),
        "cases_run": list(cfg.cases),
        "rows": rows,
        "details": details,
    }
    summary_path = cfg.work_dir / "workload_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    return {
        "profile": cfg.profile,
        "ok": all_checks_ok,
        "suite_wall_s": summary["suite_wall_s"],
        "cases_run": list(cfg.cases),
        "rows_count": len(rows),
        "metrics_csv": str(csv_path),
        "summary_json": str(summary_path),
    }
