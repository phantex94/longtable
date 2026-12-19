"""Measured single-day incremental update latency at scale, paired single-process vs Dask, and backfill scaling.

Every timed update starts from a copy of a store holding exactly `history` committed
use_days (copy not timed), so each repetition does the same work. Nothing is estimated:
per-group / per-day fixed costs come from a least-squares fit over measured layouts.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import chain
from .utils.comparison import compare_stores
from .utils.environment import blas_env, environment, peak_rss_mb
from .book import STAGES, backfill as book_backfill, daily_update, update_dask
from .config import DEFAULT_MODE, ROOT, BarraPart, BenchmarkConfig, Layout, PipelineConfig, RunPart

NUMERIC_BUDGET = 1e-8   # Barra weighted / raw forward budget (config/lab.json), relative per column
ROW_FIELDS = ("profile", "layout", "groups", "alphas", "history_days", "day", "mode", "workers", "tasks",
              "read_mode", "repeat", "wall_ms", "per_group_ms", "scheduling_ms", "cluster_start_ms",
              *(f"{s}_ms" for s in STAGES), "other_ms", "fresh", "not_fresh", "commits", "partition_reads", "bytes_read",
              "integrity_checks", "basis_builds", "driver_peak_rss_mb", "child_peak_rss_mb", "worker_peak_rss_mb",
              "aggregate_rss_mb", "threads", "notes")
BACKFILL_FIELDS = ("profile", "layout", "groups", "days", "mode", "workers", "shard_days", "repeat", "wall_ms",
                   "cluster_start_ms", "group_days", "per_group_day_ms", "commits", "fresh", "not_fresh",
                   "driver_peak_rss_mb", "worker_peak_rss_mb", "aggregate_rss_mb",
                   "parity_semantic", "parity_bitwise", "notes")


def pipeline_cfg(cfg: BenchmarkConfig, layout: Layout, days: int, work_dir: Path, read_mode: str) -> PipelineConfig:
    """Barra-only chain config of one layout (the fixture folder name is the snapshot label)."""
    barra = BarraPart(cfg.barra_profile, layout.datasets, layout.alphas_per_dataset, cfg.path, cfg.policy_from)
    return PipelineConfig(cfg.source, "", cfg.profile, work_dir, days, "base", read_mode, barra, None,
                          RunPart("full", 1, days, "threads", 0))


def _layout_name(layout: Layout) -> str:
    return f"{layout.datasets}x{layout.alphas_per_dataset}"


def _rep_dir(cfg: BenchmarkConfig, base: PipelineConfig, label: str) -> PipelineConfig:
    """Fresh work dir: fixture linked under the same name, store copied from the base (not timed)."""
    rep = replace(base, work_dir=cfg.work_dir / "reps" / label)
    shutil.rmtree(rep.work_dir, ignore_errors=True)
    (rep.work_dir / "fixtures").mkdir(parents=True)
    chain.fixture_root(rep).symlink_to(chain.fixture_root(base).resolve(), target_is_directory=True)
    shutil.copytree(chain.store_root(base), chain.store_root(rep))
    return rep


def _counts(read_log_summary: dict) -> dict:
    return {"partition_reads": read_log_summary.get("read", 0),
            "integrity_checks": read_log_summary.get("integrity", 0)}


def _row(cfg, layout, history, day, mode, rep, res, *, workers=1, tasks="", read_mode="shared_day", notes="") -> dict:
    row = dict.fromkeys(ROW_FIELDS, "")
    stages = res.get("stages", {})
    wall = res["wall_ms"]
    statuses = list(res.get("statuses", {}).values())
    groups = layout.datasets
    driver_rss = round(res.get("driver_peak_rss_mb", peak_rss_mb()), 1)
    child_rss = round(res["child_peak_rss_mb"], 1) if res.get("child_peak_rss_mb") is not None else ""
    if mode == "dask":
        worker_rss = round(res["worker_peak_rss_mb"], 1) if res.get("worker_peak_rss_mb") is not None else ""
        agg_rss = round(res["simultaneous_aggregate_rss_mb"], 1) if res.get("simultaneous_aggregate_rss_mb") is not None else ""
    elif mode == "fresh_process":
        worker_rss = child_rss
        agg_rss = child_rss
    else:
        worker_rss = round(res.get("worker_peak_rss_mb", driver_rss), 1)
        agg_rss = round(res.get("simultaneous_aggregate_rss_mb", driver_rss), 1)
    row.update(profile=cfg.profile, layout=_layout_name(layout), groups=groups,
               alphas=layout.datasets * layout.alphas_per_dataset, history_days=history, day=day.isoformat(),
               mode=mode, workers=workers, tasks=tasks, read_mode=read_mode, repeat=rep, wall_ms=round(wall, 3),
               per_group_ms=round(wall / groups, 4), scheduling_ms=round(res.get("scheduling_ms", 0.0), 3)
               if "scheduling_ms" in res else "",
               other_ms=round(wall - sum(stages.get(s, 0.0) for s in STAGES), 3) if mode == "single" else "",
               fresh=statuses.count("FRESH"), not_fresh=len(statuses) - statuses.count("FRESH"),
               commits=res.get("commits", ""), bytes_read=res.get("bytes_read", ""),
               basis_builds=res.get("basis_builds", ""), driver_peak_rss_mb=driver_rss,
               child_peak_rss_mb=child_rss, worker_peak_rss_mb=worker_rss, aggregate_rss_mb=agg_rss,
               threads=cfg.threads, notes=notes,
               **(_counts(res["opens"]) if "opens" in res else {}))
    for s in STAGES:
        row[f"{s}_ms"] = round(stages.get(s, 0.0), 3)
    return row


def _runs(cfg: BenchmarkConfig):
    return [f"warmup{i}" for i in range(1, cfg.warmup_runs + 1)] + [f"timed{i}" for i in range(1, cfg.repetitions + 1)]


def _base(cfg: BenchmarkConfig, layout: Layout, days: int, history: int) -> tuple[PipelineConfig, list]:
    """Fixture of `days` use days and a store holding exactly the first `history` of them (untimed)."""
    base = pipeline_cfg(cfg, layout, days, cfg.work_dir / "base" / f"{_layout_name(layout)}-h{history}", DEFAULT_MODE)
    fx = pipeline_cfg(cfg, layout, days, cfg.work_dir, "shared_day")
    chain.build_fixture(fx)
    shutil.rmtree(base.work_dir, ignore_errors=True)
    (base.work_dir / "fixtures").mkdir(parents=True)
    chain.fixture_root(base).symlink_to(chain.fixture_root(fx).resolve(), target_is_directory=True)
    use_days = chain.use_days(base)
    book_backfill(chain.book_of(base), chain.store_root(base) / "alpha", use_days[:history])
    return base, use_days


def _single(cfg, layout, base, history, day, read_mode, label) -> list[dict]:
    rows = []
    for rep in _runs(cfg):
        run = _rep_dir(cfg, replace(base, read_mode=read_mode), f"{label}-{rep}")
        res = daily_update(chain.book_of(run), chain.store_root(run) / "alpha", day)
        rows.append(_row(cfg, layout, history, day, "single", rep, res, read_mode=read_mode))
        if rep != "timed1":
            shutil.rmtree(run.work_dir)
    return rows


def _fresh_process(cfg, layout, base, history, day, label) -> list[dict]:
    """The `daily` CLI in a new interpreter: imports, YAML load, engine open and update, all in wall time."""
    rows = []
    for rep in _runs(cfg):
        run = _rep_dir(cfg, base, f"{label}-{rep}")
        yaml_path = run.work_dir / "daily.yaml"
        yaml_path.write_text(_pipeline_yaml(run, cfg))
        env = {**os.environ, **blas_env(cfg.threads)}
        t0 = time.perf_counter()
        done = subprocess.run([sys.executable, "-m", "quant_engine", "daily", "-c", str(yaml_path), "--date",
                               day.isoformat()], cwd=ROOT, env=env, capture_output=True, text=True)
        wall = (time.perf_counter() - t0) * 1e3
        if done.returncode != 0:
            raise RuntimeError(f"daily CLI failed: {done.stderr[-2000:]}")
        out = json.loads(done.stdout)
        res = {"wall_ms": wall, "stages": out["stages_ms"], "child_peak_rss_mb": out.get("peak_rss_mb"),
               "driver_peak_rss_mb": peak_rss_mb(),
               "statuses": {str(i): s for i, s in enumerate(
                   [k for k, n in out["status_counts"].items() for _ in range(n)])}}
        rows.append(_row(cfg, layout, history, day, "fresh_process", rep, res, read_mode=base.read_mode,
                         notes=f"in-process wall {out['wall_ms']:.1f} ms; rest is interpreter start, imports, "
                               f"YAML load and fixture check"))
        if rep != "timed1":
            shutil.rmtree(run.work_dir)
    return rows


def _pipeline_yaml(run: PipelineConfig, cfg: BenchmarkConfig) -> str:
    b = run.barra
    return (f"case: pipeline\nprofile: {run.profile}\nwork_dir: {run.work_dir}\ndays: {run.days}\n"
            f"scenario: {run.scenario}\nread_mode: {run.read_mode}\nbarra:\n  barra_profile: {b.barra_profile}\n"
            f"  datasets: {b.datasets}\n  alphas_per_dataset: {b.alphas_per_dataset}\n  path: {b.path}\n"
            f"  policy_from: {b.policy_from}\nrun: {{mode: full, workers: 1, shard_days: {run.days}, "
            f"scheduler: threads, seed: 0}}\n")


def _cluster(workers: int, threads: int):
    from distributed import Client, LocalCluster
    t0 = time.perf_counter()
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True, dashboard_address=None,
                           env=blas_env(threads), silence_logs=40)
    client = Client(cluster)
    client.wait_for_workers(workers)
    return cluster, client, (time.perf_counter() - t0) * 1e3


def _dask_daily(cfg, layout, base, history, day, label) -> list[dict]:
    rows = []
    for workers in cfg.dask_workers:
        if workers > (os.cpu_count() or 1):
            continue
        cluster, client, start_ms = _cluster(workers, cfg.threads)
        try:
            for tasks in cfg.dask_daily_tasks:
                for rep in _runs(cfg):
                    run = _rep_dir(cfg, base, f"{label}-w{workers}-{tasks}-{rep}")
                    res = update_dask(client, chain.book_of(run), chain.store_root(run) / "alpha", day,
                                      chunks=None if tasks == "per_group" else workers)
                    row = _row(cfg, layout, history, day, "dask", rep, res, workers=workers, tasks=tasks,
                               read_mode=base.read_mode,
                               notes=f"{res['tasks']} tasks on {res['workers_used']} worker processes; "
                                     f"stage ms summed over workers")
                    row["cluster_start_ms"] = round(start_ms, 1)
                    rows.append(row)
                    if rep != "timed1":
                        shutil.rmtree(run.work_dir)
        finally:
            client.close()
            cluster.close()
    return rows


def _backfill(cfg, layout, days) -> tuple[list[dict], dict]:
    """Backfill of cfg.backfill_days use days: in process, then Dask contiguous ranges and cold shards."""
    rows, parity = [], {}
    fx = pipeline_cfg(cfg, layout, days, cfg.work_dir, "shared_day")
    use_days = chain.use_days(fx)[:cfg.backfill_days]
    reps = [f"warmup{i}" for i in range(1, cfg.warmup_runs + 1)] + \
           [f"timed{i}" for i in range(1, cfg.backfill_repetitions + 1)]

    def one(mode, workers, shard, rep, client=None, start_ms="", *, topology="contiguous"):
        run = replace(fx, work_dir=cfg.work_dir / "backfill" / f"{mode}-w{workers}-s{shard}-{rep}")
        shutil.rmtree(run.work_dir, ignore_errors=True)
        (run.work_dir / "fixtures").mkdir(parents=True)
        chain.fixture_root(run).symlink_to(chain.fixture_root(fx).resolve(), target_is_directory=True)
        kw = {"client": client, "topology": topology}
        if topology == "cold_shards":
            kw["shard_days"] = int(shard)
        elif client is not None:
            kw["workers"] = workers
        res = book_backfill(chain.book_of(run), chain.store_root(run) / "alpha", use_days, **kw)
        row = dict.fromkeys(BACKFILL_FIELDS, "")
        gd = layout.datasets * len(use_days)
        row.update(profile=cfg.profile, layout=_layout_name(layout), groups=layout.datasets, days=len(use_days),
                   mode=mode, workers=workers, shard_days=shard, repeat=rep, wall_ms=round(res["wall_ms"], 3),
                   cluster_start_ms=start_ms, group_days=gd, per_group_day_ms=round(res["wall_ms"] / gd, 4),
                   commits=res["commits"], fresh=res["status_counts"]["FRESH"],
                   not_fresh=gd - res["status_counts"]["FRESH"],
                   driver_peak_rss_mb=round(res["driver_peak_rss_mb"], 1),
                   worker_peak_rss_mb=round(res["worker_peak_rss_mb"], 1),
                   aggregate_rss_mb=round(res["simultaneous_aggregate_rss_mb"], 1))
        return row, run

    reference = None
    for rep in reps:
        row, run = one("single_process", 1, len(use_days), rep, topology="contiguous")
        rows.append(row)
        if rep == "timed1":
            reference = chain.store_root(run) / "alpha"
    for workers in cfg.dask_workers:
        if workers > (os.cpu_count() or 1):
            parity[f"backfill_w{workers}"] = {"skipped": f"workers {workers} > cpu_count {os.cpu_count()}"}
            continue
        cluster, client, start_ms = _cluster(workers, cfg.threads)
        try:
            arms: list[tuple[str, str | int, str, str]] = []
            if cfg.backfill_topology == "contiguous":
                arms.append(("dask_contiguous", "contiguous", "contiguous", f"backfill_w{workers}_contiguous"))
            for shard in cfg.backfill_shard_days:
                arms.append(("dask", shard, "cold_shards", f"backfill_w{workers}_s{shard}"))
            for mode_name, shard_label, topo, par_key in arms:
                for rep in reps:
                    row, run = one(mode_name, workers, shard_label, rep, client, round(start_ms, 1), topology=topo)
                    if rep == "timed1":
                        par = compare_runs(chain.store_root(run) / "alpha", reference, chain.fixture_root(fx))
                        parity[par_key] = par
                        row.update(parity_semantic=par["semantic_exact"] and par["mask_exact"],
                                   parity_bitwise=par["bitwise_equal"])
                    rows.append(row)
                    shutil.rmtree(run.work_dir)
        finally:
            client.close()
            cluster.close()
    return rows, parity


def _long(store: Path):
    """Committed alpha values of a store in long form: (use_day, instrument_id, alpha, value) + receipt statuses."""
    import polars as pl
    from .api import OutputStore
    st = OutputStore(store)
    frames, statuses = [], {}
    for r in st.receipts("alpha"):
        statuses[(r.use_day, r.output_group)] = r.status.value
        if r.path:
            f = st.read(r)
            cols = [c for c in f.columns if c not in ("use_day", "instrument_id") and "__" not in c]
            frames.append(f.unpivot(cols, index=["use_day", "instrument_id"], variable_name="alpha"))
    return (pl.concat(frames).sort("use_day", "alpha", "instrument_id") if frames else None), statuses


def day_inputs(fixture_root: Path, use_days) -> "pl.DataFrame":
    """Raw alpha y and Barra weight w legal at each use_day's cutoff (manifest PIT choice), long form:
    (use_day, instrument_id, alpha, y, w) - the ACCEPTANCE §A error scales."""
    import polars as pl
    from .access import FamilyRegistry
    from .api import Calendar, Catalog
    from .scale import FAMILIES
    cal = Calendar.from_json(fixture_root / "calendar.json")
    registry = FamilyRegistry.load(fixture_root / FAMILIES)
    catalog = Catalog(fixture_root, registry)
    alphas = sorted(n for n in registry.families if n.startswith("scale/raw_alpha_"))
    frames = []
    for d in sorted(set(use_days)):
        day = date.fromisoformat(d)
        file_day, cutoff = cal.prev_td(day, 1), cal.cutoff(day)
        ref, _ = catalog.resolve("barra/weight", file_day, cutoff)
        if ref is None:
            continue
        w = pl.read_parquet(catalog.path(ref), columns=["instrument_id", "w"])
        for name in alphas:
            aref, _ = catalog.resolve(name, file_day, cutoff)
            if aref is None:
                continue
            y = pl.read_parquet(catalog.path(aref)).select(pl.col("instrument_id"), pl.col("^alpha_.*$"))
            long = y.unpivot(index="instrument_id", variable_name="alpha", value_name="y")
            frames.append(long.join(w, on="instrument_id", how="left").with_columns(pl.lit(d).alias("use_day")))
    return pl.concat(frames) if frames else pl.DataFrame()


def column_errors(a: Path, b: Path, fixture_root: Path) -> dict:
    """Per (use_day, alpha) column, ACCEPTANCE §A forward errors of a against reference b on b's valid rows:
    raw ||a-b|| / max(||y||, 1e-30) and weighted ||sqrt(w)(a-b)|| / max(||sqrt(w) y||, 1e-30), y the raw alpha
    input (never the residual); keys / NaN masks exact; bitwise on float bit patterns (signed zero counts)."""
    import numpy as np
    import polars as pl
    from .storage import canonical_bits
    fa, sa = _long(a)
    fb, sb = _long(b)
    by_day = (lambda s: {d: sorted({v for (u, _), v in s.items() if u == d}) for d in {u for u, _ in s}})
    out = {"receipts": len(sa), "statuses_equal": by_day(sa) == by_day(sb)}   # per use_day: layouts may differ
    if fa is None or fb is None or fa.height != fb.height or not all(
            fa[c].equals(fb[c]) for c in ("use_day", "instrument_id", "alpha")):
        return {**out, "semantic_exact": False, "mask_exact": False, "max_abs_diff": None, "max_rel_raw": None,
                "max_rel_weighted": None, "bitwise_equal": False, "cells": 0}
    va, vb = fa["value"].to_numpy(), fb["value"].to_numpy()
    mask = bool(np.array_equal(np.isnan(va), np.isnan(vb)))
    ok = ~np.isnan(vb)
    diff = fa.select("use_day", "instrument_id", "alpha").with_columns(
        d=pl.Series(np.where(ok & ~np.isnan(va), va - vb, 0.0))).filter(pl.Series(ok))
    changed = diff.filter(pl.col("d") != 0.0)
    rel_raw = rel_w = 0.0
    if changed.height:   # error scales only where a value differs (identical columns have error 0)
        inputs = day_inputs(fixture_root, changed["use_day"].unique().to_list())
        cols = changed.select("use_day", "alpha").unique()
        part = diff.join(cols, on=["use_day", "alpha"]).join(inputs, on=["use_day", "instrument_id", "alpha"],
                                                              how="left")
        agg = part.group_by("use_day", "alpha").agg(
            raw_num=(pl.col("d") ** 2).sum().sqrt(), raw_den=(pl.col("y") ** 2).sum().sqrt(),
            w_num=(pl.col("w") * pl.col("d") ** 2).sum().sqrt(), w_den=(pl.col("w") * pl.col("y") ** 2).sum().sqrt())
        rel_raw = float((agg["raw_num"] / agg["raw_den"].clip(lower_bound=1e-30)).max())
        rel_w = float((agg["w_num"] / agg["w_den"].clip(lower_bound=1e-30)).max())
    return {**out, "cells": int(fa.height), "semantic_exact": out["statuses_equal"], "mask_exact": mask,
            "max_abs_diff": float(np.abs(va[ok] - vb[ok]).max()) if mask and ok.any() else (0.0 if mask else None),
            "max_rel_raw": rel_raw, "max_rel_weighted": rel_w, "error_scale": "raw alpha y / sqrt(w) y (inputs)",
            "bitwise_equal": bool(mask and out["statuses_equal"] and
                                  np.array_equal(canonical_bits(va), canonical_bits(vb)))}


def compare_runs(a: Path, b: Path, fixture_root: Path) -> dict:
    """Same-layout comparison (receipts, provenance, masks; compare_stores) plus per-column relative errors."""
    par = compare_stores(a, b)
    err = column_errors(a, b, fixture_root)
    return {**par, "max_rel_raw": err["max_rel_raw"], "max_rel_weighted": err["max_rel_weighted"],
            "bitwise_equal": par["bitwise_equal"] and err["bitwise_equal"]}


def summarize(rows: list[dict]) -> list[dict]:
    """P50 / P95 of timed runs per configuration, with median stage ms."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if str(r["repeat"]).startswith("timed"):
            key = (r["layout"], r["history_days"], r["mode"], r["workers"], r["tasks"], r["read_mode"])
            groups.setdefault(key, []).append(r)
    out = []
    for (layout, history, mode, workers, tasks, rc), rs in groups.items():
        wall = np.array([float(r["wall_ms"]) for r in rs])
        entry = {"layout": layout, "groups": rs[0]["groups"], "history_days": history, "mode": mode,
                 "workers": workers, "tasks": tasks, "read_mode": rc, "repetitions": len(rs),
                 "wall_ms_p50": round(float(np.percentile(wall, 50)), 2),
                 "wall_ms_p95": round(float(np.percentile(wall, 95)), 2),
                 "per_group_ms_p50": round(float(np.percentile(wall, 50)) / rs[0]["groups"], 3)}
        for name in [f"{s}_ms" for s in STAGES] + ["other_ms", "scheduling_ms"]:
            vals = [float(r[name]) for r in rs if r[name] not in ("", None)]
            entry[f"{name}_p50"] = round(float(np.median(vals)), 2) if vals else ""
        entry["partition_reads"] = rs[0]["partition_reads"]
        entry["commits"] = rs[0]["commits"]
        entry["cluster_start_ms"] = rs[0]["cluster_start_ms"]
        out.append(entry)
    return out


def fixed_costs(summary: list[dict], history: int) -> dict:
    """Per read mode: least-squares wall = per_day + per_group * groups over the single-process layouts."""
    out = {}
    for mode in sorted({s["read_mode"] for s in summary if s["mode"] == "single"}):
        pts = [(s["groups"], s["wall_ms_p50"]) for s in summary
               if s["mode"] == "single" and s["read_mode"] == mode and s["history_days"] == history]
        if len(pts) < 2:
            out[mode] = {"note": "needs >= 2 layouts"}
            continue
        g = np.array([p[0] for p in pts], dtype=float)
        w = np.array([p[1] for p in pts], dtype=float)
        slope, intercept = np.polyfit(g, w, 1)
        out[mode] = {"points_groups_wall_ms": pts, "per_group_ms": round(float(slope), 3),
                     "per_day_ms": round(float(intercept), 2),
                     "method": "least squares over measured P50 (single process)"}
    return out


def write_csv(path: Path, rows: list[dict], fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(cfg: BenchmarkConfig) -> dict:
    """All timed runs of one benchmark config; tables + manifest in out_dir (stores in work_dir, deleted)."""
    from threadpoolctl import threadpool_limits
    started = datetime.now(timezone.utc)
    days = max(max(cfg.history_days) + 1, cfg.backfill_days)
    rows, parity = [], {}
    head = cfg.layouts[0]
    with threadpool_limits(cfg.threads):
        for i, layout in enumerate(cfg.layouts):
            histories = cfg.history_days if i == 0 else cfg.history_days[:1]
            for history in histories:
                base, use_days = _base(cfg, layout, days if i == 0 else history + 1, history)
                day = use_days[history]
                label = f"{_layout_name(layout)}-h{history}"
                for rc in cfg.read_modes:     # every layout: per-group / per-alpha baselines and the fixed-cost fit
                    rows += _single(cfg, layout, base, history, day, rc, f"{label}-single-{rc}")
                if i == 0 and history == cfg.history_days[0]:
                    if cfg.fresh_process:
                        rows += _fresh_process(cfg, layout, base, history, day, f"{label}-fresh")
                    rows += _dask_daily(cfg, layout, base, history, day, f"{label}-dask")
                reference = cfg.work_dir / "reps" / f"{label}-single-{DEFAULT_MODE}-timed1" / "store" / "alpha"
                for other in sorted((cfg.work_dir / "reps").glob(f"{label}-*-timed1")):
                    if other.name != reference.parents[1].name:
                        parity[f"daily_{label}_{other.name.removeprefix(label + '-').removesuffix('-timed1')}"] = \
                            compare_runs(other / "store" / "alpha", reference, chain.fixture_root(base))
                if i == 0 and history == cfg.history_days[0]:   # independent reference (B0 raw SX_I SVD per alpha)
                    ref_run = _rep_dir(cfg, replace(base, barra=replace(base.barra, path="B0")), f"{label}-B0")
                    daily_update(chain.book_of(ref_run), chain.store_root(ref_run) / "alpha", day)
                    parity[f"reference_B0_vs_{label}_single-{DEFAULT_MODE}"] = column_errors(
                        reference, chain.store_root(ref_run) / "alpha", chain.fixture_root(base))
                if history == cfg.history_days[0]:
                    if i == 0:
                        head_ref = cfg.work_dir / "parity_ref" / label
                        shutil.rmtree(head_ref, ignore_errors=True)
                        shutil.copytree(reference, head_ref)
                    else:
                        parity[f"layout_{label}_vs_{_layout_name(head)}"] = column_errors(reference, head_ref, chain.fixture_root(base))
                shutil.rmtree(cfg.work_dir / "reps", ignore_errors=True)
        backfill_rows, backfill_parity = _backfill(cfg, head, days)
    parity.update(backfill_parity)
    summary = summarize(rows)
    out = cfg.out_dir
    write_csv(out / "daily_latency.csv", rows, ROW_FIELDS)
    write_csv(out / "daily_summary.csv", summary, summary[0].keys() if summary else ["empty"])
    write_csv(out / "backfill_scaling.csv", backfill_rows, BACKFILL_FIELDS)
    (out / "parity.json").write_text(json.dumps(parity, indent=2))
    from .utils.environment import _git_revision
    par_ok, bit_ok = parity_ok(parity), bitwise_ok(parity)
    result = {"config": cfg.source, "config_text": cfg.text, "git_revision": _git_revision(),
              "profile": cfg.profile, "started": started.isoformat(),
              "finished": datetime.now(timezone.utc).isoformat(), "environment": environment(),
              "threads": cfg.threads, "fixture_days": days, "headline_layout": _layout_name(head),
              "fixed_costs": fixed_costs(summary, cfg.history_days[0]), "parity": parity,
              "parity_ok": par_ok, "bitwise_ok": bit_ok, "strict_release_approved": False,
              "timed_rows": len(rows), "backfill_rows": len(backfill_rows),
              "skipped": [f"dask workers {w} > cpu_count {os.cpu_count()}" for w in cfg.dask_workers
                          if w > (os.cpu_count() or 1)]}
    (out / "bench_manifest.json").write_text(json.dumps(result, indent=2, default=str))
    return {"command": "benchmark", "profile": cfg.profile, "out_dir": str(out), "timed_rows": len(rows),
            "fixed_costs": result["fixed_costs"], "parity_ok": par_ok, "bitwise_ok": bit_ok,
            "strict_release_approved": False}


def parity_ok(parity: dict) -> bool:
    """Research tolerance gate: every comparison that ran is semantic + mask exact on a non-empty store and
    within the Barra forward budget (raw and weighted relative 1e-8 per column, ACCEPTANCE §A); skipped entries
    do not count. Same-path bitwise parity is checked separately by `bitwise_ok`."""
    ran = [v for v in parity.values() if "semantic_exact" in v]
    return bool(ran) and all(v["semantic_exact"] and v["mask_exact"] and v["receipts"] > 0
                             and v.get("max_rel_raw") is not None and v["max_rel_raw"] <= NUMERIC_BUDGET
                             and v["max_rel_weighted"] <= NUMERIC_BUDGET for v in ran)


def bitwise_ok(parity: dict) -> bool:
    """Strict same-path bitwise gate (this machine only; not cross-machine release approval O2): every
    same-layout / same-kernel comparison (`daily_*`, `backfill_*`) is bitwise equal on a non-empty store.
    Cross-layout (`layout_*`) and independent reference (`reference_B0_*`) comparisons are tolerance-only."""
    same_path = [v for k, v in parity.items() if "semantic_exact" in v and k.startswith(("daily_", "backfill_"))]
    return bool(same_path) and all(v["semantic_exact"] and v["mask_exact"] and v["receipts"] > 0
                                   and bool(v.get("bitwise_equal")) for v in same_path)
