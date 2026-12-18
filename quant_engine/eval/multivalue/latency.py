"""M-07: single-day incremental update latency of the TC04 groups, with the engine's per-stage ledger.

Each timed update starts from a copy of a store holding every earlier use_day (copy not timed), opens a
fresh engine and runs one use_day; stages are the exclusive Stopwatch sections of LTQE-4's harness.
Memory reports driver RSS, driver cumulative peak, child-worker peak (collected inside child) and aggregate.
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
from pathlib import Path

import yaml

from ...utils.config import ROOT
from ...utils.environment import STAGES, blas_env, environment
from ...operators.multivalue.case import GROUPS, case_engine
from ...operators.multivalue.config import MultivalueConfig
from .pipeline import current_rss_mb, prepare_fixture, self_peak_rss_mb, update_day

FIELDS = ("profile", "instruments", "lookback", "staleness_days", "history_days", "day", "mode", "repeat", "wall_ms",
          *(f"{s}_ms" for s in STAGES), "other_ms", "groups", "fresh", "not_fresh", "active_rows", "partition_reads",
          "integrity_checks", "bytes_read", "commits", "peak_rss_mb", "rss_scope", "driver_rss_mb",
          "driver_peak_rss_mb", "worker_peak_rss_mb", "aggregate_rss_mb", "threads", "notes")


def _row(cfg, history, day, mode, rep, res, notes="") -> dict:
    row = dict.fromkeys(FIELDS, "")
    stages = res["stages"]
    driver_cur = round(float(res["driver_rss_mb"]), 1)
    driver_peak = round(float(res["driver_peak_rss_mb"]), 1)
    if mode == "fresh_process":
        worker_peak = round(float(res["worker_peak_rss_mb"]), 1)
        rss_scope = "child_worker_peak"
        peak_rss = worker_peak
        worker_field: float | str = worker_peak
        aggregate = round(driver_cur + worker_peak, 1)
    else:
        rss_scope = "driver_in_process"
        peak_rss = driver_peak
        worker_field = ""
        aggregate = driver_cur
    row.update(profile=cfg.profile, instruments=_instruments(cfg), lookback=cfg.params.lookback,
               staleness_days=cfg.params.staleness_days, history_days=history, day=day.isoformat(), mode=mode,
               repeat=rep, wall_ms=round(res["wall_ms"], 3), groups=len(GROUPS),
               other_ms=round(res["wall_ms"] - sum(stages.get(s, 0.0) for s in STAGES), 3),
               peak_rss_mb=peak_rss, rss_scope=rss_scope, driver_rss_mb=driver_cur, driver_peak_rss_mb=driver_peak,
               worker_peak_rss_mb=worker_field, aggregate_rss_mb=aggregate, threads=cfg.latency.threads, notes=notes,
               **{k: res.get(k, "") for k in ("fresh", "not_fresh", "active_rows", "partition_reads",
                                               "integrity_checks", "bytes_read", "commits")})
    for s in STAGES:
        row[f"{s}_ms"] = round(stages.get(s, 0.0), 3)
    return row


def _instruments(cfg) -> int:
    return len(json.loads((cfg.fixture / "symbol_master.json").read_text())["entries"])


def _daily_yaml(cfg: MultivalueConfig, work: Path) -> Path:
    """The case YAML with this repetition's work dir (the fresh process reads its own config)."""
    raw = yaml.safe_load(Path(cfg.source).read_text())
    raw.update(fixture=str(cfg.fixture), work_dir=str(work), out_dir=str(work / "out"))
    path = work / "daily.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def run_latency(cfg: MultivalueConfig) -> dict:
    """Timed single-day updates (in process and, if configured, `multivalue daily` in a new interpreter)."""
    if cfg.latency is None:
        raise ValueError(f"{cfg.source}: 'latency' block required for multivalue latency")
    lat = cfg.latency
    os.environ.update(blas_env(lat.threads))
    fixture_path, _ = prepare_fixture(cfg)
    cfg = replace(cfg, fixture=fixture_path)
    work = cfg.work_dir / "latency"
    shutil.rmtree(work, ignore_errors=True)
    eng = case_engine(cfg.fixture, work / "base", cfg.params, snapshot=cfg.profile)
    sessions = eng.calendar.sessions
    first = cfg.params.lookback + (cfg.params.shift or 0)          # first use day with a complete window
    start = first + lat.history_days
    if start + lat.days > len(sessions):
        raise ValueError(f"{cfg.source}: latency needs {start + lat.days} sessions, fixture has {len(sessions)}")
    from ...api import run_use_day
    for d in sessions[:start]:
        run_use_day(eng, d)
    runs = [f"warmup{i}" for i in range(1, lat.warmup_runs + 1)] + [f"timed{i}" for i in range(1, lat.repetitions + 1)]
    rows = []
    for day in sessions[start:start + lat.days]:
        snap = work / f"base-{day.isoformat()}"
        shutil.copytree(work / "base", snap)                       # store holding every earlier use_day
        history = sessions.index(day) - first
        for rep in runs:
            rep_store = work / "rep"
            shutil.rmtree(rep_store, ignore_errors=True)
            shutil.copytree(snap, rep_store)
            rows.append(_row(cfg, history, day, "single", rep, update_day(cfg, rep_store, day)))
        if lat.fresh_process:
            for rep in runs:
                rep_dir = work / "fresh"
                shutil.rmtree(rep_dir, ignore_errors=True)
                shutil.copytree(snap, rep_dir / "store")
                path = _daily_yaml(cfg, rep_dir)
                env = {**os.environ, **blas_env(lat.threads)}
                driver_before = current_rss_mb()
                t0 = time.perf_counter()
                done = subprocess.run([sys.executable, "-m", "quant_engine", "multivalue", "daily", "-c", str(path),
                                       "--date", day.isoformat()], cwd=ROOT, env=env, capture_output=True, text=True)
                wall = (time.perf_counter() - t0) * 1e3
                if done.returncode != 0:
                    raise RuntimeError(f"multivalue daily failed: {done.stderr[-2000:]}")
                out = json.loads(done.stdout)
                res = {**out, "wall_ms": wall, "stages": out["stages_ms"],
                       "driver_rss_mb": max(driver_before, current_rss_mb()),
                       "driver_peak_rss_mb": self_peak_rss_mb()}
                rows.append(_row(cfg, history, day, "fresh_process", rep, res,
                                 notes=f"in-process wall {out['wall_ms']:.1f} ms; worker peak collected in child; "
                                       "rest is interpreter start, imports and YAML load"))
        run_use_day(eng, day)                                       # the base store advances one use_day
        shutil.rmtree(snap)
    shutil.rmtree(work / "rep", ignore_errors=True)
    shutil.rmtree(work / "fresh", ignore_errors=True)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "daily_latency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (out_dir / "daily_latency_summary.json").write_text(json.dumps(
        {"profile": cfg.profile, "config": str(cfg.source.name), "summary": summary, "environment": host()},
        indent=2, default=str))
    return {"command": "multivalue latency", "rows": len(rows), "summary": summary,
            "csv": str(out_dir / "daily_latency.csv")}


def summarize(rows: list[dict]) -> dict:
    """P50 / P95 / max wall ms, median stage ms and separated RSS per mode over timed rows."""
    import numpy as np
    out = {}
    for mode in sorted({r["mode"] for r in rows}):
        timed = [r for r in rows if r["mode"] == mode and str(r["repeat"]).startswith("timed")]
        if not timed:
            continue
        wall = np.array([float(r["wall_ms"]) for r in timed])
        stages = {s: round(float(np.median([float(r[f"{s}_ms"]) for r in timed])), 3) for s in STAGES}
        worker_peaks = [float(r["worker_peak_rss_mb"]) for r in timed if r.get("worker_peak_rss_mb") not in ("", None)]
        out[mode] = {"runs": len(timed), "p50_ms": round(float(np.percentile(wall, 50)), 3),
                     "p95_ms": round(float(np.percentile(wall, 95)), 3), "max_ms": round(float(wall.max()), 3),
                     "median_stage_ms": {k: v for k, v in stages.items() if v > 0},
                     "active_rows": int(np.median([int(r["active_rows"]) for r in timed])),
                     "all_fresh": all(int(r["not_fresh"]) == 0 for r in timed),
                     "rss_scope": timed[0].get("rss_scope", ""),
                     "driver_rss_mb_max": round(max(float(r["driver_rss_mb"]) for r in timed), 1),
                     "driver_peak_rss_mb_max": round(max(float(r["driver_peak_rss_mb"]) for r in timed), 1),
                     "worker_peak_rss_mb_max": round(max(worker_peaks), 1) if worker_peaks else None,
                     "aggregate_rss_mb_max": round(max(float(r["aggregate_rss_mb"]) for r in timed), 1)}
    return out


def host() -> dict:
    """Host facts without hostname or paths (CPU count, RAM, OS, versions)."""
    env = environment()
    return {k: env[k] for k in ("os", "python", "cpus", "cpu", "ram_gb", "versions") if k in env}
