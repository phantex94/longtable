"""Ridge K sweep: K from config/lab.json k_sweep at N=3000, single process vs Dask threads vs Dask processes.

Every cell runs in a fresh interpreter with BLAS / Polars threads pinned before import
(threadpool info recorded per cell); lanes L1, plan, J_t prepare, fits, infer are timed
separately; every run is compared with the single-process run of the same K.
"""
from __future__ import annotations

import csv
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import ROOT
from ..barra.pipeline import blas_env, compare_stores, environment

LANES = ("l1", "plan", "prepare", "fit", "infer")
SWEEP_NUMERIC_TOL = 1e-9   # Ridge infer tolerance (provisional O1, matching R11)
ROW_FIELDS = ("k", "n", "days", "scheduler", "workers", "shard_days", "repeat", "wall_ms",
              *(f"{x}_ms" for x in LANES), "fits", "statuses", "polars_threads", "blas", "peak_rss_mb",
              "peak_rss_children_mb", "parity_semantic", "parity_numeric", "parity_bitwise", "max_abs_diff")


def cells(cfg) -> list[tuple[str, int, int]]:
    """(scheduler, workers, shard_days): the single-process baseline first, then every Dask cell."""
    out = [("sync", 1, cfg.days)]
    for scheduler in cfg.schedulers:
        for workers in cfg.workers:
            if workers > (os.cpu_count() or 1):
                continue
            out += [(scheduler, workers, s) for s in cfg.shard_days]
    return out


def shape(cfg, k: int) -> dict:
    lab = json.loads((ROOT / "config" / "lab.json").read_text())["ridge"]["profiles"][cfg.profile]
    return {**lab, "k": k, "days": cfg.days}


def fixture(cfg, k: int) -> Path:
    from ..scale import generate_profile
    params = shape(cfg, k)
    return generate_profile("ridge", params, cfg.work_dir / "fixtures" / f"{cfg.profile}-k{k}-{cfg.days}d")


def run_cell(spec: dict) -> dict:
    """Child process: one ridge pipeline (L1 -> J_t -> fits -> L2/L3) in run_sharded with the given scheduler."""
    import polars as pl
    from threadpoolctl import threadpool_info
    from .config import load_config
    from .lab import ATTEMPT, FIT, lab_from_config, run_sharded
    rc = load_config(spec["ridge_config"], base=ROOT)
    profile = replace(rc.profile, k=spec["k"], days=spec["days"])
    rc = replace(rc, profile=profile, fixture=Path(spec["fixture"]), out=Path(spec["out"]))
    lab = lab_from_config(rc)
    t0 = time.perf_counter()
    res = run_sharded(lab, workers=spec["workers"], shard_days=spec["shard_days"], seed=0, scheduler=spec["scheduler"])
    wall = (time.perf_counter() - t0) * 1e3
    from ..api import OutputStore
    statuses: dict[str, int] = {}
    for r in OutputStore(lab.out / "alpha").receipts():
        statuses[r.status.value] = statuses.get(r.status.value, 0) + 1
    fits = sum(r.diagnostics["status"] == FIT for r in lab.ridge_store.receipts(ATTEMPT))
    scale = 2**20 if sys.platform == "darwin" else 2**10
    return {"wall_ms": wall, "lane_ms": res["lane_ms"], "fits": fits, "statuses": statuses,
            "polars_threads": pl.thread_pool_size(),
            "blas": {"numpy_blas": np.__config__.CONFIG["Build Dependencies"]["blas"].get("name"),
                     "threadpoolctl": [(p.get("internal_api"), p.get("num_threads")) for p in threadpool_info()]},
            "env": {k: os.environ.get(k) for k in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                    "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")},
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale,
            "peak_rss_children_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale}


def _spawn(spec: dict, threads: int) -> dict:
    path = Path(spec["out"]).with_suffix(".cell.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))
    env = {**os.environ, **blas_env(threads)}
    done = subprocess.run([sys.executable, "-m", "quant_engine.ridge.sweep", str(path)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"sweep cell failed: {spec}\n{done.stderr[-3000:]}")
    return json.loads(path.with_suffix(".result.json").read_text())


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if str(r["repeat"]).startswith("timed"):
            groups.setdefault((r["k"], r["scheduler"], r["workers"], r["shard_days"]), []).append(r)
    out = []
    for (k, scheduler, workers, shard), rs in groups.items():
        wall = np.array([float(r["wall_ms"]) for r in rs])
        entry = {"k": k, "scheduler": scheduler, "workers": workers, "shard_days": shard, "runs": len(rs),
                 "wall_ms_p50": round(float(np.percentile(wall, 50)), 1),
                 "wall_ms_p95": round(float(np.percentile(wall, 95)), 1)}
        for lane in LANES:
            entry[f"{lane}_ms_p50"] = round(float(np.median([float(r[f"{lane}_ms"]) for r in rs])), 1)
        sem_ok = all(r["parity_semantic"] in (True, "True", "") for r in rs)
        num_ok = all(r.get("parity_numeric", True) in (True, "True", "") for r in rs)
        bit_ok = all(r["parity_bitwise"] in (True, "True", "") for r in rs)
        entry["parity"] = sem_ok and num_ok
        entry["parity_numeric"] = num_ok
        entry["parity_bitwise"] = bit_ok
        out.append(entry)
    return out


def crossover(summary: list[dict]) -> dict:
    """Per K: the single-process P50 and every Dask cell faster than it (fewest workers first)."""
    out = {}
    for k in sorted({s["k"] for s in summary}):
        base = next(s for s in summary if s["k"] == k and s["scheduler"] == "sync")
        wins = sorted((s for s in summary if s["k"] == k and s["scheduler"] != "sync"
                       and s["wall_ms_p50"] < base["wall_ms_p50"]), key=lambda s: (s["workers"], s["wall_ms_p50"]))
        best = min((s for s in summary if s["k"] == k), key=lambda s: s["wall_ms_p50"])
        out[k] = {"single_p50_ms": base["wall_ms_p50"],
                  "first_win": (f"{wins[0]['scheduler']} w{wins[0]['workers']} s{wins[0]['shard_days']} "
                                f"P50 {wins[0]['wall_ms_p50']} ms") if wins else "never (no Dask cell beat one process)",
                  "best": f"{best['scheduler']} w{best['workers']} s{best['shard_days']} P50 {best['wall_ms_p50']} ms",
                  "winning_cells": [f"{s['scheduler']} w{s['workers']} s{s['shard_days']}" for s in wins]}
    return out


def run_sweep(cfg) -> dict:
    """Every K x cell, warm-up + timed repetitions; tables and manifest in out_dir."""
    started = datetime.now(timezone.utc)
    rows = []
    for k in cfg.k:
        fx = fixture(cfg, k)
        reference = None
        plan = cells(cfg)
        runs = [("warmup", i) for i in range(1, cfg.warmup_runs + 1)] + \
               [("timed", i) for i in range(1, cfg.repetitions + 1)]
        for kind, i in runs:
            for scheduler, workers, shard in plan:
                if kind == "warmup" and scheduler != "sync":
                    continue          # one cold-start warm-up per K (fixture in OS cache, imports)
                out = cfg.work_dir / "runs" / f"k{k}-{scheduler}-w{workers}-s{shard}-{kind}{i}"
                shutil.rmtree(out, ignore_errors=True)
                res = _spawn({"ridge_config": str(cfg.ridge_config), "k": k, "days": cfg.days, "fixture": str(fx),
                              "out": str(out), "scheduler": scheduler, "workers": workers, "shard_days": shard},
                             cfg.threads)
                row = dict.fromkeys(ROW_FIELDS, "")
                row.update(k=k, n=shape(cfg, k)["n"], days=cfg.days, scheduler=scheduler, workers=workers, shard_days=shard,
                           repeat=f"{kind}{i}", wall_ms=round(res["wall_ms"], 1), fits=res["fits"],
                           statuses=json.dumps(res["statuses"]), polars_threads=res["polars_threads"],
                           blas=json.dumps(res["blas"]), peak_rss_mb=round(res["peak_rss_mb"], 1),
                           peak_rss_children_mb=round(res["peak_rss_children_mb"], 1),
                           **{f"{x}_ms": round(res["lane_ms"][x], 1) for x in LANES})
                if kind == "timed":
                    if scheduler == "sync" and reference is None:
                        reference = out
                    elif reference is not None:
                        par = compare_stores(out / "alpha", reference / "alpha")
                        sem_ok = bool(par["semantic_exact"] and par["mask_exact"] and par["receipts"] > 0)
                        num_ok = bool(sem_ok and par["max_abs_diff"] is not None
                                      and par["max_abs_diff"] <= SWEEP_NUMERIC_TOL)
                        row.update(parity_semantic=sem_ok, parity_numeric=num_ok,
                                   parity_bitwise=bool(par["bitwise_equal"] and num_ok),
                                   max_abs_diff=par["max_abs_diff"])
                rows.append(row)
                if out != reference:
                    shutil.rmtree(out, ignore_errors=True)
        if reference is not None:
            shutil.rmtree(reference, ignore_errors=True)
    summary = summarize(rows)
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "sweep_runs.csv", rows, ROW_FIELDS)
    _write(out / "sweep_summary.csv", summary, list(summary[0]) if summary else ["empty"])
    cross = crossover(summary)
    from ..acceptance import _git_revision
    parity_semantic_all = all(r["parity_semantic"] in (True, "") for r in rows)
    parity_numeric_all = all(r["parity_numeric"] in (True, "") for r in rows)
    parity_all = parity_semantic_all and parity_numeric_all
    bitwise_all = all(r["parity_bitwise"] in (True, "") for r in rows)
    manifest = {"config": cfg.source, "config_text": cfg.text, "git_revision": _git_revision(),
                "started": started.isoformat(),
                "finished": datetime.now(timezone.utc).isoformat(), "environment": environment(),
                "threads_per_process": cfg.threads, "numeric_tol": SWEEP_NUMERIC_TOL, "crossover": cross,
                "parity_semantic_all": parity_semantic_all, "parity_numeric_all": parity_numeric_all,
                "parity_all": parity_all, "bitwise_all": bitwise_all,
                "skipped": [f"workers {w} > cpu_count {os.cpu_count()}" for w in cfg.workers
                            if w > (os.cpu_count() or 1)],
                "notes": "Dask threads share one process: Polars pool pinned to the configured threads for the whole "
                         "process; Dask processes pin each worker. Fits run serially in every arm (date order)."}
    (out / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return {"command": "sweep", "out_dir": str(out), "runs": len(rows), "crossover": cross,
            "parity_semantic_all": parity_semantic_all, "parity_numeric_all": parity_numeric_all,
            "parity_all": parity_all, "bitwise_all": bitwise_all}


def _write(path: Path, rows: list[dict], fields) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    spec_path = Path(sys.argv[1])
    result = run_cell(json.loads(spec_path.read_text()))
    spec_path.with_suffix(".result.json").write_text(json.dumps(result))
