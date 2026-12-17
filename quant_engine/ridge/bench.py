"""Measured ridge timings (R0..R4) from one YAML config; each timed run is one row, nothing is estimated.

R0 raw reference refit, R1 streamed window Gram, R2 cold pipeline (L1 + J_t + fits + infer),
R3 warm refit from cached J_t, R4 Dask date shards; warm-up runs are dropped. Unmeasured fields stay blank.
"""
from __future__ import annotations

import importlib.util
import resource
import shutil
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from ..api import OutputStore, Status, resolve_training_day
from .kernel import WindowState, canonical_reduce, daily_gram, solve_ridge
from .lab import (CHECKPOINT, L1_ALT, L1_PV, STATS, _contribution_from, io_counts, lab_from_config, run_fits,
                  run_infer, run_l1, run_sharded)

ROOT = Path(__file__).resolve().parents[2]
RSS_NOTE = "peak_rss_per_worker_mb = process high-water mark since start (ru_maxrss), not per path"


def _reference():
    spec = importlib.util.spec_from_file_location("ridge_bench_reference", ROOT / "reference" / "oracles.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def threads() -> dict:
    """Actual thread pools of this process (BLAS via threadpoolctl, Polars)."""
    from threadpoolctl import threadpool_info
    return {"blas": [(p.get("internal_api"), p.get("num_threads")) for p in threadpool_info()],
            "polars": pl.thread_pool_size()}


def _fits(lab):
    """(series, checkpoint receipt) of every committed fit, in anchor order."""
    return sorted(((r.output_group, r) for r in lab.ridge_store.receipts(CHECKPOINT)), key=lambda x: (x[0], x[1].use_day))


def _ckpt(lab, receipt) -> pl.DataFrame:
    return lab.ridge_store.read(receipt)


def _raw_rows(lab, eng, ck):
    """Re-read the frozen raw rows of every used day of one checkpoint (no J cache)."""
    fit_cutoff = lab.calendar.cutoff(date.fromisoformat(ck.diagnostics["attempt_day"]))
    for t in _ckpt(lab, ck)["sample_days"][0].to_list():
        day = date.fromisoformat(t)
        feat = lab.calendar.next_td(day, 1)
        plans = tuple(eng.planner.resolve(n, feat) for n in (L1_PV, L1_ALT))
        need = resolve_training_day(day, lab.cfg.inputs.label, lab.cfg.inputs.weight, eng.catalog, lab.calendar,
                                    fit_cutoff, feature_plans=plans)
        yield lab.training_rows(eng, need, feat)


def _status_counts(out: Path) -> tuple[int, int]:
    receipts = OutputStore(out / "alpha").receipts()
    return (sum(r.status == Status.FALLBACK for r in receipts), sum(r.status == Status.QUARANTINED for r in receipts))


def _row(cfg, path, rep, elapsed, *, io=None, out=None, **extra) -> dict:
    p = cfg.profile
    fallback, quarantine = _status_counts(out) if out is not None else ("", "")
    io = io or {}
    opens = io.get("opens", {})
    return {"case": "ridge", "path": path, "profile": p.profile, "scenario": cfg.fixture.name, "repeat": rep,
            "r_or_k": p.k, "mode": ",".join(s.name for s in cfg.series), "rolling_L": p.rolling_l,
            "elapsed_ms": round(elapsed, 3), "peak_rss_per_worker_mb": round(_rss_mb(), 1),
            "parquet_opens": sum(v for k, v in opens.items() if k != "integrity") if io else "",
            "logical_bytes_read": io.get("logical_bytes", ""), "bytes_method": "file size of each opened partition"
            if io else "", "fallback_count": fallback, "quarantine_count": quarantine, **extra}


def bench(cfg, scratch: Path) -> list[dict]:
    """Run every configured path warmup_runs + repetitions times; return one row per timed run."""
    opts = cfg.bench
    ref = _reference()
    rows = []
    base_out = scratch / "bench_base"
    shutil.rmtree(base_out, ignore_errors=True)
    base = lab_from_config(replace(cfg, out=base_out))
    run_l1(base, base.use_days)
    run_fits(base, base.use_days)
    fits = _fits(base)
    lam = {s.name: s.lam for s in base.series}
    pools = threads()
    for rep in range(opts.warmup_runs + opts.repetitions):
        timed, n = rep >= opts.warmup_runs, rep - opts.warmup_runs
        note = f"threads {pools}; {RSS_NOTE}"
        if "R2_cold_pipeline" in opts.paths:
            out = scratch / f"r2_{rep}"
            shutil.rmtree(out, ignore_errors=True)
            lab = lab_from_config(replace(cfg, out=out))
            t0 = time.perf_counter()
            io_l1 = run_l1(lab, lab.use_days)
            t1 = time.perf_counter()
            io_fit = run_fits(lab, lab.use_days)
            t2 = time.perf_counter()
            io_inf = run_infer(lab, lab.use_days)
            t3 = time.perf_counter()
            opens = {k: io_l1["opens"].get(k, 0) + io_fit["opens"].get(k, 0) + io_inf["opens"].get(k, 0)
                     for k in {*io_l1["opens"], *io_fit["opens"], *io_inf["opens"]}}
            io = {"opens": opens, "logical_bytes": io_l1["logical_bytes"] + io_fit["logical_bytes"]
                  + io_inf["logical_bytes"]}
            if timed:
                rows.append(_row(cfg, "R2_cold_pipeline", n, (t3 - t0) * 1e3, io=io, out=out, cold_warm="cold",
                                 daily_stats_prepared=len(lab.ridge_store.receipts(STATS)),
                                 raw_day_reads=opens.get("train_label", 0), cache_hits=io_fit["cache_hits"],
                                 scan_ms=round((t1 - t0) * 1e3, 3), gram_ms=round((t2 - t1) * 1e3, 3),
                                 merge_ms=round(sum(x["merge_ms"] for x in lab.timings), 3),
                                 canonical_ms=round(sum(x["canonical_ms"] for x in lab.timings), 3),
                                 solve_ms=round(sum(x["solve_ms"] for x in lab.timings), 3),
                                 infer_ms=round((t3 - t2) * 1e3, 3), dates=len(lab.use_days), workers=1,
                                 notes="scan_ms = L1 lane; gram_ms = fit lane incl. J_t prepare from raw; "
                                       "raw_day_reads = label partitions read for J_t; " + note))
            shutil.rmtree(out, ignore_errors=True)
        if "R3_warm_refit" in opts.paths:
            k = base.cfg.k
            t0 = time.perf_counter()
            merge = canon = solve = 0.0
            hits = 0
            for series in sorted({s for s, _ in fits}):
                state = WindowState(k)
                for _, ck in (f for f in fits if f[0] == series):
                    keys = _ckpt(base, ck)["contribution_keys"][0].to_list()
                    items = [_contribution_from(base.ridge_store.read(base.ridge_store.receipt(
                        base.cfg.spec_id, key, ck.snapshot, STATS)), k) for key in keys]
                    hits += len(items)
                    a = time.perf_counter()
                    state.update(items)
                    b = time.perf_counter()
                    s = canonical_reduce(items, k)
                    c = time.perf_counter()
                    solve_ridge(s, lam[series])
                    d = time.perf_counter()
                    merge, canon, solve = merge + b - a, canon + c - b, solve + d - c
            if timed:
                rows.append(_row(cfg, "R3_warm_refit", n, (time.perf_counter() - t0) * 1e3, cold_warm="warm",
                                 raw_day_reads=0, cache_hits=hits, merge_ms=round(merge * 1e3, 3),
                                 canonical_ms=round(canon * 1e3, 3), solve_ms=round(solve * 1e3, 3), workers=1,
                                 notes=f"{len(fits)} fits from the Parquet J_t cache; merge/canonical/solve summed "
                                       f"over fits; elapsed includes cache reads; " + note))
        for path in ("R0_raw_reference_refit", "R1_stream_window_gram"):
            if path not in opts.paths:
                continue
            eng = base.engine()
            t0 = time.perf_counter()
            days_read = 0
            for series, ck in fits:
                parts = list(_raw_rows(base, eng, ck))
                days_read += len(parts)
                if path == "R0_raw_reference_refit":
                    x = np.concatenate([p[0] for p in parts])
                    y = np.concatenate([p[1] for p in parts])
                    w = np.concatenate([p[2] for p in parts])
                    ref.raw_ridge(x, y, w, lam[series])
                else:
                    solve_ridge(sum(daily_gram(*p)[0] for p in parts), lam[series])
            if timed:
                rows.append(_row(cfg, path, n, (time.perf_counter() - t0) * 1e3, io=io_counts(eng),
                                 cold_warm="raw", raw_day_reads=days_read, workers=1,
                                 notes=f"{len(fits)} refits re-read every used window day; L1 from the committed "
                                       f"store; " + note))
        if "R4_dask_sharded" in opts.paths:
            for workers in opts.workers:
                out = scratch / f"r4_{rep}_w{workers}"
                shutil.rmtree(out, ignore_errors=True)
                lab = lab_from_config(replace(cfg, out=out))
                t0 = time.perf_counter()
                run_sharded(lab, workers=workers, shard_days=cfg.run.shard_days, seed=cfg.run.seed + rep,
                            scheduler=cfg.run.scheduler)
                if timed:
                    rows.append(_row(cfg, "R4_dask_sharded", n, (time.perf_counter() - t0) * 1e3, out=out,
                                     workers=workers, shard_days=cfg.run.shard_days, cold_warm="cold",
                                     dates=len(lab.use_days), notes=f"scheduler={cfg.run.scheduler}; " + note))
                shutil.rmtree(out, ignore_errors=True)
    return rows


def summary(rows: list[dict]) -> list[dict]:
    """P50 / P95 / min / max of elapsed_ms per path and worker count."""
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r["path"], r.get("workers", "")), []).append(float(r["elapsed_ms"]))
    return [{"path": p, "workers": w, "runs": len(v), "p50_ms": float(np.percentile(v, 50)),
             "p95_ms": float(np.percentile(v, 95)), "min_ms": min(v), "max_ms": max(v)}
            for (p, w), v in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1])))]
