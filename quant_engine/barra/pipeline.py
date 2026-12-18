"""Barra pipeline functions driven by one BarraConfig: fixtures, sequential B0..B3, Dask B4,
error / route tables, paired timings and parity. Every parameter comes from the config.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from ..access import FamilyRegistry
from ..api import Calendar, Catalog, Dag, Engine, OutputStore, Reason, Refusal, Status, frames_identical
from ..owned import mark
from ..runtime import partition_blocks
from .basis import Policy
from .config import ROOT, BarraConfig, Variant
from .evaluate import ERROR_FIELDS, evaluate_day
from .kernel import FactorCache
from .operator import ALPHA, EXPOSURE, OPERATOR_NAME, OPERATOR_VERSION, WEIGHT, BarraRunner, barra_spec

GROUP = "barra_residual"
FIXTURE_SPEC_FILE = "fixture_spec.json"
BARRA_DATASETS = (EXPOSURE, WEIGHT, ALPHA)
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "POLARS_MAX_THREADS")
ROUTE_FIELDS = ("variant", "path", "use_day", "status", "fallback_depth", "fallback_reason", "basis_route",
                "basis_rank", "axis_n", "alpha_rows", "alpha_outside_axis", "ortho_defect", "columns",
                "mask_groups", "factorizations", "factor_cache_hits", "direct", "complement", "svd",
                "high_precision", "empty", "exact_zero", "quarantine")
VOLATILE = ("commit_seq", "path")
DETAIL_ROWS_MAX = 20_000   # larger per-column error tables go to the gitignored work_dir, summary always committed


@dataclass
class RunResult:
    """One run of one path over all use_days of one fixture into one store."""
    path: str
    store: Path
    receipts: dict
    elapsed_ms: float
    stage_ms: dict
    reports: dict = field(default_factory=dict)
    kernel_runs: int = 0
    reads: int = 0
    logical_bytes: int = 0
    peak_rss_mb: float = 0.0
    basis_builds: int = 0


def peak_rss_mb() -> float:
    """Peak resident set of this process (ru_maxrss: bytes on macOS, KiB on Linux)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 2**10


def children_peak_rss_mb() -> float:
    """Peak resident set of the largest terminated child process (ru_maxrss)."""
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 2**10


def current_rss_mb() -> float:
    """Live resident set of this process right now (MB)."""
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def cluster_aggregate_rss_mb(client) -> float:
    """Simultaneous live resident set of driver + every active Dask worker process (MB)."""
    workers = client.run(current_rss_mb)
    return current_rss_mb() + sum(float(v) for v in workers.values())


def use_days(fixture: Path) -> list[date]:
    return [date.fromisoformat(d) for d in json.loads((fixture / "calendar.json").read_text())["output_use_days"]]


def _effective_coverage(config: BarraConfig, variant: Variant) -> float:
    default = config.shape.get("coverage", 0.83 if config.profile == "tiny" else 0.99)
    return float(default if variant.coverage is None else variant.coverage)


def expected_fixture_spec(config: BarraConfig, variant: Variant) -> dict:
    """Logical identity of one Barra mock fixture: generator, seed, shape, scenario, masks and registry."""
    lab = json.loads((ROOT / "config" / "lab.json").read_text())
    datasets = json.loads((ROOT / "config" / "datasets.json").read_text())["datasets"]
    families = {name: json.loads((ROOT / "config" / "families" / f"{name}.json").read_text())
                for name in BARRA_DATASETS}
    gen = ("mock/generate.py day writers via quant_engine/barra/pipeline.py"
           if config.days else "mock/generate.py")
    return {
        "generator": gen,
        "generator_version": lab["version"],
        "case": "barra",
        "profile": config.profile,
        "seed": config.seed,
        "shape": dict(config.shape),
        "scenario": variant.scenario,
        "masks": {"mask_case": variant.mask_case, "coverage": _effective_coverage(config, variant)},
        "registry": {"families": families, "datasets": {name: datasets[name] for name in BARRA_DATASETS}},
    }


def _fixture_base_name(config: BarraConfig, variant: Variant) -> str:
    return f"{config.profile}-{config.days}d-{variant.name}" if config.days else f"{config.profile}-{variant.name}"


def _is_empty_target(path: Path) -> bool:
    return not path.exists() or (path.is_dir() and not any(path.iterdir()))


def _fixture_matches(path: Path, config: BarraConfig, variant: Variant) -> bool:
    """Direct content check: reuse only when generator, seed, shape, scenario, masks and registry match."""
    spec = expected_fixture_spec(config, variant)
    req = (path / "run_manifest.json", path / "calendar.json", path / "partitions.jsonl", path / FIXTURE_SPEC_FILE)
    if not all(f.is_file() for f in req):
        return False
    try:
        manifest = json.loads(req[0].read_text())
        cal = json.loads(req[1].read_text())
        saved = json.loads(req[3].read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if saved != spec:
        return False
    shape = spec["shape"]
    if (manifest.get("status") != "complete" or manifest.get("case") != "barra"
            or manifest.get("seed") != spec["seed"] or manifest.get("profile_params") != shape
            or manifest.get("scenario") != spec["scenario"]
            or manifest.get("mask_case") != spec["masks"]["mask_case"]
            or manifest.get("coverage") != spec["masks"]["coverage"]):
        return False
    if not config.days and manifest.get("profile") != spec["profile"]:
        return False
    if len(cal.get("output_use_days") or []) != shape["days"]:
        return False
    return True


def _snapshot_candidates(config: BarraConfig, variant: Variant):
    base_name = _fixture_base_name(config, variant)
    root = config.work_dir / "fixtures"
    yield root / base_name
    cov_tag = f"-cov{_effective_coverage(config, variant):g}" if variant.coverage is not None else ""
    cand_base = f"{base_name}-{variant.scenario}-{variant.mask_case}{cov_tag}-seed{config.seed}"
    seq = 1
    while True:
        yield root / (cand_base if seq == 1 else f"{cand_base}-{seq}")
        seq += 1


def _resolve_existing_fixture(config: BarraConfig, variant: Variant) -> Path | None:
    """Find an already generated snapshot matching (generator, seed, shape, scenario, masks, registry)."""
    for i, cand in enumerate(_snapshot_candidates(config, variant)):
        if _fixture_matches(cand, config, variant):
            return cand
        if i > 0 and _is_empty_target(cand):
            return None
    return None


def _allocate_snapshot(config: BarraConfig, variant: Variant) -> tuple[Path, bool]:
    """Return (snapshot_dir, reused); never overwrite a mismatched fixture, allocate a sibling snapshot."""
    for cand in _snapshot_candidates(config, variant):
        if _is_empty_target(cand):
            return cand, False
        if _fixture_matches(cand, config, variant):
            return cand, True
    raise RuntimeError("unreachable")


def _generate_custom_days(out: Path, config: BarraConfig, variant: Variant, cov: float) -> None:
    """Generate a Barra fixture with config.days and config.seed using mock/generate.py day writers."""
    from ..scale import generator
    gen = generator()
    params = dict(config.shape)
    days = params["days"]
    cal = gen.trading_calendar(days + gen.LAB["mock"]["extra_calendar_sessions"], gen.LAB["mock"]["start_date"])
    archive = gen.Archive(out, cal, variant.scenario, False)
    try:
        for i in range(days):
            gen.make_barra_day(archive, i, params, config.seed, cov, variant.mask_case)
            gen.make_seasonal(archive, i, params, config.seed)
    finally:
        archive.close()
    (out / "calendar.json").write_text(json.dumps({
        "synthetic": True, "timezone": "+08:00", "cutoff_local": "08:30:00",
        "sessions": [d.isoformat() for d in cal], "raw_data_days": [d.isoformat() for d in cal[:days]],
        "output_use_days": [d.isoformat() for d in cal[1:days + 1]],
        "scheduled_seasonal_indices": list(range(0, days, 5))}, indent=1))
    (out / "run_manifest.json").write_text(json.dumps({
        "status": "complete", "case": "barra", "profile": config.profile, "profile_params": params,
        "seed": config.seed, "coverage": cov, "scenario": variant.scenario, "mask_case": variant.mask_case,
        "counts": archive.counts, "actual_data_kind": "synthetic", "generator_version": gen.LAB["version"],
        "generator": "mock/generate.py day writers via quant_engine/barra/pipeline.py"}, indent=1))


def fixture(config: BarraConfig, variant: Variant) -> Path:
    """Reuse an identical fixture or generate into a clean snapshot directory without overwriting mismatches."""
    target, reused = _allocate_snapshot(config, variant)
    if reused:
        return target
    if config.days:
        _generate_custom_days(target, config, variant, _effective_coverage(config, variant))
    else:
        cmd = [sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "barra", "--profile", config.profile,
               "--scenario", variant.scenario, "--mask-case", variant.mask_case, "--seed", str(config.seed),
               "--out", str(target)]
        if variant.coverage is not None:
            cmd += ["--coverage", str(variant.coverage)]
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    (target / FIXTURE_SPEC_FILE).write_text(json.dumps(expected_fixture_spec(config, variant), indent=2))
    mark(target)
    return target


def engine_for(fixture_root: Path, store: Path, runner: BarraRunner, shape: dict) -> Engine:
    reg = FamilyRegistry.load(ROOT / "config" / "families")
    spec = barra_spec(reg, runner, p=shape["p"], m=shape["m"], name=GROUP)
    return Engine(Catalog(fixture_root, reg), Calendar.from_json(fixture_root / "calendar.json"), Dag((spec,)),
                  OutputStore(store))


ROUTE_ARTIFACT = "barra_route"
ROUTE_COLUMNS = ("column", "group", "route", "n_valid", "rank", "cert_weighted", "cert_raw", "note")


def commit_routes(store: OutputStore, runner: BarraRunner, receipts: dict, snapshot: str) -> None:
    """Per-column route / rank / certificate of each computed day, committed next to its receipt (idempotent)."""
    import polars as pl
    items = []
    for day, rec in receipts.items():
        rep = runner.reports.get(day)
        if rep is None or rec.status not in (Status.FRESH, Status.QUARANTINED):
            continue
        frame = pl.DataFrame({c: [col[c] for col in rep.columns] for c in ROUTE_COLUMNS},
                             schema={"column": pl.Int64, "group": pl.Int64, "route": pl.String, "n_valid": pl.Int64,
                                     "rank": pl.Int64, "cert_weighted": pl.Float64, "cert_raw": pl.Float64,
                                     "note": pl.String})
        items.append((ROUTE_ARTIFACT, GROUP, day, frame, snapshot,
                      {"basis_identity": rep.basis_identity, "basis_route": rep.basis_route,
                       "basis_rank": rep.basis_rank, "path": rep.path}))
    if items:
        store.put_artifacts_batch(items)


def _bytes_read(catalog: Catalog) -> tuple[int, int]:
    """(partition reads, logical bytes of those files) from the catalog read log."""
    paths = {}
    for text in (catalog.root / "partitions.jsonl").read_text().splitlines():
        line = json.loads(text)
        if line.get("path"):
            paths[line["snapshot_id"]] = catalog.root / line["path"]
    reads = [sid for sid, purpose in catalog.read_log if purpose == "read"]
    return len(reads), sum(paths[s].stat().st_size for s in reads)


def _stage_sums(eng: Engine, runner: BarraRunner) -> dict:
    out = {"load_ms": 0.0, "kernel_ms": 0.0, "commit_ms": 0.0}
    for row in eng.stage_ms:
        for k in out:
            out[k] += row.get(k, 0.0)
    for rep in runner.reports.values():
        for k, v in rep.stage_ms.items():
            out[k] = out.get(k, 0.0) + v
    return out


def run_days(fixture_root: Path, store: Path, days: list[date], *, path: str, policy: Policy, shape: dict,
             keep_arrays: bool = False, cache: FactorCache | None = None,
             block_days: int | None = None) -> RunResult:
    """Run one path over `days` (in the given order) into `store` with block preload and commit_batch."""
    runner = BarraRunner(path=path, policy=policy, cache=cache, keep_arrays=keep_arrays)
    eng = engine_for(fixture_root, store, runner, shape)
    t0 = time.perf_counter()
    receipts: dict[str, object] = {}
    for blk in partition_blocks(days, block_days):
        if len(blk) > 1:
            eng.prepare_block(blk, (GROUP,))
        staged_days: list[str] = []
        staged_items = []
        try:
            for d in blk:
                d_iso = d.isoformat()
                try:
                    existing, staged = eng.stage_group(GROUP, d, fast=True, keep_block_frame=True)
                    if existing is not None:
                        receipts[d_iso] = existing
                    elif staged is not None:
                        staged_days.append(d_iso)
                        staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                tc = time.perf_counter()
                committed = eng.store.commit_batch(staged_items)
                eng.stage_ms.append({"alpha": GROUP, "day": staged_days[-1], "stage": "commit",
                                     "commit_ms": (time.perf_counter() - tc) * 1e3})
                for d_iso, rec in zip(staged_days, committed):
                    receipts[d_iso] = rec
        finally:
            eng.release_block()
    elapsed = (time.perf_counter() - t0) * 1e3
    commit_routes(eng.store, runner, receipts, eng.catalog.snapshot)
    reads, nbytes = _bytes_read(eng.catalog)
    return RunResult(path, store, receipts, elapsed, _stage_sums(eng, runner), runner.reports,
                     len(eng.kernel_runs), reads, nbytes, peak_rss_mb(), runner.basis_builds)


def run_block(fixture_root: str, store: str, days: list[str], path: str, policy: dict, shape: dict,
              block_days: int | None = None) -> dict:
    """Dask task: one date block in a worker; returns only small summaries, never arrays."""
    res = run_days(Path(fixture_root), Path(store), [date.fromisoformat(d) for d in days], path=path,
                   policy=Policy(**policy), shape=shape, block_days=block_days)
    counts = {}
    for rep in res.reports.values():
        for k, v in rep.counts.items():
            counts[k] = counts.get(k, 0) + v
    return {"days": days, "statuses": {d: r.status.value for d, r in res.receipts.items()},
            "elapsed_ms": res.elapsed_ms, "stage_ms": res.stage_ms, "kernel_runs": res.kernel_runs,
            "reads": res.reads, "logical_bytes": res.logical_bytes, "peak_rss_mb": res.peak_rss_mb,
            "current_rss_mb": current_rss_mb(), "basis_builds": res.basis_builds, "counts": counts,
            "pid": os.getpid()}


def blas_env(threads: int) -> dict:
    return {k: str(threads) for k in BLAS_ENV}


def start_cluster(workers: int, threads: int):
    """Local process cluster with BLAS / Polars threads pinned before workers import numpy."""
    from distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True, dashboard_address=None,
                           env=blas_env(threads), silence_logs=40)
    return cluster, Client(cluster)


def run_dask(client, fixture_root: Path, store: Path, *, shard_days: int, policy: Policy, shape: dict,
             path: str = "B3", block_days: int | None = None) -> tuple[float, list[dict]]:
    """B4: date blocks of `shard_days` sessions as independent tasks; returns wall ms and block summaries."""
    days = [d.isoformat() for d in use_days(fixture_root)]
    blocks = [days[i:i + shard_days] for i in range(0, len(days), shard_days)]
    t0 = time.perf_counter()
    futures = [client.submit(run_block, str(fixture_root), str(store), b, path, asdict(policy), shape,
                             block_days, pure=False)
               for b in blocks]
    out = client.gather(futures)
    wall = (time.perf_counter() - t0) * 1e3
    driver_peak = peak_rss_mb()
    sim_agg = cluster_aggregate_rss_mb(client)
    for b in out:
        b["driver_peak_rss_mb"] = driver_peak
        b["simultaneous_aggregate_rss_mb"] = sim_agg
    return wall, out


def compare_stores(a: Path, b: Path, *, across_paths: bool = False) -> dict:
    """Semantic exact (keys, statuses, provenance), mask exact, numeric max abs diff, bitwise.

    across_paths ignores operator_version, which names the path (B0..B3) by design.
    """
    volatile = VOLATILE + (("operator_version",) if across_paths else ())
    sa = {r.key: r for r in OutputStore(a).receipts("alpha")}
    sb = {r.key: r for r in OutputStore(b).receipts("alpha")}
    semantic = sa.keys() == sb.keys()
    mask = bitwise = True
    max_abs = 0.0
    for key in sorted(set(sa) & set(sb)):
        ra, rb = asdict(sa[key]), asdict(sb[key])
        if {k: v for k, v in ra.items() if k not in volatile} != {k: v for k, v in rb.items() if k not in volatile}:
            semantic = False
        if sa[key].path and sb[key].path:
            fa, fb = OutputStore(a).read(sa[key]), OutputStore(b).read(sb[key])
            if fa.columns != fb.columns or not fa["instrument_id"].equals(fb["instrument_id"]):
                semantic = False
                continue
            va, vb = fa.drop("use_day", "instrument_id").to_numpy(), fb.drop("use_day", "instrument_id").to_numpy()
            if not np.array_equal(np.isnan(va), np.isnan(vb)):
                mask = bitwise = False
                continue
            ok = ~np.isnan(va)
            if ok.any():
                max_abs = max(max_abs, float(np.abs(va[ok] - vb[ok]).max()))
            bitwise &= frames_identical(fa, fb)
        elif bool(sa[key].path) != bool(sb[key].path):
            semantic = False
    return {"receipts": len(sa), "semantic_exact": semantic, "mask_exact": mask, "max_abs_diff": max_abs,
            "bitwise_equal": bool(bitwise and semantic and mask)}


def _route_rows(variant: str, res: RunResult) -> list[dict]:
    rows = []
    for day, rec in res.receipts.items():
        rep = res.reports.get(day)
        row = dict.fromkeys(ROUTE_FIELDS, "")
        row.update(variant=variant, path=res.path, use_day=day, status=rec.status.value,
                   fallback_depth=rec.fallback_depth, fallback_reason=rec.fallback_reason or "")
        if rep is not None and rec.status in (Status.FRESH, Status.QUARANTINED):
            row.update(basis_route=rep.basis_route, basis_rank=rep.basis_rank, axis_n=rep.axis_n,
                       alpha_rows=rep.alpha_rows, alpha_outside_axis=rep.alpha_outside_axis,
                       ortho_defect=rep.ortho_defect, **{k: rep.counts.get(k, 0) for k in ROUTE_FIELDS[12:]})
        rows.append(row)
    return rows


def evaluate(config: BarraConfig) -> tuple[list[dict], list[dict]]:
    """Error table (each published column vs Q_I SVD and raw WLS) and route table, every variant x path."""
    errors, routes = [], []
    shape = config.shape
    for variant in config.variants:
        fx = fixture(config, variant)
        for path in config.evaluation_paths:
            store = config.work_dir / "stores" / f"eval-{config.profile}-{variant.name}-{path}"
            shutil.rmtree(store, ignore_errors=True)
            res = run_days(fx, store, use_days(fx), path=path, policy=config.policy, shape=shape, keep_arrays=True)
            routes += _route_rows(variant.name, res)
            for day, rec in res.receipts.items():
                if rec.status == Status.FRESH and day in res.reports:
                    errors += [{"variant": variant.name, **row} for row in evaluate_day(res.reports[day])]
    return errors, routes


def _timing_row(config: BarraConfig, *, path, mode, repeat, workers, shard_days, cold_warm, res=None,
                blocks=None, elapsed_ms=0.0, parity=None) -> dict:
    with (ROOT / "acceptance" / "timings_template.csv").open() as handle:
        fields_ = next(csv.reader(handle))
    shape = config.shape
    row = dict.fromkeys(fields_, "")
    row.update(case="barra", path=path, profile=config.profile, scenario="base", repeat=repeat, seed=config.seed,
               n=shape["n"], r_or_k=shape["p"], m=shape["m"], coverage=shape["coverage"],
               unique_masks=shape["mask_groups"], mode=mode, workers=workers,
               threads_per_worker=config.dask.threads_per_worker, shard_days=shard_days, cold_warm=cold_warm,
               basis_prepared="none" if path == "B0" else "per_day_in_process", daily_stats_prepared="n/a",
               dates=shape["days"],
               bytes_method="logical file size of partitions opened for read (no OS page-cache accounting)",
               elapsed_ms=round(elapsed_ms, 3), output_ref="work_dir store (rebuildable, not committed)",
               snapshot_id=f"mock barra {config.profile} base seed {config.seed}")
    if res is not None:
        st = res.stage_ms
        counts = {}
        for rep in res.reports.values():
            for k, v in rep.counts.items():
                counts[k] = counts.get(k, 0) + v
        _fill(row, st, counts, res.reads, res.logical_bytes, res.peak_rss_mb, res.peak_rss_mb, res.receipts)
    if blocks is not None:
        st, counts = {}, {}
        for b in blocks:
            for k, v in b["stage_ms"].items():
                st[k] = st.get(k, 0.0) + v
            for k, v in b["counts"].items():
                counts[k] = counts.get(k, 0) + v
        rss = {}
        for b in blocks:
            rss[b["pid"]] = max(rss.get(b["pid"], 0.0), b["peak_rss_mb"])
        statuses = {d: s for b in blocks for d, s in b["statuses"].items()}
        sim_agg = blocks[0].get("simultaneous_aggregate_rss_mb") if blocks else None
        driver_peak = blocks[0].get("driver_peak_rss_mb") if blocks else None
        agg_mb = sim_agg if sim_agg is not None else sum(rss.values())
        _fill(row, st, counts, sum(b["reads"] for b in blocks), sum(b["logical_bytes"] for b in blocks),
              max(rss.values()), agg_mb, statuses)
        rss_note = f"; worker_peaks_sum_mb={sum(rss.values()):.1f}"
        if driver_peak is not None:
            rss_note += f"; driver_peak_rss_mb={driver_peak:.1f}"
        if sim_agg is not None:
            rss_note += f"; simultaneous_aggregate_rss_mb={sim_agg:.1f}"
        row["notes"] = (f"{len(blocks)} blocks; kernel runs {sum(b['kernel_runs'] for b in blocks)} "
                        f"(fallback predecessors recomputed in-block are counted); stage ms summed over workers"
                        + rss_note)
    if parity is not None:
        row["parity_pass"] = str(parity["semantic_exact"] and parity["mask_exact"]).lower()
        row["notes"] = (row["notes"] + f"; bitwise_equal={parity['bitwise_equal']}; "
                        f"max_abs_diff={parity['max_abs_diff']:.3g}").lstrip("; ")
    return row


def _fill(row, st, counts, reads, nbytes, rss_one, rss_all, statuses):
    status_values = [s.value if hasattr(s, "value") else s for s in
                     (statuses.values() if isinstance(statuses, dict) else statuses)]
    row.update(scan_ms=round(st.get("load_ms", 0.0), 3), align_ms="in scan_ms (load_aligned_day)",
               basis_ms=round(st.get("basis_ms", 0.0), 3), gram_ms=round(st.get("gram_ms", 0.0), 3),
               rhs_ms=round(st.get("rhs_ms", 0.0), 3), solve_ms=round(st.get("solve_ms", 0.0), 3),
               verify_ms=round(st.get("verify_ms", 0.0), 3), write_ms=round(st.get("commit_ms", 0.0), 3),
               raw_day_reads=reads, parquet_opens=reads, logical_bytes_read=nbytes,
               cache_hits=counts.get("factor_cache_hits", 0), valid_rows="",
               route=";".join(f"{k}={counts[k]}" for k in ("direct", "complement", "svd", "high_precision",
                                                         "quarantine", "empty", "exact_zero") if counts.get(k)),
               peak_rss_per_worker_mb=round(rss_one, 1), peak_rss_aggregate_mb=round(rss_all, 1),
               fallback_count=status_values.count("FALLBACK"), quarantine_count=status_values.count("QUARANTINED"),
               failures=status_values.count("UNAVAILABLE"))


def benchmark(config: BarraConfig) -> tuple[list[dict], dict]:
    """Paired timings on the base fixture: sequential paths, then B4 over workers x shard_days; parity vs B3."""
    from threadpoolctl import threadpool_limits
    base = next(v for v in config.variants if v.scenario == "base" and v.mask_case == "shared")
    fx = fixture(config, base)
    days = use_days(fx)
    shape = config.shape
    rows, parity = [], {}
    stores = config.work_dir / "stores"
    runs = [("warmup", i) for i in range(config.timing.warmup_runs)] + \
           [("timed", i) for i in range(1, config.timing.repetitions + 1)]
    with threadpool_limits(config.dask.threads_per_worker):
        for kind, i in runs:
            for path in config.timing.paths:   # interleaved: each repetition runs every path once
                store = stores / f"time-{config.profile}-{path}-{kind}{i}"
                shutil.rmtree(store, ignore_errors=True)
                res = run_days(fx, store, days, path=path, policy=config.policy, shape=shape)
                rows.append(_timing_row(config, path=path, mode="sequential", repeat=f"{kind}{i}", workers=1,
                                        shard_days=len(days), cold_warm="cold_process_cache_os_cache_warm",
                                        res=res, elapsed_ms=res.elapsed_ms))
    reference = stores / f"time-{config.profile}-B3-timed1"
    for path in config.timing.paths:
        if path != "B3":
            parity[f"sequential_{path}_vs_B3"] = compare_stores(stores / f"time-{config.profile}-{path}-timed1",
                                                                reference, across_paths=True)
    restart = stores / f"restart-{config.profile}"
    shutil.rmtree(restart, ignore_errors=True)
    half = len(days) // 2
    run_days(fx, restart, days[:half], path="B3", policy=config.policy, shape=shape)   # first process stops
    run_days(fx, restart, days, path="B3", policy=config.policy, shape=shape)         # new process resumes
    parity["restart_vs_full"] = compare_stores(restart, reference)
    incremental = stores / f"incremental-{config.profile}"
    shutil.rmtree(incremental, ignore_errors=True)
    for d in days:
        run_days(fx, incremental, [d], path="B3", policy=config.policy, shape=shape)
    parity["incremental_vs_full"] = compare_stores(incremental, reference)
    for workers in config.dask.workers:
        if workers > (os.cpu_count() or 1):
            parity[f"dask_w{workers}"] = {"skipped": f"workers {workers} > cpu_count {os.cpu_count()}"}
            continue
        cluster, client = start_cluster(workers, config.dask.threads_per_worker)
        try:
            for shard in config.dask.shard_days:
                for kind, i in runs:
                    store = stores / f"dask-{config.profile}-w{workers}-s{shard}-{kind}{i}"
                    shutil.rmtree(store, ignore_errors=True)
                    wall, blocks = run_dask(client, fx, store, shard_days=shard, policy=config.policy, shape=shape,
                                            block_days=config.dask.block_days)
                    par = compare_stores(store, reference)
                    if kind == "timed" and i == 1:
                        parity[f"dask_w{workers}_s{shard}"] = par
                    rows.append(_timing_row(config, path="B4", mode="dask", repeat=f"{kind}{i}", workers=workers,
                                            shard_days=shard, cold_warm="cold_process_cache_os_cache_warm",
                                            blocks=blocks, elapsed_ms=wall, parity=par))
        finally:
            client.close()
            cluster.close()
    return rows, parity


def error_summary(errors: list[dict]) -> list[dict]:
    """Per variant x path x route: column count, max / p50 errors vs both references, rank disagreements."""
    groups: dict[tuple, list[dict]] = {}
    for e in errors:
        groups.setdefault((e["variant"], e["path"], e["route"]), []).append(e)
    out = []
    for (variant, path, route), rs in sorted(groups.items()):
        entry = {"variant": variant, "path": path, "route": route, "columns": len(rs)}
        for key in ("weighted_err_q_svd", "raw_err_q_svd", "weighted_err_raw_wls", "raw_err_raw_wls",
                    "q_orthogonality_rel", "raw_exposure_rel", "cert_weighted"):
            vals = np.array([float(r[key]) for r in rs if r[key] not in ("", None)])
            entry[f"{key}_max"] = float(vals.max()) if vals.size else ""
            entry[f"{key}_p50"] = float(np.median(vals)) if vals.size else ""
        entry["within_budget_q_svd"] = sum(r["within_budget_q_svd"] == "true" for r in rs)
        entry["within_budget_raw_wls"] = sum(r["within_budget_raw_wls"] == "true" for r in rs)
        entry["rank_disagreements"] = sum(r["rank_agreement"] == "false" for r in rs)
        out.append(entry)
    return out


def summarize(rows: list[dict]) -> list[dict]:
    """P50 / P95 of timed repetitions per (path, mode, workers, shard_days)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if str(r["repeat"]).startswith("timed"):
            groups.setdefault((r["path"], r["mode"], r["workers"], r["shard_days"]), []).append(r)
    out = []
    for (path, mode, workers, shard), rs in groups.items():
        entry = {"path": path, "mode": mode, "workers": workers, "shard_days": shard, "repetitions": len(rs)}
        for name in ("elapsed_ms", "scan_ms", "basis_ms", "gram_ms", "rhs_ms", "solve_ms", "verify_ms", "write_ms"):
            vals = np.array([float(r[name]) for r in rs])
            entry[f"{name}_p50"] = round(float(np.percentile(vals, 50)), 3)
            entry[f"{name}_p95"] = round(float(np.percentile(vals, 95)), 3)
        entry["peak_rss_aggregate_mb_max"] = max(float(r["peak_rss_aggregate_mb"]) for r in rs)
        out.append(entry)
    return out


def write_csv(path: Path, rows: list[dict], fields_: tuple | list | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields_ = list(fields_ or (rows[0].keys() if rows else ["empty"]))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields_)
        writer.writeheader()
        writer.writerows(rows)


def environment() -> dict:
    import importlib.metadata as md
    import psutil
    from threadpoolctl import threadpool_info
    versions = {}
    for name in ("numpy", "polars", "pyarrow", "dask", "distributed", "scipy", "mpmath", "pyyaml", "psutil"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return {"os": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "cpu": platform.processor(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1), "versions": versions,
            "blas": [p.get("internal_api") for p in threadpool_info()], "threadpools": threadpool_info()}


def evaluate_gates(errors: list[dict], policy: Policy) -> dict:
    """Tolerance gates over published columns: Q_I SVD, raw WLS where ranks agree, and raw risk exposure."""
    published = [e for e in errors if e["route"] not in ("QUARANTINE", "EMPTY")]
    gate_q = [e for e in published if e["within_budget_q_svd"] != "true"]
    gate_raw = [e for e in published if e["rank_agreement"] == "true" and e["within_budget_raw_wls"] != "true"]
    gate_raw_expo = [e for e in published if e.get("raw_exposure_rel") not in ("", None)
                     and float(e["raw_exposure_rel"]) > policy.weighted_budget]
    return {
        "columns_published": len(published),
        "published_outside_budget_or_mask_mismatch_q_svd": len(gate_q),
        "published_outside_budget_raw_wls_where_ranks_agree": len(gate_raw),
        "published_excess_raw_exposure": len(gate_raw_expo),
        "rank_disagreements_raw_vs_q": sum(1 for e in errors if e["rank_agreement"] == "false"),
        "numeric_tolerance_pass": not gate_q and not gate_raw and not gate_raw_expo,
    }


def run_barra(config: BarraConfig) -> dict:
    """Evidence run of one config: errors_summary / routes / timings / timings_summary CSVs, parity.json,
    bench_manifest.json in out_dir; per-column errors.csv in out_dir when small, else in work_dir."""
    started = datetime.now(timezone.utc)
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    errors, routes = evaluate(config)
    detail = out / "errors.csv" if len(errors) <= DETAIL_ROWS_MAX else config.work_dir / "errors.csv"
    if detail != out / "errors.csv":
        (out / "errors.csv").unlink(missing_ok=True)
    write_csv(detail, errors, ("variant", *ERROR_FIELDS))
    write_csv(out / "errors_summary.csv", error_summary(errors))
    write_csv(out / "routes.csv", routes, ROUTE_FIELDS)
    timings, parity = benchmark(config)
    write_csv(out / "timings.csv", timings)
    write_csv(out / "timings_summary.csv", summarize(timings))
    (out / "parity.json").write_text(json.dumps(parity, indent=2))
    published = [e for e in errors if e["route"] not in ("QUARANTINE", "EMPTY")]
    gates = evaluate_gates(errors, config.policy)
    skipped = sorted(k for k, v in parity.items() if "skipped" in v)
    summary = {
        "config": config.source, "profile": config.profile, "seed": config.seed, "started": started.isoformat(),
        "finished": datetime.now(timezone.utc).isoformat(), "environment": environment(),
        "columns_evaluated": len(errors),
        "max_weighted_err_q_svd": max((float(e["weighted_err_q_svd"]) for e in published
                                       if e["weighted_err_q_svd"] not in ("", None)), default=0.0),
        "max_raw_err_q_svd": max((float(e["raw_err_q_svd"]) for e in published
                                  if e["raw_err_q_svd"] not in ("", None)), default=0.0),
        "errors_detail_csv": str(detail), "errors_detail_rows": len(errors),
        **gates, "dask_configs_skipped": skipped,
        "route_totals": {k: sum(int(r[k] or 0) for r in routes) for k in ROUTE_FIELDS[12:]},
        "parity": parity}
    (out / "bench_manifest.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _operator_version(path: str) -> str:
    return f"{OPERATOR_NAME}@{OPERATOR_VERSION}-{path}"


def residualize(config: BarraConfig) -> dict:
    """CLI `barra residualize`: run.path over every use_day of run.variant into run.store (resumable)."""
    if config.run is None:
        raise ValueError(f"{config.source}: 'run' block required for barra residualize/dump")
    variant = next(v for v in config.variants if v.name == config.run.variant)
    fx = fixture(config, variant)
    res = run_days(fx, config.run.store, use_days(fx), path=config.run.path, policy=config.policy,
                   shape=config.shape, block_days=config.run.block_days)
    counts: dict[str, int] = {}
    for rec in res.receipts.values():
        counts[rec.status.value] = counts.get(rec.status.value, 0) + 1
    return {"command": "barra residualize", "variant": variant.name, "path": config.run.path,
            "output_group": GROUP, "snapshot": fx.name, "operator_version": _operator_version(config.run.path),
            "store": str(config.run.store), "use_days": len(res.receipts), "status_counts": counts,
            "elapsed_ms": round(res.elapsed_ms, 3), "stage_ms": {k: round(v, 3) for k, v in res.stage_ms.items()},
            "partition_reads": res.reads, "basis_builds": res.basis_builds}


def dump(config: BarraConfig) -> dict:
    """CLI `barra dump`: committed residuals of the requested (group, snapshot, version) as one Parquet."""
    import polars as pl
    if config.run is None:
        raise ValueError(f"{config.source}: 'run' block required for barra residualize/dump")
    variant = next(v for v in config.variants if v.name == config.run.variant)
    fx = _resolve_existing_fixture(config, variant)
    snapshot = fx.name if fx is not None else _fixture_base_name(config, variant)
    version = _operator_version(config.run.path)
    store = OutputStore(config.run.store)
    receipts = sorted(
        (r for r in store.receipts("alpha")
         if r.output_group == GROUP and r.snapshot == snapshot and r.operator_version == version),
        key=lambda r: r.use_day,
    )
    if not receipts:
        raise ValueError(f"{config.run.store}: no committed receipts for output_group={GROUP!r}, "
                         f"snapshot={snapshot!r}, operator_version={version!r}; run `barra residualize` first")
    days_seen = [r.use_day for r in receipts]
    if len(set(days_seen)) != len(days_seen):
        raise Refusal(Reason.CONTENT_CONFLICT, {"barra_dump": "duplicate_use_days", "output_group": GROUP,
                                                "snapshot": snapshot, "operator_version": version})
    frames = [store.read(r).with_columns(pl.lit(r.output_group).alias("output_group"),
                                         pl.lit(r.snapshot).alias("snapshot"),
                                         pl.lit(r.operator_version).alias("operator_version"),
                                         pl.lit(r.status.value).alias("status"),
                                         pl.lit(r.resolved_di).alias("resolved_di"),
                                         pl.lit(r.fallback_depth).alias("fallback_depth"))
              for r in receipts if r.path]
    values = pl.concat(frames) if frames else pl.DataFrame()
    if values.height:
        dups = int(values.select("use_day", "instrument_id").is_duplicated().sum())
        if dups:
            raise Refusal(Reason.INVALID_INPUT, {"barra_dump": "duplicate_keys", "duplicates": dups,
                                                 "output_group": GROUP, "snapshot": snapshot,
                                                 "operator_version": version})
    config.run.dump.parent.mkdir(parents=True, exist_ok=True)
    values.write_parquet(config.run.dump)
    table = pl.DataFrame([{"output_group": r.output_group, "snapshot": r.snapshot,
                           "operator_version": r.operator_version, "use_day": r.use_day, "status": r.status.value,
                           "resolved_di": r.resolved_di, "fallback_depth": r.fallback_depth,
                           "fallback_reason": r.fallback_reason, "rows": r.row_count,
                           "source_snapshots": ";".join(r.source_snapshots)} for r in receipts])
    receipts_path = config.run.dump.with_name(config.run.dump.stem + "_receipts.parquet")
    table.write_parquet(receipts_path)
    return {"command": "barra dump", "output_group": GROUP, "snapshot": snapshot, "operator_version": version,
            "store": str(config.run.store), "dump": str(config.run.dump),
            "receipts_file": str(receipts_path), "rows": values.height, "receipts": len(receipts)}
