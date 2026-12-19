"""CLI command adapters. Load each case only when the command needs it."""
from __future__ import annotations

import subprocess
import sys
from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT, ConfigError, load


def _shared_config(args):
    case = "pipeline" if args.command in ("daily", "backfill") else args.command
    cfg = load(args.config, case)
    folder = ROOT / "data"
    if case == "acceptance":
        if cfg.results.resolve() != (ROOT / "results").resolve():
            folder = cfg.results
    elif case != "mock":
        folder = cfg.work_dir
    return cfg, folder / "runs"


@dataclass(frozen=True)
class Command:
    help: str
    execute: Callable[[Namespace, object], dict]
    configure: Callable[[Namespace], tuple[object, Path]] = _shared_config
    actions: tuple[str, ...] = ()


def _mock(args, cfg):
    from .scale import generate_mock
    return generate_mock(cfg)


def _barra_config(args):
    from .operators.barra.config import load_config
    cfg = load_config(args.config)
    if args.action != "evaluate" and cfg.run is None:
        raise ConfigError(f"{args.config}: 'run' block required for barra {args.action}")
    return cfg, cfg.work_dir / "runs"


def _barra(args, cfg):
    from .eval.barra import pipeline
    if args.action != "evaluate":
        return pipeline.residualize(cfg) if args.action == "residualize" else pipeline.dump(cfg)
    summary = pipeline.run_barra(cfg)
    parity = summary.get("parity", {})
    modes = {k: v for k, v in parity.items() if "semantic_exact" in v}
    parity_ok = bool(modes) and all(
        v["semantic_exact"] and v["mask_exact"] and v["receipts"] > 0
        and (k.startswith("sequential") or v["max_abs_diff"] <= 1e-12)
        for k, v in modes.items()
    )
    return {**{k: summary[k] for k in ("profile", "columns_published", "numeric_tolerance_pass",
                                       "route_totals")}, "parity_ok": parity_ok}


def _ridge_config(args):
    from .models.ridge.config import load_config
    cfg = load_config(args.config, base=ROOT)
    return cfg, cfg.out / "runs"


def _ridge(args, cfg):
    from .models.ridge.lab import lab_from_config, run_fits, run_infer, run_l1, run_pipeline
    if not (cfg.fixture / "run_manifest.json").is_file():
        subprocess.run([sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "ridge", "--profile",
                        cfg.profile.profile, "--scenario", "base", "--out", str(cfg.fixture)],
                       cwd=ROOT, check=True, capture_output=True)
    if args.action == "run":
        return run_pipeline(cfg)
    lab = lab_from_config(cfg)
    if args.action == "fit":
        return {"command": "ridge fit", "l1": run_l1(lab, lab.use_days), "fit": run_fits(lab, lab.use_days)}
    out = run_infer(lab, lab.use_days)
    return {"command": "ridge infer", "book_reads": len(out["book_reads"]), "opens": out["opens"]}


def _alpha_config(args):
    from .eval.alpha_check import load_config
    cfg = load_config(args.config)
    return cfg, cfg.work_dir / "runs"


def _alpha(args, cfg):
    from .eval.alpha_check import run_check
    return run_check(cfg)


def _access_config(args):
    if args.action == "workload":
        from .eval.access.workload import load_config
        cfg = load_config(args.config)
        return cfg, cfg.work_dir / "runs"
    from .eval.access.bench import load_config
    try:
        return load_config(args.config), ROOT / "data" / "runs"
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"{args.config}: {exc}") from exc


def _access(args, cfg):
    if args.action == "workload":
        from .eval.access.workload import run_workload
        return run_workload(cfg)
    from .eval.access.bench import run_grid
    summary = run_grid(cfg, ["-m", "quant_engine", "access", "grid", "-c", str(args.config)])
    return {k: summary[k] for k in ("rows_by_status", "cells_measured", "outputs_equal_all_measured")
            if k in summary}


def _multivalue_config(args):
    from .operators.multivalue.config import load_config
    cfg = load_config(args.config)
    if args.action == "daily" and args.date is None:
        raise ConfigError("multivalue daily needs --date YYYY-MM-DD")
    if args.action == "latency" and cfg.latency is None:
        raise ConfigError(f"{args.config}: 'latency' block required for multivalue latency")
    return cfg, cfg.work_dir / "runs"


def _multivalue(args, cfg):
    from .eval.multivalue import latency, pipeline
    if args.action == "prepare":
        return pipeline.prepare(cfg)
    if args.action == "run":
        return pipeline.run(cfg)
    if args.action == "daily":
        return pipeline.daily(cfg, args.date)
    return latency.run_latency(cfg)


def _chain(args, cfg):
    from . import chain
    if args.command == "pipeline":
        return chain.run(cfg)
    if args.command == "daily":
        return chain.daily(cfg, args.date)
    return chain.backfill(cfg, args.start, args.end)


def _sweep(args, cfg):
    from .eval.ridge.sweep import run_sweep
    return run_sweep(cfg)


def _benchmark(args, cfg):
    from .benchmark import run_benchmark
    return run_benchmark(cfg)


def _acceptance(args, cfg):
    from .acceptance import run_acceptance
    return run_acceptance(cfg)


COMMANDS = {
    "alpha": Command("check alpha PIT, equivalence, output quality and performance",
                     _alpha, _alpha_config, ("check",)),
    "mock": Command("generate mock fixtures (mock/generate.py) listed in a mock config", _mock),
    "barra": Command("Barra case: residualize | dump | evaluate (configs/barra/*.yaml)",
                     _barra, _barra_config, ("residualize", "dump", "evaluate")),
    "ridge": Command("Ridge case: fit | infer | run (configs/ridge/*.yaml)",
                     _ridge, _ridge_config, ("fit", "infer", "run")),
    "pipeline": Command("combined chain Barra + Ridge L1 -> L2 -> L3 over every use_day (configs/pipeline/*.yaml)",
                        _chain),
    "daily": Command("single-day incremental update of the chain (configs/pipeline/*.yaml, --date)", _chain),
    "backfill": Command("date range of the chain in Dask date shards (configs/pipeline/*.yaml, --start/--end)",
                        _chain),
    "benchmark": Command("daily-update latency and Dask scaling at scale (configs/benchmark/*.yaml)", _benchmark),
    "sweep": Command("Ridge K sweep: single process vs Dask threads / processes per K (configs/sweep/*.yaml)", _sweep),
    "acceptance": Command("all test_matrix items + results/ deliverables (configs/acceptance/*.yaml)", _acceptance),
    "access": Command("LT-003 data access: grid = A13 scale grid, workload = Issue #5 TC-B1..B5 (configs/access/*.yaml)",
                      _access, _access_config, ("grid", "workload")),
    "multivalue": Command("TC04 analyst EPS multi-value case: prepare | run | daily (--date) | latency "
                          "(configs/multivalue/*.yaml)", _multivalue, _multivalue_config,
                          ("prepare", "run", "daily", "latency")),
}
