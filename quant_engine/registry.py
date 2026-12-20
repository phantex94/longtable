"""CLI command adapters. Load each case only when the command needs it."""
from __future__ import annotations

import subprocess
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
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
    configure: Callable[[Namespace], tuple[object, Path | None]] = _shared_config
    actions: tuple[str, ...] = ()
    epilogue: str = ""
    needs_config: bool = True
    add_args: Callable[[ArgumentParser], None] | None = None


_HINT = "Next: use --dry-run to validate YAML, `guide` for index/sizing, or .agents/skills/longtable-ops/SKILL.md."


def _flags(p: ArgumentParser, *specs) -> None:
    for name, kw in specs:
        p.add_argument(name, **kw)


def _mock_config(args):
    if args.action != "dataset":
        if args.config is None:
            raise ConfigError("mock requires -c <yaml> or 'mock dataset --region <R> --out <dir>'")
        return _shared_config(args)
    from .utils.config import load_region
    spec = load_region(args.region)
    if args.out is None or args.days < 3 or args.tickers <= spec.barra.factor_count:
        raise ConfigError("mock dataset needs --out, --days>=3 and --tickers>factor_count")
    return {"out": args.out, "region": spec.region, "days": args.days, "tickers": args.tickers}, None


def _mock(args, cfg):
    if args.action == "dataset":
        from .ams import generate_mock_dataset
        return generate_mock_dataset(**cfg)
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
    if args.action == "submit":
        from .ams import STATUSES
        from .utils.config import load_region
        if args.alpha is None or args.backend is None or not args.owner or args.status not in STATUSES:
            raise ConfigError("alpha submit requires --alpha, --backend, --owner and valid --status")
        load_region(args.backend / "region.yaml")
        return {"alpha_json": args.alpha, "backend": args.backend, "owner": args.owner,
                "status": args.status, "index_path": args.index}, None
    if args.config is None:
        raise ConfigError("alpha check requires -c <yaml>")
    from .eval.alpha_check import load_config
    cfg = load_config(args.config)
    return cfg, cfg.work_dir / "runs"


def _alpha(args, cfg):
    from .ams import submit_alpha
    from .eval.alpha_check import run_check
    return submit_alpha(**cfg) if args.action == "submit" else run_check(cfg)


def _prod_config(args):
    from .ams import load_prod_config
    cfg = load_prod_config(args.config)
    if args.action == "daily" and args.date is None:
        raise ConfigError("prod daily needs --date YYYY-MM-DD")
    return cfg, cfg.work_dir / "runs"


def _prod(args, cfg):
    from .ams import run_prod
    return run_prod(cfg, args.action, day=args.date, start=args.start, end=args.end)


def _access_config(args):
    if args.action == "workload":
        from .eval.access.workload import load_config
        cfg = load_config(args.config)
        return cfg, cfg.work_dir / "runs"
    from .eval.access.bench import load_config
    return load_config(args.config), ROOT / "data" / "runs"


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


def _guide_config(args):
    if args.action == "regions" and args.dry_run:
        from .eval.guide import regions_guide
        regions_guide()
    return None, None


def _guide_args(p: ArgumentParser) -> None:
    from .eval.guide import add_sizing_args
    add_sizing_args(p)


def _guide(args, cfg):
    from .eval.guide import run_guide
    return run_guide(args, COMMANDS)


COMMANDS = {
    "guide": Command("read-only index: commands | configs | regions | layers | sizing (no -c required)",
                     _guide, _guide_config, ("commands", "configs", "regions", "layers", "sizing"),
                     epilogue=f"Examples: guide commands | guide configs | guide regions | guide layers | guide sizing --ram-gb 32\n{_HINT}",
                     needs_config=False, add_args=_guide_args),
    "alpha": Command("check or submit an alpha (check -c <yaml> | submit --alpha ... --backend ... --owner ...)",
                     _alpha, _alpha_config, ("check", "submit"),
                     epilogue=f"Config: configs/alpha/check_tiny.yaml (keys: fixture, start, end, raw_budget_mb, alpha)\n{_HINT}",
                     needs_config=False,
                     add_args=lambda p: _flags(p, ("-c", {"dest": "config", "type": Path}), ("--alpha", {"type": Path}),
                                               ("--backend", {"type": Path}), ("--owner", {}), ("--status", {"default": "submitted"}), ("--index", {"type": Path}))),
    "mock": Command("generate mock fixtures (-c <yaml>) or regional dataset.json (mock dataset --region R --out DIR)",
                    _mock, _mock_config,
                    epilogue=f"Config: configs/mock/tiny.yaml (keys: fixtures)\n{_HINT}",
                    needs_config=False,
                    add_args=lambda p: _flags(p, ("action", {"nargs": "?", "choices": ("dataset",)}), ("-c", {"dest": "config", "type": Path}),
                                              ("--region", {"default": "JP"}), ("--out", {"type": Path}), ("--days", {"type": int, "default": 8}), ("--tickers", {"type": int, "default": 80}))),
    "prod": Command("AMS production runner: plan | daily (--date) | backfill (--start/--end) (configs/prod/*.yaml)",
                    _prod, _prod_config, ("plan", "daily", "backfill"),
                    epilogue=f"Config: configs/prod/jp_tiny.yaml (keys: region, backend, manifest, dataset, work_dir)\n{_HINT}",
                    add_args=lambda p: _flags(p, ("--date", {"type": date.fromisoformat}), ("--start", {"type": date.fromisoformat}), ("--end", {"type": date.fromisoformat}))),
    "barra": Command("Barra case: residualize | dump | evaluate (configs/barra/*.yaml)",
                     _barra, _barra_config, ("residualize", "dump", "evaluate"),
                     epilogue=f"Config: configs/barra/tiny.yaml (keys: out_dir, work_dir, run.variant, run.path)\n{_HINT}"),
    "ridge": Command("Ridge case: fit | infer | run (configs/ridge/*.yaml)",
                     _ridge, _ridge_config, ("fit", "infer", "run"),
                     epilogue=f"Config: configs/ridge/tiny.yaml (keys: fixture, out, inputs, run.mode)\n{_HINT}"),
    "pipeline": Command("combined chain Barra + Ridge L1 -> L2 -> L3 over every use_day (configs/pipeline/*.yaml)",
                        _chain,
                        epilogue=f"Config: configs/pipeline/tiny.yaml (keys: work_dir, run.mode, run.read_mode)\n{_HINT}"),
    "daily": Command("single-day incremental update of the chain (configs/pipeline/*.yaml, --date)", _chain,
                     epilogue=f"Config: configs/pipeline/tiny.yaml with --date YYYY-MM-DD (single-process shared_day)\n{_HINT}"),
    "backfill": Command("date range of the chain in Dask date shards (configs/pipeline/*.yaml, --start/--end)",
                        _chain,
                        epilogue=f"Config: configs/pipeline/tiny.yaml (keys: run.workers, run.topology=contiguous)\n{_HINT}"),
    "benchmark": Command("daily-update latency and Dask scaling at scale (configs/benchmark/*.yaml)", _benchmark,
                         epilogue=f"Config: configs/benchmark/tiny.yaml (keys: layouts, workers, topology)\n{_HINT}"),
    "sweep": Command("Ridge K sweep: single process vs Dask threads / processes per K (configs/sweep/*.yaml)", _sweep,
                     epilogue=f"Config: configs/sweep/tiny.yaml (keys: k_sweep, workers, work_dir)\n{_HINT}"),
    "acceptance": Command("all test_matrix items + results/ deliverables (configs/acceptance/*.yaml)", _acceptance,
                          epilogue=f"Config: configs/acceptance/tiny.yaml (61/61 mandatory IDs; writes results/)\n{_HINT}"),
    "access": Command("LT-003 data access: grid = A13 scale grid, workload = Issue #5 TC-B1..B6 (configs/access/*.yaml)",
                      _access, _access_config, ("grid", "workload"),
                      epilogue=f"Configs: configs/access/grid_smoke.yaml | configs/access/workload_tiny.yaml\n{_HINT}"),
    "multivalue": Command("TC04 analyst EPS multi-value case: prepare | run | daily (--date) | latency "
                          "(configs/multivalue/*.yaml)", _multivalue, _multivalue_config,
                          ("prepare", "run", "daily", "latency"),
                          epilogue=f"Config: configs/multivalue/tiny.yaml (daily needs --date YYYY-MM-DD)\n{_HINT}"),
}
