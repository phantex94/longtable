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
    config_actions: tuple[str, ...] = ()


_HINT = "Next: use --dry-run to validate YAML, `guide` for index/sizing, or .agents/skills/longtable-ops/SKILL.md."


def _mock_config(args):
    if args.action == "dataset":
        from .eval.access.mock_dataset import load_config
        cfg = load_config(args.config)
        return cfg, cfg.work_dir / "runs"
    return _shared_config(args)


def _mock(args, cfg):
    if args.action == "dataset":
        from .eval.access.mock_dataset import generate
        return generate(cfg)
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


def _alpha_args(p: ArgumentParser) -> None:
    p.add_argument("--dataset", type=Path, help="read-only regional dataset.json")
    p.add_argument("--alpha-dir", type=Path, help="workspace alphas directory containing region folders")
    p.add_argument("--alpha", help="submit: workspace JSON file, promote: registered alpha ID")
    p.add_argument("--owner", help="submit: user namespace")
    p.add_argument("--backend", type=Path, help="regional backend directory")
    p.add_argument("--registry", type=Path, help="cross-region registry_index.json")
    p.add_argument("--status", choices=("staged", "approved", "deprecated"))
    p.add_argument("--eval-ref", help="external evaluation reference")
    p.add_argument("--eval-status", help="external evaluation status")


def _alpha_config(args):
    if args.action in ("submit", "promote"):
        if not args.alpha or not args.backend or not args.registry or args.alpha_dir:
            raise ConfigError(f"alpha {args.action} needs --alpha, --backend and --registry without --alpha-dir")
        return _registry_config(args)
    submission_flags = ("alpha", "owner", "backend", "registry", "status", "eval_ref", "eval_status")
    if any(getattr(args, k) is not None for k in submission_flags):
        raise ConfigError("submission flags require alpha submit or promote")
    from .eval.alpha_check import load_config
    cfg = load_config(args.config, dataset=args.dataset, alpha_dir=args.alpha_dir)
    if args.action == "run" and cfg.dataset is None:
        raise ConfigError("alpha run requires an alpha_workspace config with --dataset and --alpha-dir")
    return cfg, cfg.work_dir / "runs"


def _alpha(args, cfg):
    if args.action in ("submit", "promote"):
        return _registry(args, cfg)
    from .eval.alpha_check import run_check, run_workspace
    return run_check(cfg) if args.action == "check" else run_workspace(cfg)


def _registry_args(p: ArgumentParser) -> None:
    p.add_argument("--registry", type=Path, required=True, help="cross-region registry_index.json")
    p.add_argument("--backend", type=Path, required=True, action="extend", nargs="+", help="one directory per region")


def _registry_config(args):
    if args.dry_run:
        _registry(args, None)
    return None, None


def _registry(args, cfg):
    from .eval.ams.submission import update
    from .records import Refusal
    try:
        return update(args)
    except (OSError, ImportError, KeyError, AttributeError, SyntaxError, TypeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{args.registry}: {exc}") from exc


def _prod_args(p: ArgumentParser) -> None:
    p.add_argument("--date", type=date.fromisoformat, help="daily use_day")
    p.add_argument("--start", type=date.fromisoformat, help="first backfill use_day")
    p.add_argument("--end", type=date.fromisoformat, help="last backfill use_day")
    p.add_argument("--allow-staged", action="store_true", help="plan only: include staged versions")


def _prod_config(args):
    from .eval.ams.production import plan
    cfg = plan(args)
    return cfg, cfg.root / "runs"


def _prod(args, cfg):
    from .eval.ams.production import execute
    return execute(cfg, args.action)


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
    if args.store is not None and args.action not in ("specs", "dictionary"):
        raise ConfigError("--store belongs to guide specs or guide dictionary")
    if args.registry is not None and args.action != "dictionary":
        raise ConfigError("--registry belongs to guide dictionary")
    if args.action == "dictionary" and (args.store is None) == (args.registry is None):
        raise ConfigError("guide dictionary requires --store or --registry, exclusively")
    if args.tag is not None:
        if args.action != "dictionary" or args.tag.count("=") != 1:
            raise ConfigError("guide dictionary expects --tag facet=value")
        from .utils.taxonomy import normalize_tags
        facet, value = args.tag.split("=")
        normalize_tags({facet: value}, "--tag")
    if args.action == "regions" and args.dry_run:
        from .eval.guide import regions_guide
        regions_guide()
    return None, None


def _guide_args(p: ArgumentParser) -> None:
    from .eval.guide import add_sizing_args
    p.add_argument("--store", type=Path, help="specs or dictionary: directory containing receipts.jsonl")
    p.add_argument("--registry", type=Path, help="dictionary: cross-region registry_index.json")
    p.add_argument("--tag", metavar="facet=value", help="dictionary: match a controlled tag")
    add_sizing_args(p)


def _guide(args, cfg):
    from .eval.guide import run_guide
    return run_guide(args, COMMANDS)


COMMANDS = {
    "guide": Command("read-only index: commands | configs | regions | specs | dictionary | layers | sizing (no -c required)",
                     _guide, _guide_config, ("commands", "configs", "regions", "specs", "dictionary", "layers", "sizing"),
                     epilogue=f"Examples: guide commands | guide regions | guide specs --store store/alpha | "
                              f"guide dictionary --store store/alpha --tag horizon=daily | guide sizing --ram-gb 32\n{_HINT}",
                     needs_config=False, add_args=_guide_args),
    "alpha": Command("check, run, submit or promote a regional alpha",
                     _alpha, _alpha_config, ("check", "run", "submit", "promote"), add_args=_alpha_args,
                     config_actions=("check", "run"),
                     epilogue="Check: configs/alpha/check_tiny.yaml | check or run: configs/alpha/workspace_tiny.yaml "
                              "with --dataset and --alpha-dir\nSubmit: --alpha FILE --owner USER --backend DIR "
                              "--registry FILE [--dataset FILE] [--status staged|approved]\n"
                              f"Promote: --alpha ID --backend DIR --registry FILE --status approved|deprecated\n{_HINT}"),
    "registry": Command("sync the cross-region alpha index from one or more backends",
                        _registry, _registry_config, ("sync",), needs_config=False, add_args=_registry_args),
    "prod": Command("plan or run a regional production manifest",
                    _prod, _prod_config, ("plan", "daily", "backfill"), add_args=_prod_args,
                    epilogue=f"Config: configs/prod/tiny_jp.yaml | daily --date D | backfill [--start D --end D]\n{_HINT}"),
    "mock": Command("generate mock fixtures or a regional dataset", _mock, _mock_config, ("dataset",),
                    epilogue=f"Fixtures: configs/mock/tiny.yaml | dataset: configs/mock/dataset_tiny.yaml\n{_HINT}"),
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
