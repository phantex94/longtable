"""One CLI for every user operation; every parameter comes from the YAML given with -c.

python -m quant_engine <command> [<action>] -c <yaml> [--date D | --start D --end D] [--dry-run]
Each run prints a JSON summary and writes a run record (argv, YAML text, summary) under the
config's work folder. Exit codes: 0 ok, 1 run failed or acceptance rows failed, 2 invalid config.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from .config import ROOT, ConfigError, load, read_yaml
from .owned import NotOwned

COMMANDS = {
    "mock": "generate mock fixtures (mock/generate.py) listed in a mock config",
    "barra": "Barra case: residualize | dump | evaluate (configs/barra/*.yaml)",
    "ridge": "Ridge case: fit | infer | run (configs/ridge/*.yaml)",
    "pipeline": "combined chain Barra + Ridge L1 -> L2 -> L3 over every use_day (configs/pipeline/*.yaml)",
    "daily": "single-day incremental update of the chain (configs/pipeline/*.yaml, --date)",
    "backfill": "date range of the chain in Dask date shards (configs/pipeline/*.yaml, --start/--end)",
    "benchmark": "daily-update latency and Dask scaling at scale (configs/benchmark/*.yaml)",
    "sweep": "Ridge K sweep: single process vs Dask threads / processes per K (configs/sweep/*.yaml)",
    "acceptance": "all test_matrix items + results/ deliverables (configs/acceptance/*.yaml)",
    "access": "LT-003 data access: grid = A13 scale grid (configs/access/*.yaml)",
    "multivalue": "TC04 analyst EPS multi-value case: prepare | run | daily (--date) | latency (configs/multivalue/*.yaml)",
}
ACTIONS = {"barra": ("residualize", "dump", "evaluate"), "ridge": ("fit", "infer", "run"), "access": ("grid",),
           "multivalue": ("prepare", "run", "daily", "latency")}


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m quant_engine", description=__doc__.splitlines()[0])
    sub = top.add_subparsers(dest="command", required=True)
    for name, text in COMMANDS.items():
        p = sub.add_parser(name, help=text, description=text)
        if name in ACTIONS:
            p.add_argument("action", choices=ACTIONS[name])
        p.add_argument("-c", "--config", required=True, type=Path, help="YAML config")
        p.add_argument("--dry-run", action="store_true", help="validate the config and print it, run nothing")
        if name == "multivalue":
            p.add_argument("--date", type=date.fromisoformat, help="daily: use_day to update (YYYY-MM-DD)")
        if name == "daily":
            p.add_argument("--date", required=True, type=date.fromisoformat, help="use_day to update (YYYY-MM-DD)")
        if name == "backfill":
            p.add_argument("--start", type=date.fromisoformat, help="first use_day (default: first of fixture)")
            p.add_argument("--end", type=date.fromisoformat, help="last use_day (default: last of fixture)")
    return top


def _ridge_config(path: Path):
    from .ridge import load_config
    from .ridge.config import ConfigError as RidgeConfigError
    try:
        return load_config(path, base=ROOT)
    except RidgeConfigError as exc:
        raise ConfigError(str(exc)) from exc


def _ridge_fixture(cfg) -> None:
    """Generate the ridge fixture of a ridge config when it does not exist yet (base scenario)."""
    if not (cfg.fixture / "run_manifest.json").is_file():
        subprocess.run([sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "ridge", "--profile",
                        cfg.profile.profile, "--scenario", "base", "--out", str(cfg.fixture)],
                       cwd=ROOT, check=True, capture_output=True)


def configure(args) -> tuple[object, Path]:
    """Validated config object and the folder its run records go to."""
    if args.command == "barra":
        from .barra.config import load_config
        cfg = load_config(args.config)
        if args.action != "evaluate" and cfg.run is None:
            raise ConfigError(f"{args.config}: 'run' block required for barra {args.action}")
        return cfg, cfg.work_dir / "runs"
    if args.command == "ridge":
        cfg = _ridge_config(args.config)
        return cfg, cfg.out / "runs"
    if args.command == "access":
        from .access.bench import load_config
        try:
            return load_config(args.config), ROOT / "data" / "runs"
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"{args.config}: {exc}") from exc
    if args.command == "multivalue":
        from .multivalue.config import ConfigError as MultivalueConfigError, load_config as load_multivalue
        try:
            cfg = load_multivalue(args.config)
        except MultivalueConfigError as exc:
            raise ConfigError(str(exc)) from exc
        if args.action == "daily" and args.date is None:
            raise ConfigError("multivalue daily needs --date YYYY-MM-DD")
        if args.action == "latency" and cfg.latency is None:
            raise ConfigError(f"{args.config}: 'latency' block required for multivalue latency")
        return cfg, cfg.work_dir / "runs"
    case = {"daily": "pipeline", "backfill": "pipeline"}.get(args.command, args.command)
    cfg = load(args.config, case)
    if case == "acceptance" and cfg.results.resolve() != (ROOT / "results").resolve():
        return cfg, cfg.results / "runs"
    folder = {"mock": ROOT / "data" / "runs", "pipeline": getattr(cfg, "work_dir", None),
              "sweep": getattr(cfg, "work_dir", None),
              "benchmark": getattr(cfg, "work_dir", None), "acceptance": ROOT / "data" / "runs"}[case]
    return cfg, (folder / "runs" if case in ("pipeline", "benchmark", "sweep") else folder)


def execute(args, cfg) -> dict:
    if args.command == "mock":
        from .scale import generate_mock
        return generate_mock(cfg)
    if args.command == "barra":
        from .barra import pipeline
        if args.action == "evaluate":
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
        return pipeline.residualize(cfg) if args.action == "residualize" else pipeline.dump(cfg)
    if args.command == "ridge":
        from .ridge.lab import lab_from_config, run_fits, run_infer, run_l1, run_pipeline
        _ridge_fixture(cfg)
        if args.action == "run":
            return run_pipeline(cfg)
        lab = lab_from_config(cfg)
        if args.action == "fit":
            return {"command": "ridge fit", "l1": run_l1(lab, lab.use_days), "fit": run_fits(lab, lab.use_days)}
        out = run_infer(lab, lab.use_days)
        return {"command": "ridge infer", "book_reads": len(out["book_reads"]), "opens": out["opens"]}
    if args.command == "access":
        from .access.bench import run_grid
        summary = run_grid(cfg, ["-m", "quant_engine", "access", "grid", "-c", str(args.config)])
        return {k: summary[k] for k in ("rows_by_status", "cells_measured", "outputs_equal_all_measured")
                if k in summary}
    if args.command == "multivalue":
        from .multivalue import latency, pipeline as mv
        if args.action == "prepare":
            return mv.prepare(cfg)
        if args.action == "run":
            return mv.run(cfg)
        if args.action == "daily":
            return mv.daily(cfg, args.date)
        return latency.run_latency(cfg)
    if args.command in ("pipeline", "daily", "backfill"):
        from . import chain
        if args.command == "pipeline":
            return chain.run(cfg)
        if args.command == "daily":
            return chain.daily(cfg, args.date)
        return chain.backfill(cfg, args.start, args.end)
    if args.command == "sweep":
        from .ridge.sweep import run_sweep
        return run_sweep(cfg)
    if args.command == "benchmark":
        from .benchmark import run_benchmark
        return run_benchmark(cfg)
    from .acceptance import run_acceptance
    return run_acceptance(cfg)


def record(folder: Path, args, argv: list[str], summary: dict, started: datetime) -> Path:
    """Run record: command line, the YAML text as given, and the summary."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{args.command}-{started.strftime('%Y%m%dT%H%M%S%fZ')}-pid{os.getpid()}.json"
    path = folder / name
    path.write_text(json.dumps({"argv": ["python", "-m", "quant_engine", *argv], "started": started.isoformat(),
                                "finished": datetime.now(timezone.utc).isoformat(), "config_file": str(args.config),
                                "config_text": read_yaml(args.config)[1], "summary": summary}, indent=2, default=str))
    return path


def _succeeded(command: str, action: str | None, summary: dict) -> bool:
    """True unless the command summary reports a failed acceptance, parity, numeric, or grid check."""
    for key in ("all_pass", "parity_ok", "parity_all", "parity_numeric_all", "numeric_tolerance_pass", "passed", "ok"):
        if summary.get(key) is False:
            return False
    if command == "access" and action == "grid":
        counts = summary.get("rows_by_status") or {}
        if counts.get("FAILED", 0) or counts.get("TIMEOUT", 0):
            return False
        if summary.get("cells_measured", 0) <= 0 or summary.get("outputs_equal_all_measured") is False:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    try:
        cfg, folder = configure(args)
    except ConfigError as exc:
        print(json.dumps({"refusal": "invalid_config", "error": str(exc)}), file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps({"command": args.command, "action": getattr(args, "action", None), "valid": True,
                          "config": str(args.config)}, indent=2))
        return 0
    started = datetime.now(timezone.utc)
    try:
        summary = execute(args, cfg)
    except ConfigError as exc:
        print(json.dumps({"refusal": "invalid_request", "error": str(exc)}), file=sys.stderr)
        return 2
    except NotOwned as exc:
        print(json.dumps({"refusal": "not_owned", "error": str(exc)}), file=sys.stderr)
        return 2
    summary = summary if isinstance(summary, dict) else {"result": summary}
    path = record(folder, args, argv, summary, started)
    print(json.dumps({**summary, "run_record": str(path)}, indent=2, default=str))
    return 0 if _succeeded(args.command, getattr(args, "action", None), summary) else 1


if __name__ == "__main__":
    sys.exit(main())
