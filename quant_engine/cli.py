"""One CLI for YAML jobs, alpha submissions, registry maintenance and read-only guides.

python -m quant_engine <command> [<action>] -c <yaml> [--date D | --start D --end D] [--dry-run]
Exit codes: 0 ok, 1 run failed or acceptance rows failed, 2 invalid config.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from .config import ConfigError, read_yaml
from .owned import NotOwned
from .registry import COMMANDS as REGISTRY
from .utils import fallback_logging

COMMANDS = {name: spec.help for name, spec in REGISTRY.items()}
ACTIONS = {name: spec.actions for name, spec in REGISTRY.items() if spec.actions}


def parser() -> argparse.ArgumentParser:
    epilog = (
        "Agent hints: run `python -m quant_engine guide [commands|configs|regions|specs|dictionary|layers|sizing]`, "
        "use --dry-run to validate YAML, and see .agents/skills/longtable-ops/SKILL.md."
    )
    top = argparse.ArgumentParser(
        prog="python -m quant_engine",
        description=__doc__.splitlines()[0],
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = top.add_subparsers(dest="command", required=True)
    for name, spec in REGISTRY.items():
        p = sub.add_parser(
            name,
            help=spec.help,
            description=spec.help,
            epilog=spec.epilogue or epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        if spec.actions:
            if name == "mock":
                p.add_argument("action", nargs="?", choices=spec.actions)
            elif name == "guide":
                p.add_argument("action", nargs="?", default=spec.actions[0], choices=spec.actions)
            else:
                p.add_argument("action", choices=spec.actions)
        if spec.needs_config:
            p.add_argument("-c", "--config", required=not spec.config_actions, type=Path, help="YAML config")
        p.add_argument("--dry-run", action="store_true", help="validate the config/args and run nothing")
        if spec.add_args is not None:
            spec.add_args(p)
        if name == "multivalue":
            p.add_argument("--date", type=date.fromisoformat, help="daily: use_day to update (YYYY-MM-DD)")
        if name == "daily":
            p.add_argument("--date", required=True, type=date.fromisoformat, help="use_day to update (YYYY-MM-DD)")
        if name == "backfill":
            p.add_argument("--start", type=date.fromisoformat, help="first use_day (default: first of fixture)")
            p.add_argument("--end", type=date.fromisoformat, help="last use_day (default: last of fixture)")
    return top


def configure(args) -> tuple[object, Path | None]:
    """Return the validated request and an optional YAML run-record directory."""
    spec = REGISTRY[args.command]
    if spec.config_actions and (args.action in spec.config_actions) != (args.config is not None):
        raise ConfigError(f"{args.command}: -c is required only for {', '.join(spec.config_actions)}")
    return spec.configure(args)


@fallback_logging.operation()
def execute(args, cfg) -> dict:
    return REGISTRY[args.command].execute(args, cfg)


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
        payload = {"command": args.command, "action": getattr(args, "action", None), "valid": True}
        if getattr(args, "config", None) is not None:
            payload["config"] = str(args.config)
        print(json.dumps(payload, indent=2))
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
    if folder is None:
        print(json.dumps(summary, indent=2, default=str))
        return 0 if _succeeded(args.command, getattr(args, "action", None), summary) else 1
    path = record(folder, args, argv, summary, started)
    print(json.dumps({**summary, "run_record": str(path)}, indent=2, default=str))
    return 0 if _succeeded(args.command, getattr(args, "action", None), summary) else 1


if __name__ == "__main__":
    sys.exit(main())
