"""Read-only CLI guide: compact JSON index of commands, configs, layers, and sizing."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from ..records import Refusal
from ..utils.config import READ_MODES, ROOT, ConfigError, load_regions, read_yaml
from ..utils.dictionary import DICTIONARY, read_dictionary
from ..utils.environment import blas_env
from ..utils.specs import SpecLedger

CONFIGS_DIR = ROOT / "configs"
COMMAND_OF_CASE = {
    "alpha_check": "alpha check",
    "alpha_workspace": "alpha check / run",
    "access_grid": "access grid",
    "access_workload": "access workload",
    "barra": "barra",
    "benchmark": "benchmark",
    "acceptance": "acceptance",
    "mock": "mock",
    "mock_dataset": "mock dataset",
    "multivalue": "multivalue",
    "pipeline": "pipeline / daily / backfill",
    "prod": "prod plan / daily / backfill",
    "ridge": "ridge",
    "sweep": "sweep",
}
LAYERS_SPEC = (
    {
        "layer": 0,
        "name": "Backbone",
        "owns": [
            "__init__", "access", "alignment", "api", "catalog", "owned",
            "planner", "profiling", "projection", "records", "runtime",
            "segmented", "storage", "temporal", "utils",
        ],
        "may_use": ["Backbone"],
    },
    {
        "layer": 1,
        "name": "Lifecycle",
        "owns": ["lifecycle"],
        "may_use": ["Backbone", "Lifecycle"],
    },
    {
        "layer": 2,
        "name": "Operators",
        "owns": ["operators/<name>"],
        "may_use": ["Backbone", "own operator package only (no lifecycle, no sibling operators/models)"],
    },
    {
        "layer": 2,
        "name": "Models",
        "owns": ["models/<name>"],
        "may_use": ["Backbone", "Lifecycle", "own model package only (no sibling models/operators)"],
    },
    {
        "layer": 3,
        "name": "Assembly and evaluation",
        "owns": [
            "__main__", "acceptance", "benchmark", "book", "chain", "cli",
            "config", "eval", "evidence", "registry", "report", "scale",
        ],
        "may_use": ["All layers"],
    },
)
LAYER_RULES = (
    "Imports point from caller to dependency; higher layers may use lower layers.",
    "Layer 2 sibling isolation: operators/<A> and models/<B> cannot import siblings.",
    "Layer 2 operators cannot import Layer 1 lifecycle.",
    "Alpha levels L1 -> L2 -> L3 describe same-day data flow and are independent of package layers.",
    "New top-level modules must be assigned a layer in tests/test_architecture_layers.py.",
)


def _shipped_configs() -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    if not CONFIGS_DIR.is_dir():
        return grouped
    for path in sorted(CONFIGS_DIR.glob("*/*.yaml")):
        if path.parent.name == "taxonomy":
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            raw, _ = read_yaml(path)
        except ConfigError:
            raw = {}
        case = raw.get("case")
        if case is None and path.parent.name == "access":
            key = "access grid"
        else:
            key = COMMAND_OF_CASE.get(case, path.parent.name)
        grouped.setdefault(key, []).append(rel)
    return dict(sorted(grouped.items()))


def commands_guide(registry: dict) -> dict:
    """Return a compact JSON catalog of every registered CLI command."""
    shipped = _shipped_configs()
    rows = []
    for name, spec in registry.items():
        if name == "access":
            configs = shipped.get("access grid", []) + shipped.get("access workload", [])
        elif name == "mock":
            configs = shipped.get("mock", []) + shipped.get("mock dataset", [])
        elif name in ("daily", "backfill", "pipeline"):
            configs = shipped.get("pipeline / daily / backfill", [])
        elif name == "alpha":
            configs = shipped.get("alpha check", []) + shipped.get("alpha check / run", [])
        elif name == "prod":
            configs = shipped.get("prod plan / daily / backfill", [])
        else:
            configs = shipped.get(name, [])
        rows.append({
            "command": name,
            "actions": list(spec.actions),
            "needs_config": spec.needs_config,
            "config_actions": list(spec.config_actions or (spec.actions if spec.needs_config else ())),
            "help": spec.help,
            "epilogue": spec.epilogue,
            "configs": configs,
        })
    return {
        "ok": True,
        "topic": "commands",
        "count": len(rows),
        "skill": ".agents/skills/longtable-ops/SKILL.md",
        "exit_codes": {"0": "ok", "1": "run or parity/acceptance failed", "2": "invalid config or refusal"},
        "commands": rows,
    }


def configs_guide() -> dict:
    """List shipped YAML configs under configs/ grouped by CLI command."""
    by_cmd = _shipped_configs()
    return {
        "ok": True,
        "topic": "configs",
        "root": "configs",
        "total_files": sum(len(v) for v in by_cmd.values()),
        "runnable_files": sum(len(v) for k, v in by_cmd.items() if k != "regions"),
        "by_command": by_cmd,
    }


def regions_guide() -> dict:
    """Index regional inputs and defaults without opening a catalog or a store."""
    rows = []
    for code, spec in load_regions(CONFIGS_DIR / "regions").items():
        b = spec.barra
        rows.append({**spec.trace, "config": f"configs/regions/{code}.yaml", "timezone": spec.timezone,
                     "calendar": spec.calendar, "cutoff_time": spec.cutoff_time, "symbol_master": spec.symbol_master,
                     "exposure_family": b.exposure_family, "weight_family": b.weight_family,
                     "basis_family": b.basis_family, "decomp_mode": b.decomp_mode, "bundle_mask": b.bundle_mask})
    return {"ok": True, "topic": "regions", "count": len(rows), "regions": rows}


def layers_guide() -> dict:
    """Return the 4-layer dependency contract and sibling-isolation rules."""
    return {
        "ok": True,
        "topic": "layers",
        "doc": "docs/ARCHITECTURE_LAYERS.md",
        "guard_test": "tests/test_architecture_layers.py",
        "layers": list(LAYERS_SPEC),
        "rules": list(LAYER_RULES),
        "entry_points_layer_3": ["access.bench.__main__", "access.parity.__main__"],
    }


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"guide sizing: --{name} must be an integer >= 1, got {value!r}")
    return value


def _check_positive_float(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"guide sizing: --{name} must be finite, got {value!r}")
    if (allow_zero and value < 0) or (not allow_zero and value <= 0):
        op = ">=" if allow_zero else ">"
        raise ConfigError(f"guide sizing: --{name} must be {op} 0, got {value!r}")
    return float(value)


def sizing_guide(
    *,
    tickers: int = 5000,
    days: int = 300,
    backdays: int = 120,
    alphas: int = 1,
    daily_fields: int = 10,
    kernel_ms: float = 80.0,
    ram_gb: float = 32.0,
    cores: int | None = None,
) -> dict:
    """Compute SOP worker count, raw cache budget, and execution topology."""
    tickers = _check_positive_int(tickers, "tickers")
    days = _check_positive_int(days, "days")
    backdays = _check_positive_int(backdays, "backdays")
    alphas = _check_positive_int(alphas, "alphas")
    daily_fields = _check_positive_int(daily_fields, "daily-fields")
    kernel_ms = _check_positive_float(kernel_ms, "kernel-ms", allow_zero=True)
    ram_gb = _check_positive_float(ram_gb, "ram-gb")
    cpu_cores = _check_positive_int(cores, "cores") if cores is not None else (os.cpu_count() or 1)

    ram_workers = max(1, math.floor(ram_gb / 2.0))
    workers = min(cpu_cores, ram_workers)
    single_window_mb = backdays * tickers * daily_fields * 8 / 1e6
    raw_budget_mb = max(256, math.ceil(2 * single_window_mb * 1.35))

    warnings: list[str] = [
        "Pin threads=1 in every worker (OMP/OPENBLAS/MKL/POLARS_MAX_THREADS=1) and call release_engine after each task.",
    ]
    if ram_gb < 4.0:
        warnings.append("Tight RAM (< 4 GB) constrains P=1 (2.0 GB reserved per worker; B5_heavy peaked at 1.76 GB).")

    is_time_parallel = days >= 20 and (alphas <= 10 or days >= alphas * 2)
    is_alpha_parallel = (not is_time_parallel) and alphas >= 2 and kernel_ms >= 5.0

    if is_time_parallel:
        scenario = "scenario_1_time_parallel"
        sub_space = ".agents/skills/longtable-ops/references/research-backfill.md"
        shards = min(workers, days)
        block_days = 20 if days < 60 else min(30, max(20, days // max(shards * 2, 1)))
        recommendation = {
            "mode": "time_parallel",
            "topology": "contiguous",
            "shards": shards,
            "tasks": shards,
            "processes": True,
            "block_days": block_days,
            "read_mode": READ_MODES[0],
            "workers": workers,
            "api": "backfill -c configs/pipeline/tiny.yaml / book.backfill(..., topology='contiguous')",
            "multi_output_note": "Consolidate correlated alpha variants into 1xK multi-output groups.",
        }
        warnings.append(
            "Anti-pattern: do NOT use cold small shards (measured 11.25x halo amplification vs 2.06x contiguous)."
        )
    elif is_alpha_parallel:
        scenario = "scenario_2a_alpha_parallel"
        sub_space = ".agents/skills/longtable-ops/references/daily-production.md"
        chunks = min(workers, alphas)
        recommendation = {
            "mode": "alpha_parallel",
            "topology": "alpha_parallel",
            "chunks": chunks,
            "tasks": chunks,
            "processes": True,
            "read_mode": READ_MODES[0],
            "workers": workers,
            "api": f"run_groups_dask(client, factory, groups, days, chunks={chunks}, read_mode='shared_day')",
            "multi_output_note": "Group co-reading alphas by Data Family before chunking into P tasks.",
        }
        warnings.append(
            "Anti-pattern: do NOT submit 1-alpha/task (measured 50x I/O amplification, 2.24x slower than single-process)."
        )
    else:
        scenario = "scenario_2b_single_process"
        sub_space = ".agents/skills/longtable-ops/references/daily-production.md"
        recommendation = {
            "mode": "single_process",
            "topology": "single_process",
            "tasks": 1,
            "processes": False,
            "read_mode": READ_MODES[0],
            "workers": 1,
            "api": "run_groups(eng, groups, day, read_mode='shared_day')",
        }
        warnings.append(
            "Anti-pattern: avoid starting a Dask process pool for lightweight (< 5 ms/alpha-day) or short workloads."
        )

    return {
        "ok": True,
        "topic": "sizing",
        "inputs": {
            "tickers": tickers,
            "days": days,
            "backdays": backdays,
            "alphas": alphas,
            "daily_fields": daily_fields,
            "kernel_ms": kernel_ms,
            "ram_gb": ram_gb,
            "cores": cpu_cores,
        },
        "formulas": {
            "max_workers_ram": f"max(1, floor({ram_gb} / 2.0)) = {ram_workers}",
            "workers_cap": f"min(cores={cpu_cores}, ram_workers={ram_workers}) = {workers}",
            "single_window_mb": round(single_window_mb, 2),
            "raw_budget_mb": f"max(256, ceil(2 * {single_window_mb:.2f} * 1.35)) = {raw_budget_mb}",
        },
        "budget": {
            "max_workers_ram": ram_workers,
            "workers": workers,
            "threads": 1,
            "env": blas_env(1),
            "raw_budget_mb": raw_budget_mb,
            "release_engine": True,
        },
        "scenario": scenario,
        "sub_space": sub_space,
        "recommendation": recommendation,
        "warnings": warnings,
    }


def add_sizing_args(p: argparse.ArgumentParser) -> None:
    """Attach optional workload-sizing flags to the guide subparser."""
    p.add_argument("--tickers", type=int, default=5000, help="universe size N (default: 5000)")
    p.add_argument("--days", type=int, default=300, help="use_day count T (default: 300)")
    p.add_argument("--backdays", type=int, default=120, help="rolling lookback window W (default: 120)")
    p.add_argument("--alphas", type=int, default=1, help="independent alpha count A (default: 1)")
    p.add_argument("--daily-fields", type=int, default=10, help="daily float64 fields C (default: 10)")
    p.add_argument("--kernel-ms", type=float, default=80.0, help="compute ms per alpha-day K (default: 80.0)")
    p.add_argument("--ram-gb", type=float, default=32.0, help="available RAM in GB R (default: 32.0)")
    p.add_argument("--cores", type=int, default=None, help="override physical CPU core count")


def specs_guide(store: Path | None) -> dict:
    """Read only the small spec ledger, without creating directories, locks or run records."""
    result = {
        "ok": True, "topic": "specs",
        "alpha_id": "region/output_group@version[:decomp_mode]",
        "specs.jsonl": "One contract per spec_ref. Dependencies point to earlier specs.",
        "receipts.jsonl": "Visibility by commit_seq. Join spec_ref within this store or read a legacy inline binding.",
        "parent_refs": "Follow commit_seq to the origin. A null sequence indicates an uncommitted parent.",
        "inspect": "Pass --store with the directory containing receipts.jsonl.",
    }
    if store is None:
        return result
    if not (store / "receipts.jsonl").is_file():
        raise ConfigError(f"{store}: missing receipts.jsonl")
    try:
        specs = SpecLedger(store).records()
    except (OSError, Refusal) as exc:
        raise ConfigError(f"{store}: {exc}") from exc
    return {**result, "store": str(store), "count": len(specs), "specs": specs}


def dictionary_guide(store: Path | None, tag: str | None, registry: Path | None = None) -> dict:
    """Read one atomic snapshot without constructing a store, opening Parquet or writing a run."""
    path = registry if registry else store / DICTIONARY
    key = "alphas" if registry else "groups"
    try:
        if registry:
            from .ams.index import read_index
            data = read_index(path)
        else:
            data = read_dictionary(path)
        groups, fields, by_tag = data[key], data["fields"], data["by_tag"]
        if tag is not None:
            facet = tag.replace("=", ":")
            matches = by_tag.get(facet, [])
            selected = set(matches)
            data[key] = {k: v for k, v in groups.items() if k in selected}
            data.update(tag=tag, matches=matches, by_tag={facet: matches},
                        fields={k: v for k, v in fields.items() if k in selected},
                        field_lineage=[e for e in data["field_lineage"] if e["from"] in selected or e["to"] in selected])
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    source = {"registry": str(registry)} if registry else {"store": str(store)}
    return {**data, **source, "ok": True, "topic": "dictionary", "count": len(data[key]) + len(data["fields"])}


def run_guide(args, registry: dict) -> dict:
    """Dispatch a read-only guide topic."""
    topic = args.action or "commands"
    if topic == "commands":
        return commands_guide(registry)
    if topic == "configs":
        return configs_guide()
    if topic == "regions":
        return regions_guide()
    if topic == "specs":
        return specs_guide(args.store)
    if topic == "dictionary":
        return dictionary_guide(args.store, args.tag, args.registry)
    if topic == "layers":
        return layers_guide()
    return sizing_guide(
        tickers=args.tickers,
        days=args.days,
        backdays=args.backdays,
        alphas=args.alphas,
        daily_fields=args.daily_fields,
        kernel_ms=args.kernel_ms,
        ram_gb=args.ram_gb,
        cores=args.cores,
    )
