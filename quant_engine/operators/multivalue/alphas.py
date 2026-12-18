"""TC04 alpha helpers and loader: individual Alpha classes + JSON live under alphas/multivalue/."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

from ...utils.config import ROOT
from ...access import Alpha, load_alpha, parse_meta
from ...records import Reason, Refusal
from ...segmented import AGGREGATORS

ALPHAS_DIR = ROOT / "alphas" / "multivalue"
CUSTOM_PREFIX = "custom:"        # how = "custom:<module>:<function>", function(finite values ndarray) -> float
FISCAL = (None, "fy1", "fy2")    # fy1 = fiscal_period equal to the year of the decision data_day


def trimmed_mean(values: np.ndarray) -> float:
    """Custom aggregator: mean without the single highest and lowest forecast (plain mean below 3)."""
    v = np.sort(values)
    return float(v[1:-1].mean()) if v.size >= 3 else float(v.mean())


def resolve_how(how: str) -> str | Callable:
    """Resolve a built-in aggregator name or 'custom:<module>:<function>' callable."""
    if how in AGGREGATORS:
        return how
    if how.startswith(CUSTOM_PREFIX):
        module, _, name = how[len(CUSTOM_PREFIX):].partition(":")
        if module == "quant_engine.multivalue.alphas":  # Published YAML and Alpha metadata
            module = __name__
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as exc:
            raise Refusal(Reason.INVALID_INPUT, {"aggregator": how, "error": str(exc)}) from exc
    raise Refusal(Reason.INVALID_INPUT, {"aggregator": how, "allowed": [*AGGREGATORS, CUSTOM_PREFIX + "<mod>:<fn>"]})


def select_fiscal(series, fiscal: str | None, data_day):
    """Filter a MultiSeries to one fiscal year relative to data_day, or pass through when None."""
    if fiscal is None:
        return series
    year = data_day.year + FISCAL.index(fiscal) - 1
    return series.where_key("fiscal_period", year)


def check_aggregates(aggregates: dict) -> None:
    """Validate aggregator names and fiscal selectors before binding alpha metadata."""
    for name, spec in aggregates.items():
        resolve_how(spec["how"])
        if spec.get("fiscal") not in FISCAL:
            raise Refusal(Reason.INVALID_INPUT, {"output": name, "fiscal": spec.get("fiscal"), "allowed": FISCAL})


def emit_aggregates(ctx, series) -> None:
    """Aggregate one MultiSeries per declared output in ctx.params['aggregates'] and emit on anchor."""
    outs = {}
    for name, spec in ctx.params["aggregates"].items():
        sub = select_fiscal(series, spec.get("fiscal"), ctx.data_day)
        outs[name] = sub.agg(resolve_how(spec["how"]), spec.get("field"), name)
    aligned = ctx.align(*outs.values(), coverage="anchor")
    aligned = aligned if isinstance(aligned, tuple) else (aligned,)
    ctx.emit(**dict(zip(outs, aligned)))


def load_multivalue_alpha(name: str, *, overrides: dict | None = None, folder: Path = ALPHAS_DIR) -> Alpha:
    """Load one TC04 Alpha (.py + .json) via LT-003 load_alpha and validate any YAML parameter overrides."""
    json_path = Path(folder) / f"{name}.json"
    alpha = load_alpha(json_path)
    if not overrides:
        if "aggregates" in alpha.meta.params:
            check_aggregates(alpha.meta.params["aggregates"])
        return alpha
    raw = json.loads(json_path.read_text())
    if "outputs" in overrides:
        raw["outputs"] = list(overrides["outputs"])
    if "reads" in overrides:
        raw["reads"] = overrides["reads"]
    if "params" in overrides:
        raw["params"] = {**raw.get("params", {}), **overrides["params"]}
    if "aggregates" in raw.get("params", {}):
        check_aggregates(raw["params"]["aggregates"])
    return type(alpha)(parse_meta(raw, str(json_path)))


def load_multivalue_alphas(names: tuple[str, ...], folder: Path = ALPHAS_DIR) -> tuple[Alpha, ...]:
    """Load the named TC04 Alphas in order from their individual .py + .json files."""
    return tuple(load_multivalue_alpha(name, folder=folder) for name in names)
