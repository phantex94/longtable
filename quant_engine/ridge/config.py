"""YAML run config for the ridge pipeline: one validated object, no hard-coded parameters.

Load with load_config(path); every error names the file and the key.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .series import Inputs, RidgeConfig, SeriesSpec

RUN_MODES = ("full", "incremental", "sharded")
SCHEDULERS = ("sync", "threads", "processes")
WINDOW_MODES = ("expanding", "rolling")
REFIT_RULES = ("calendar_quarter_end",)
BENCH_PATHS = ("R0_raw_reference_refit", "R1_stream_window_gram", "R2_cold_pipeline", "R3_warm_refit",
               "R4_dask_sharded")


class ConfigError(ValueError):
    """A ridge YAML config is missing a key or has an invalid value."""


@dataclass(frozen=True)
class RunOptions:
    mode: str
    workers: int
    shard_days: int
    scheduler: str
    seed: int
    block_days: int | None = None


@dataclass(frozen=True)
class BenchOptions:
    warmup_runs: int
    repetitions: int
    workers: tuple[int, ...]
    paths: tuple[str, ...]


@dataclass(frozen=True)
class RidgePipelineConfig:
    """Everything one ridge run needs: fixture, output root, profile, series and run options."""
    source: Path
    fixture: Path
    out: Path
    profile: RidgeConfig
    series: tuple[SeriesSpec, ...]
    run: RunOptions
    snapshot: str | None
    bench: BenchOptions | None = None
    reference_sample: int = 0     # R suite oracle checks at large scale: n sampled fits / days (0 = all)
    parallel: int = 1             # R suite: pytest processes (> 1: shared runs computed once, tests spread over them)
    dask_workers: int = 0         # R suite: Dask processes for each new pipeline a test builds (0 = run_full)


def _get(raw: dict, key: str, kind, where: str, *, default: Any = ..., check=None, hint: str = "") -> Any:
    if key not in raw:
        if default is ...:
            raise ConfigError(f"{where}: missing key '{key}'")
        return default
    value = raw[key]
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
        raise ConfigError(f"{where}: '{key}' must be {kind.__name__}, got {value!r}")
    if check is not None and not check(value):
        raise ConfigError(f"{where}: '{key}' = {value!r} is invalid{': ' + hint if hint else ''}")
    return value


def _reject_unknown(raw: dict, allowed: set[str], where: str) -> None:
    extra = sorted(set(raw) - allowed)
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra}; allowed {sorted(allowed)}")


def _inputs(raw: Any, where: str, base: Path) -> Inputs:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _reject_unknown(raw, {"registry", "pv", "alt", "label", "weight", "sample_policy", "feature_fill"}, where)
    named = {k: _get(raw, k, str, where, check=bool, hint="non-empty dataset name") for k in ("pv", "alt", "label",
                                                                                            "weight")}
    registry = base / _get(raw, "registry", str, where)
    if not registry.exists():
        raise ConfigError(f"{where}: 'registry' (Data Family folder) not found: {registry}")
    policy = _get(raw, "sample_policy", str, where, default="observed",
                  check=lambda v: v in ("observed", "include_filled"), hint="observed | include_filled")
    fill = raw.get("feature_fill")
    if fill is not None and (isinstance(fill, bool) or not isinstance(fill, (int, float))):
        raise ConfigError(f"{where}: 'feature_fill' must be null or a number")
    if policy == "include_filled" and fill is None:
        raise ConfigError(f"{where}: 'sample_policy: include_filled' needs a numeric 'feature_fill'")
    return Inputs(registry, **named, sample_policy=policy, feature_fill=None if fill is None else float(fill))


def _profile(raw: Any, where: str, inputs: Inputs) -> RidgeConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _reject_unknown(raw, {"name", "days", "k", "rolling_L", "warmup", "gap", "label_horizon", "lambda",
                          "refit_every", "refit_rule"}, where)
    pos = (lambda v: v > 0)
    refit_every = _get(raw, "refit_every", int, where, default=None, check=pos)
    refit_rule = _get(raw, "refit_rule", str, where, default=None, check=lambda v: v in REFIT_RULES,
                      hint=f"one of {REFIT_RULES}")
    if (refit_every is None) == (refit_rule is None):
        raise ConfigError(f"{where}: set exactly one of 'refit_every' or 'refit_rule'")
    return RidgeConfig(profile=_get(raw, "name", str, where), days=_get(raw, "days", int, where, check=pos),
                       k=_get(raw, "k", int, where, check=lambda v: v >= 2, hint="k >= 2"),
                       rolling_l=_get(raw, "rolling_L", int, where, check=pos),
                       warmup=_get(raw, "warmup", int, where, check=pos),
                       gap=_get(raw, "gap", int, where, check=lambda v: v >= 0),
                       label_horizon=_get(raw, "label_horizon", int, where, check=pos),
                       lam=_get(raw, "lambda", float, where, check=pos, hint="lambda > 0"),
                       refit_every=refit_every, refit_rule=refit_rule, inputs=inputs)


def _series(raw: Any, where: str) -> tuple[SeriesSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{where}: must be a non-empty list")
    out = []
    for i, item in enumerate(raw):
        w = f"{where}[{i}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{w}: must be a mapping")
        _reject_unknown(item, {"mode", "lambda"}, w)
        out.append(SeriesSpec(_get(item, "mode", str, w, check=lambda v: v in WINDOW_MODES,
                                   hint=f"one of {WINDOW_MODES}"),
                              _get(item, "lambda", float, w, check=lambda v: v > 0, hint="lambda > 0")))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ConfigError(f"{where}: duplicate series {names}")
    return tuple(out)


def _run(raw: Any, where: str) -> RunOptions:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _reject_unknown(raw, {"mode", "workers", "shard_days", "scheduler", "seed", "block_days"}, where)
    bd_raw = raw.get("block_days")
    block_days = None if bd_raw is None else _get(raw, "block_days", int, where, check=lambda v: v >= 1)
    return RunOptions(_get(raw, "mode", str, where, check=lambda v: v in RUN_MODES, hint=f"one of {RUN_MODES}"),
                      _get(raw, "workers", int, where, default=1, check=lambda v: v >= 1),
                      _get(raw, "shard_days", int, where, default=20, check=lambda v: v >= 1),
                      _get(raw, "scheduler", str, where, default="threads", check=lambda v: v in SCHEDULERS,
                           hint=f"one of {SCHEDULERS}"),
                      _get(raw, "seed", int, where, default=0),
                      block_days=block_days)


def _bench(raw: Any, where: str) -> BenchOptions:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _reject_unknown(raw, {"warmup_runs", "repetitions", "workers", "paths"}, where)
    workers = _get(raw, "workers", list, where, check=lambda v: v and all(isinstance(x, int) and x >= 1 for x in v),
                   hint="non-empty list of positive ints")
    paths = _get(raw, "paths", list, where, check=lambda v: v and all(x in BENCH_PATHS for x in v),
                 hint=f"subset of {BENCH_PATHS}")
    return BenchOptions(_get(raw, "warmup_runs", int, where, check=lambda v: v >= 0),
                        _get(raw, "repetitions", int, where, check=lambda v: v >= 1), tuple(workers), tuple(paths))


def parse_config(raw: Any, source: Path, base: Path | None = None) -> RidgePipelineConfig:
    """Validate a loaded YAML mapping; relative paths resolve against base (default: cwd)."""
    where = str(source)
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")
    _reject_unknown(raw, {"case", "fixture", "out", "snapshot", "inputs", "profile", "series", "run", "bench",
                          "reference_sample", "parallel", "dask_workers"}, where)
    _get(raw, "case", str, where, check=lambda v: v == "ridge", hint="must be 'ridge'")
    base = Path.cwd() if base is None else base
    fixture = base / _get(raw, "fixture", str, where)
    out = base / _get(raw, "out", str, where)
    for key in ("inputs", "profile", "series", "run"):
        if key not in raw:
            raise ConfigError(f"{where}: missing key '{key}'")
    inputs = _inputs(raw["inputs"], f"{where}:inputs", base)
    return RidgePipelineConfig(source, fixture, out, _profile(raw["profile"], f"{where}:profile", inputs),
                               _series(raw["series"], f"{where}:series"), _run(raw["run"], f"{where}:run"),
                               _get(raw, "snapshot", str, where, default=None),
                               _bench(raw["bench"], f"{where}:bench") if "bench" in raw else None,
                               _get(raw, "reference_sample", int, where, default=0, check=lambda v: v >= 0),
                               _get(raw, "parallel", int, where, default=1, check=lambda v: v >= 1),
                               _get(raw, "dask_workers", int, where, default=0, check=lambda v: v >= 0))


def load_config(path: Path | str, base: Path | None = None) -> RidgePipelineConfig:
    """Read and validate one ridge YAML config."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"{path}: file not found") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    return parse_config(raw, path, base)
