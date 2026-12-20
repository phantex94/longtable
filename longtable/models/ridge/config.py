"""YAML run config for the ridge pipeline: one validated object, no hard-coded parameters.

Load with load_config(path); every error names the file and the key.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...utils.config import ConfigError, list_of, path_of, read_yaml, take, typed
from .series import Inputs, RidgeConfig, SeriesSpec

RUN_MODES = ("full", "incremental", "sharded")
SCHEDULERS = ("sync", "threads", "processes")
WINDOW_MODES = ("expanding", "rolling")
REFIT_RULES = ("calendar_quarter_end",)
BENCH_PATHS = ("R0_raw_reference_refit", "R1_stream_window_gram", "R2_cold_pipeline", "R3_warm_refit",
               "R4_dask_sharded")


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


def _pos_float(value: Any, name: str, src: str) -> float:
    out = typed(value, float, name, src, low=0.0)
    if out <= 0.0:
        raise ConfigError(f"{src}: '{name}' must be > 0 (lambda > 0), got {value!r}")
    return out


def _inputs(raw: Any, src: str, base: Path) -> Inputs:
    d = take(raw, ("registry", "pv", "alt", "label", "weight"), "inputs.", src,
             optional=("sample_policy", "feature_fill"))
    named = {}
    for k in ("pv", "alt", "label", "weight"):
        val = typed(d[k], str, f"inputs.{k}", src)
        if not val:
            raise ConfigError(f"{src}: 'inputs.{k}' must be a non-empty dataset name")
        named[k] = val
    registry = path_of(d["registry"], "inputs.registry", src, base=base)
    if not registry.exists():
        raise ConfigError(f"{src}: 'inputs.registry' (Data Family folder) not found: {registry}")
    policy = typed(d.get("sample_policy", "observed"), str, "inputs.sample_policy", src,
                   choices=("observed", "include_filled"))
    fill = d.get("feature_fill")
    fill = None if fill is None else typed(fill, float, "inputs.feature_fill", src)
    if policy == "include_filled" and fill is None:
        raise ConfigError(f"{src}: 'inputs.sample_policy: include_filled' needs a numeric 'feature_fill'")
    return Inputs(registry, **named, sample_policy=policy, feature_fill=fill)


def _profile(raw: Any, src: str, inputs: Inputs) -> RidgeConfig:
    d = take(raw, ("name", "days", "k", "rolling_L", "warmup", "gap", "label_horizon", "lambda"), "profile.", src,
             optional=("refit_every", "refit_rule"))
    refit_every = None if d.get("refit_every") is None else typed(d["refit_every"], int, "profile.refit_every", src, low=1)
    refit_rule = None if d.get("refit_rule") is None else typed(d["refit_rule"], str, "profile.refit_rule", src, choices=REFIT_RULES)
    if (refit_every is None) == (refit_rule is None):
        raise ConfigError(f"{src}: set exactly one of 'profile.refit_every' or 'profile.refit_rule'")
    return RidgeConfig(profile=typed(d["name"], str, "profile.name", src),
                       days=typed(d["days"], int, "profile.days", src, low=1),
                       k=typed(d["k"], int, "profile.k", src, low=2),
                       rolling_l=typed(d["rolling_L"], int, "profile.rolling_L", src, low=1),
                       warmup=typed(d["warmup"], int, "profile.warmup", src, low=1),
                       gap=typed(d["gap"], int, "profile.gap", src, low=0),
                       label_horizon=typed(d["label_horizon"], int, "profile.label_horizon", src, low=1),
                       lam=_pos_float(d["lambda"], "profile.lambda", src),
                       refit_every=refit_every, refit_rule=refit_rule, inputs=inputs)


def _series(raw: Any, src: str) -> tuple[SeriesSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{src}: 'series' must be a non-empty list")
    out = []
    for i, item in enumerate(raw):
        w = f"series[{i}]."
        d = take(item, ("mode", "lambda"), w, src)
        out.append(SeriesSpec(typed(d["mode"], str, w + "mode", src, choices=WINDOW_MODES),
                              _pos_float(d["lambda"], w + "lambda", src)))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ConfigError(f"{src}: duplicate series {names}")
    return tuple(out)


def _run(raw: Any, src: str) -> RunOptions:
    d = take(raw, ("mode",), "run.", src, optional=("workers", "shard_days", "scheduler", "seed", "block_days"))
    bd = d.get("block_days")
    return RunOptions(typed(d["mode"], str, "run.mode", src, choices=RUN_MODES),
                      typed(d.get("workers", 1), int, "run.workers", src, low=1),
                      typed(d.get("shard_days", 20), int, "run.shard_days", src, low=1),
                      typed(d.get("scheduler", "threads"), str, "run.scheduler", src, choices=SCHEDULERS),
                      typed(d.get("seed", 0), int, "run.seed", src),
                      block_days=None if bd is None else typed(bd, int, "run.block_days", src, low=1))


def _bench(raw: Any, src: str) -> BenchOptions:
    d = take(raw, ("warmup_runs", "repetitions", "workers", "paths"), "bench.", src)
    return BenchOptions(typed(d["warmup_runs"], int, "bench.warmup_runs", src, low=0),
                        typed(d["repetitions"], int, "bench.repetitions", src, low=1),
                        list_of(d["workers"], int, "bench.workers", src, low=1),
                        list_of(d["paths"], str, "bench.paths", src, choices=BENCH_PATHS))


def parse_config(raw: Any, source: Path, base: Path | None = None) -> RidgePipelineConfig:
    """Validate a loaded YAML mapping; relative paths resolve against base (default: cwd)."""
    src = str(source)
    top = take(raw, ("case", "fixture", "out", "inputs", "profile", "series", "run"), "", src,
               optional=("snapshot", "bench", "reference_sample", "parallel", "dask_workers"))
    typed(top["case"], str, "case", src, choices=("ridge",))
    base = Path.cwd() if base is None else base
    inputs = _inputs(top["inputs"], src, base)
    snap = top.get("snapshot")
    return RidgePipelineConfig(
        source, path_of(top["fixture"], "fixture", src, base=base), path_of(top["out"], "out", src, base=base),
        _profile(top["profile"], src, inputs), _series(top["series"], src), _run(top["run"], src),
        None if snap is None else typed(snap, str, "snapshot", src),
        _bench(top["bench"], src) if "bench" in top else None,
        typed(top.get("reference_sample", 0), int, "reference_sample", src, low=0),
        typed(top.get("parallel", 1), int, "parallel", src, low=1),
        typed(top.get("dask_workers", 0), int, "dask_workers", src, low=0),
    )


def load_config(path: Path | str, base: Path | None = None) -> RidgePipelineConfig:
    """Read and validate one ridge YAML config."""
    raw, _ = read_yaml(path)
    return parse_config(raw, Path(path), base)
