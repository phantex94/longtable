"""Barra run config: one YAML file -> one validated, frozen BarraConfig (no hidden defaults).

Every field is required; unknown or mistyped keys are refused with the dotted field name.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .basis import Policy
from .kernel import PATHS

ROOT = Path(__file__).resolve().parents[2]
ALL_PATHS = ("B0", *PATHS)
MASK_CASES = ("shared", "independent", "high_leverage_missing", "empty", "exact_zero", "rank_deficient",
              "near_threshold")
SCENARIOS = ("base", "timing", "invalid")


class ConfigError(ValueError):
    """Invalid Barra config; the message names the file and the dotted field."""


@dataclass(frozen=True)
class Variant:
    """One generated fixture for the error / route tables."""
    name: str
    scenario: str
    mask_case: str
    coverage: float | None


@dataclass(frozen=True)
class TimingSpec:
    paths: tuple[str, ...]
    warmup_runs: int
    repetitions: int


@dataclass(frozen=True)
class DaskSpec:
    workers: tuple[int, ...]
    shard_days: tuple[int, ...]
    threads_per_worker: int


@dataclass(frozen=True)
class BarraConfig:
    source: str               # file it was loaded from
    profile: str              # tiny | dev | realistic | full_scale (config/lab.json barra.profiles)
    seed: int
    work_dir: Path            # generated fixtures and output stores (gitignored, rebuildable)
    out_dir: Path             # results tables
    evaluation_paths: tuple[str, ...]
    variants: tuple[Variant, ...]
    timing: TimingSpec
    dask: DaskSpec
    policy: Policy

    @property
    def shape(self) -> dict:
        """Profile parameters (days, n, p, m, mask_groups, coverage) from config/lab.json."""
        return json.loads((ROOT / "config" / "lab.json").read_text())["barra"]["profiles"][self.profile]


def _take(raw: dict, keys: tuple[str, ...], where: str, src: str) -> dict:
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: '{where or '<root>'}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(keys))
    missing = [k for k in keys if k not in raw]
    if unknown:
        raise ConfigError(f"{src}: unknown field(s) {', '.join(f'{where}{k}' for k in unknown)}")
    if missing:
        raise ConfigError(f"{src}: missing field(s) {', '.join(f'{where}{k}' for k in missing)}")
    return raw


def _typed(value, kind, name: str, src: str, *, choices=None, low=None):
    ok = isinstance(value, kind) and not (kind is int and isinstance(value, bool))
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value, ok = float(value), True
    if not ok:
        raise ConfigError(f"{src}: '{name}' must be {kind.__name__}, got {value!r}")
    if choices is not None and value not in choices:
        raise ConfigError(f"{src}: '{name}' must be one of {list(choices)}, got {value!r}")
    if low is not None and value < low:
        raise ConfigError(f"{src}: '{name}' must be >= {low}, got {value!r}")
    return value


def _list(value, kind, name, src, **kw) -> tuple:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{src}: '{name}' must be a non-empty list, got {value!r}")
    return tuple(_typed(v, kind, f"{name}[{i}]", src, **kw) for i, v in enumerate(value))


def _path(value, name, src) -> Path:
    text = _typed(value, str, name, src)
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def parse_config(raw: dict, src: str = "<dict>") -> BarraConfig:
    """Validate a mapping (already read from YAML) into a BarraConfig."""
    top = _take(raw, ("case", "profile", "seed", "work_dir", "out_dir", "evaluation", "timing", "dask", "policy"),
                "", src)
    _typed(top["case"], str, "case", src, choices=("barra",))
    profiles = json.loads((ROOT / "config" / "lab.json").read_text())["barra"]["profiles"]
    profile = _typed(top["profile"], str, "profile", src, choices=tuple(profiles))
    ev = _take(top["evaluation"], ("paths", "variants"), "evaluation.", src)
    variants = []
    for i, v in enumerate(ev["variants"] or []):
        where = f"evaluation.variants[{i}]."
        v = _take(v, ("name", "scenario", "mask_case", "coverage"), where, src)
        cov = None if v["coverage"] is None else _typed(v["coverage"], float, where + "coverage", src, low=0.0)
        if cov is not None and cov > 1.0:
            raise ConfigError(f"{src}: '{where}coverage' must lie in [0, 1], got {cov}")
        variants.append(Variant(_typed(v["name"], str, where + "name", src),
                                _typed(v["scenario"], str, where + "scenario", src, choices=SCENARIOS),
                                _typed(v["mask_case"], str, where + "mask_case", src, choices=MASK_CASES), cov))
    if not variants:
        raise ConfigError(f"{src}: 'evaluation.variants' must be a non-empty list")
    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise ConfigError(f"{src}: 'evaluation.variants' names must be unique, got {names}")
    tm = _take(top["timing"], ("paths", "warmup_runs", "repetitions"), "timing.", src)
    dk = _take(top["dask"], ("workers", "shard_days", "threads_per_worker"), "dask.", src)
    pol_keys = tuple(f.name for f in fields(Policy))
    pol = _take(top["policy"], pol_keys, "policy.", src)
    policy = Policy(**{k: _typed(pol[k], type(getattr(Policy(), k)), f"policy.{k}", src) for k in pol_keys})
    return BarraConfig(
        source=src, profile=profile, seed=_typed(top["seed"], int, "seed", src),
        work_dir=_path(top["work_dir"], "work_dir", src), out_dir=_path(top["out_dir"], "out_dir", src),
        evaluation_paths=_list(ev["paths"], str, "evaluation.paths", src, choices=PATHS),
        variants=tuple(variants),
        timing=TimingSpec(_list(tm["paths"], str, "timing.paths", src, choices=ALL_PATHS),
                          _typed(tm["warmup_runs"], int, "timing.warmup_runs", src, low=0),
                          _typed(tm["repetitions"], int, "timing.repetitions", src, low=1)),
        dask=DaskSpec(_list(dk["workers"], int, "dask.workers", src, low=1),
                      _list(dk["shard_days"], int, "dask.shard_days", src, low=1),
                      _typed(dk["threads_per_worker"], int, "dask.threads_per_worker", src, low=1)),
        policy=policy)


def load_config(path: str | Path) -> BarraConfig:
    """Read and validate one Barra YAML config."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML ({exc})") from exc
    return parse_config(raw, str(path))
