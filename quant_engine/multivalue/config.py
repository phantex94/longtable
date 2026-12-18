"""YAML config of the TC04 multi-value case: one validated object; every error names the file and key."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mock.tc04 import FAULTS, PROFILES
from ..records import Refusal
from .alphas import FISCAL, resolve_how
from .case import AGGREGATES, CaseParams

ROOT = Path(__file__).resolve().parents[2]
RUN_MODES = ("full", "incremental", "sharded")
SCHEDULERS = ("sync", "threads", "processes")
TOP = {"case", "profile", "fixture", "work_dir", "out_dir", "mock", "alpha", "run", "latency"}


class ConfigError(ValueError):
    """A multivalue YAML config is missing a key or holds an invalid value."""


@dataclass(frozen=True)
class MockOptions:
    profile: str
    seed: int
    faults: tuple[str, ...]


@dataclass(frozen=True)
class RunOptions:
    mode: str
    workers: int
    shard_days: int
    scheduler: str


@dataclass(frozen=True)
class LatencyOptions:
    history_days: int          # committed use days before each timed day
    days: int                  # timed single-day updates (the last `days` sessions)
    warmup_runs: int
    repetitions: int
    threads: int               # BLAS / Polars threads per process
    fresh_process: bool        # also time `multivalue daily` in a new interpreter


@dataclass(frozen=True)
class MultivalueConfig:
    source: Path
    profile: str
    fixture: Path
    work_dir: Path
    out_dir: Path
    mock: MockOptions
    params: CaseParams
    run: RunOptions
    latency: LatencyOptions | None


def _get(raw: dict, key: str, kind, where: str, default: Any = ..., check=None, hint: str = "") -> Any:
    if key not in raw:
        if default is ...:
            raise ConfigError(f"{where}: missing key '{key}'")
        return default
    value = raw[key]
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise ConfigError(f"{where}: '{key}' must be {getattr(kind, '__name__', kind)}, got {value!r}")
    if check is not None and not check(value):
        raise ConfigError(f"{where}: '{key}' = {value!r} is invalid{': ' + hint if hint else ''}")
    return value


def _block(raw: dict, key: str, allowed: set[str], where: str, optional: bool = False) -> dict | None:
    if key not in raw and optional:
        return None
    block = _get(raw, key, dict, where)
    extra = sorted(set(block) - allowed)
    if extra:
        raise ConfigError(f"{where}.{key}: unknown key(s) {extra}; allowed {sorted(allowed)}")
    return block


def _aggregates(raw: dict, where: str) -> dict:
    out = {}
    for name, spec in raw.items():
        w = f"{where}.{name}"
        if not isinstance(spec, dict) or set(spec) - {"how", "field", "fiscal"} or "how" not in spec:
            raise ConfigError(f"{w}: must be {{how, field?, fiscal?}}")
        try:
            resolve_how(spec["how"])
        except Refusal as exc:
            raise ConfigError(f"{w}.how: {exc.evidence}") from exc
        if spec.get("fiscal") not in FISCAL:
            raise ConfigError(f"{w}.fiscal: must be one of {FISCAL}")
        if spec["how"] != "count" and "field" not in spec:
            raise ConfigError(f"{w}: 'field' is required for '{spec['how']}'")
        out[str(name)] = dict(spec)
    return out


def load_config(path: Path | str, base: Path = ROOT) -> MultivalueConfig:
    """Read and validate one YAML file; relative paths are relative to the repo root."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: cannot read YAML ({exc})") from exc
    where = str(path)
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    extra = sorted(set(raw) - TOP)
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra}; allowed {sorted(TOP)}")
    if raw.get("case") != "multivalue":
        raise ConfigError(f"{where}: 'case' must be 'multivalue'")
    rel = lambda k: base / _get(raw, k, str, where)  # noqa: E731
    m = _block(raw, "mock", {"profile", "seed", "faults"}, where)
    faults = tuple(_get(m, "faults", list, f"{where}.mock", default=[]))
    for f in faults:
        if not isinstance(f, str) or f.partition("@")[0] not in FAULTS or not f.partition("@")[2].isdigit():
            raise ConfigError(f"{where}.mock.faults: '{f}' must be kind@session_index, kind in {FAULTS}")
    mock = MockOptions(_get(m, "profile", str, f"{where}.mock", check=lambda v: v in PROFILES, hint=str(sorted(PROFILES))),
                       _get(m, "seed", int, f"{where}.mock"), faults)
    a = _block(raw, "alpha", {"fields", "lookback", "staleness_days", "shift", "aggregates"}, where)
    wa = f"{where}.alpha"
    params = CaseParams(
        lookback=_get(a, "lookback", int, wa, check=lambda v: v >= 1),
        staleness_days=_get(a, "staleness_days", int, wa, check=lambda v: v >= 0),
        fields=tuple(_get(a, "fields", list, wa, check=lambda v: v and all(isinstance(x, str) for x in v))),
        aggregates=_aggregates(_get(a, "aggregates", dict, wa, default=AGGREGATES), f"{wa}.aggregates"),
        shift=_get(a, "shift", (int, type(None)), wa, default=None, check=lambda v: v is None or v >= 0))
    back = params.lookback - 1                      # sessions are weekdays: k sessions span >= k + 2*(k//5) days
    if back + 2 * (back // 5) < params.staleness_days:
        raise ConfigError(f"{wa}: lookback {params.lookback} sessions may span fewer calendar days than "
                          f"staleness_days {params.staleness_days}; raise lookback")
    r = _block(raw, "run", {"mode", "workers", "shard_days", "scheduler"}, where)
    wr = f"{where}.run"
    run = RunOptions(_get(r, "mode", str, wr, check=lambda v: v in RUN_MODES, hint=str(RUN_MODES)),
                     _get(r, "workers", int, wr, default=4, check=lambda v: v >= 1),
                     _get(r, "shard_days", int, wr, default=7, check=lambda v: v >= 1),
                     _get(r, "scheduler", str, wr, default="processes", check=lambda v: v in SCHEDULERS))
    lat = _block(raw, "latency", {"history_days", "days", "warmup_runs", "repetitions", "threads", "fresh_process"},
                 where, optional=True)
    wl = f"{where}.latency"
    latency = None if lat is None else LatencyOptions(
        _get(lat, "history_days", int, wl, check=lambda v: v >= 0), _get(lat, "days", int, wl, check=lambda v: v >= 1),
        _get(lat, "warmup_runs", int, wl, default=1, check=lambda v: v >= 0),
        _get(lat, "repetitions", int, wl, check=lambda v: v >= 1), _get(lat, "threads", int, wl, default=1,
                                                                          check=lambda v: v >= 1),
        _get(lat, "fresh_process", bool, wl, default=True))
    return MultivalueConfig(path, _get(raw, "profile", str, where), rel("fixture"), rel("work_dir"), rel("out_dir"),
                            mock, params, run, latency)
