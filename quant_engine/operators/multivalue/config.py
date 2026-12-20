"""YAML config of the TC04 multi-value case: one validated object; every error names the file and key."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mock.tc04 import FAULTS, PROFILES
from ...utils.config import ROOT, ConfigError, list_of, path_of, read_yaml, take, typed
from ...records import Refusal
from .alphas import FISCAL, resolve_how
from .case import AGGREGATES, CaseParams

RUN_MODES = ("full", "incremental", "sharded")
SCHEDULERS = ("sync", "threads", "processes")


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
    raw, _ = read_yaml(path)
    src = str(path)
    top = take(raw, ("case", "profile", "fixture", "work_dir", "out_dir", "mock", "alpha", "run"), "", src,
               optional=("latency",))
    typed(top["case"], str, "case", src, choices=("multivalue",))
    m = take(top["mock"], ("profile", "seed"), "mock.", src, optional=("faults",))
    faults = tuple(typed(m.get("faults", []), list, "mock.faults", src))
    for f in faults:
        if not isinstance(f, str) or f.partition("@")[0] not in FAULTS or not f.partition("@")[2].isdigit():
            raise ConfigError(f"{src}: 'mock.faults' item '{f}' must be kind@session_index, kind in {FAULTS}")
    mock = MockOptions(typed(m["profile"], str, "mock.profile", src, choices=tuple(sorted(PROFILES))),
                       typed(m["seed"], int, "mock.seed", src), faults)
    a = take(top["alpha"], ("fields", "lookback", "staleness_days"), "alpha.", src,
             optional=("shift", "aggregates"))
    shift = a.get("shift")
    params = CaseParams(
        lookback=typed(a["lookback"], int, "alpha.lookback", src, low=1),
        staleness_days=typed(a["staleness_days"], int, "alpha.staleness_days", src, low=0),
        fields=list_of(a["fields"], str, "alpha.fields", src),
        aggregates=_aggregates(typed(a.get("aggregates", AGGREGATES), dict, "alpha.aggregates", src),
                               f"{src}: alpha.aggregates"),
        shift=None if shift is None else typed(shift, int, "alpha.shift", src, low=0))
    back = params.lookback - 1                      # sessions are weekdays: k sessions span >= k + 2*(k//5) days
    if back + 2 * (back // 5) < params.staleness_days:
        raise ConfigError(f"{src}: alpha.lookback {params.lookback} sessions may span fewer calendar days than "
                          f"staleness_days {params.staleness_days}; raise lookback")
    r = take(top["run"], ("mode",), "run.", src, optional=("workers", "shard_days", "scheduler"))
    run = RunOptions(typed(r["mode"], str, "run.mode", src, choices=RUN_MODES),
                     typed(r.get("workers", 4), int, "run.workers", src, low=1),
                     typed(r.get("shard_days", 7), int, "run.shard_days", src, low=1),
                     typed(r.get("scheduler", "processes"), str, "run.scheduler", src, choices=SCHEDULERS))
    lat = None if "latency" not in top else take(
        top["latency"], ("history_days", "days", "repetitions"), "latency.", src,
        optional=("warmup_runs", "threads", "fresh_process"))
    latency = None if lat is None else LatencyOptions(
        typed(lat["history_days"], int, "latency.history_days", src, low=0),
        typed(lat["days"], int, "latency.days", src, low=1),
        typed(lat.get("warmup_runs", 1), int, "latency.warmup_runs", src, low=0),
        typed(lat["repetitions"], int, "latency.repetitions", src, low=1),
        typed(lat.get("threads", 1), int, "latency.threads", src, low=1),
        typed(lat.get("fresh_process", True), bool, "latency.fresh_process", src))
    return MultivalueConfig(
        path, typed(top["profile"], str, "profile", src),
        path_of(top["fixture"], "fixture", src, base=base),
        path_of(top["work_dir"], "work_dir", src, base=base),
        path_of(top["out_dir"], "out_dir", src, base=base),
        mock, params, run, latency)
