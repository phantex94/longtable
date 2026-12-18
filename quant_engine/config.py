"""YAML configs of the CLI commands: strict loaders that name the file and the dotted field on error.

Case configs (configs/barra, configs/ridge) keep their own loaders; this module holds the
shared validation helpers and the S4 configs: mock, pipeline (combined chain, daily,
backfill), benchmark (daily-update latency, Dask scaling) and acceptance.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("base", "timing", "invalid")
RUN_MODES = ("full", "incremental", "sharded")
READ_MODES = ("shared_day", "shared_rings", "independent")   # = quant_engine.book.READ_MODES
DEFAULT_MODE = "shared_day"   # daily path of run_use_day; the benchmark's Dask / fresh-process runs use it
SCHEDULERS = ("sync", "threads", "processes")


class ConfigError(ValueError):
    """Invalid config; the message names the file and the dotted field."""


def take(raw: dict, keys: tuple[str, ...], where: str, src: str, optional: tuple[str, ...] = ()) -> dict:
    """The mapping, refused on unknown or missing fields (optional ones may be absent)."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: '{where or '<root>'}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(keys) - set(optional))
    missing = [k for k in keys if k not in raw]
    if unknown:
        raise ConfigError(f"{src}: unknown field(s) {', '.join(f'{where}{k}' for k in unknown)}")
    if missing:
        raise ConfigError(f"{src}: missing field(s) {', '.join(f'{where}{k}' for k in missing)}")
    return raw


def typed(value, kind, name: str, src: str, *, choices=None, low=None):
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


def list_of(value, kind, name, src, **kw) -> tuple:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{src}: '{name}' must be a non-empty list, got {value!r}")
    return tuple(typed(v, kind, f"{name}[{i}]", src, **kw) for i, v in enumerate(value))


def path_of(value, name, src) -> Path:
    path = Path(typed(value, str, name, src))
    return path if path.is_absolute() else ROOT / path


def existing(value, name, src) -> Path:
    path = path_of(value, name, src)
    if not path.is_file():
        raise ConfigError(f"{src}: '{name}' file not found: {path}")
    return path


def read_yaml(path: str | Path) -> tuple[dict, str]:
    """(mapping, raw text) of one YAML file; the text is copied into run manifests."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    text = path.read_text()
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw, text


def lab() -> dict:
    return json.loads((ROOT / "config" / "lab.json").read_text())


# ----------------------------------------------------------------------------- mock
@dataclass(frozen=True)
class MockFixture:
    case: str
    profile: str
    scenario: str
    mask_case: str
    coverage: float | None
    out: Path


@dataclass(frozen=True)
class MockConfig:
    source: str
    text: str
    fixtures: tuple[MockFixture, ...]


def parse_mock(raw: dict, src: str, text: str = "") -> MockConfig:
    top = take(raw, ("case", "fixtures"), "", src)
    typed(top["case"], str, "case", src, choices=("mock",))
    if not isinstance(top["fixtures"], list) or not top["fixtures"]:
        raise ConfigError(f"{src}: 'fixtures' must be a non-empty list")
    out = []
    for i, f in enumerate(top["fixtures"]):
        w = f"fixtures[{i}]."
        f = take(f, ("case", "profile", "scenario", "out"), w, src, optional=("mask_case", "coverage"))
        case = typed(f["case"], str, w + "case", src, choices=("barra", "ridge"))
        profile = typed(f["profile"], str, w + "profile", src, choices=tuple(lab()[case]["profiles"]))
        cov = f.get("coverage")
        cov = None if cov is None else typed(cov, float, w + "coverage", src, low=0.0)
        out.append(MockFixture(case, profile, typed(f["scenario"], str, w + "scenario", src, choices=SCENARIOS),
                               typed(f.get("mask_case", "shared"), str, w + "mask_case", src,
                                     choices=tuple(lab()["barra"]["mask_cases"])), cov,
                               path_of(f["out"], w + "out", src)))
    return MockConfig(src, text, tuple(out))


# ----------------------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class BarraPart:
    """Barra L1 groups of the chain: scale fixture layout, kernel path, policy from a Barra case config."""
    barra_profile: str
    datasets: int
    alphas_per_dataset: int
    path: str
    policy_from: Path


@dataclass(frozen=True)
class RunPart:
    mode: str
    workers: int
    shard_days: int
    scheduler: str
    seed: int
    block_days: int | None = None


@dataclass(frozen=True)
class PipelineConfig:
    """Combined chain: Barra L1 groups and (optional) Ridge L1 -> L2 -> L3 on one Engine and one fixture."""
    source: str
    text: str
    profile: str
    work_dir: Path          # fixtures + stores (gitignored, rebuildable)
    days: int
    scenario: str
    read_mode: str          # shared_day | shared_rings | independent (quant_engine/book.py READ_MODES; speed only)
    barra: BarraPart | None
    ridge: Path | None      # configs/ridge/<profile>.yaml: profile and series of the Ridge part
    run: RunPart


def _run(raw, where, src) -> RunPart:
    r = take(raw, ("mode", "workers", "shard_days", "scheduler", "seed"), where, src, optional=("block_days",))
    bd = None if r.get("block_days") is None else typed(r["block_days"], int, where + "block_days", src, low=1)
    return RunPart(typed(r["mode"], str, where + "mode", src, choices=RUN_MODES),
                   typed(r["workers"], int, where + "workers", src, low=1),
                   typed(r["shard_days"], int, where + "shard_days", src, low=1),
                   typed(r["scheduler"], str, where + "scheduler", src, choices=SCHEDULERS),
                   typed(r["seed"], int, where + "seed", src),
                   block_days=bd)


def _barra_part(raw, where, src) -> BarraPart:
    b = take(raw, ("barra_profile", "datasets", "alphas_per_dataset", "path", "policy_from"), where, src)
    from .barra.kernel import PATHS
    return BarraPart(typed(b["barra_profile"], str, where + "barra_profile", src,
                           choices=tuple(lab()["barra"]["profiles"])),
                     typed(b["datasets"], int, where + "datasets", src, low=1),
                     typed(b["alphas_per_dataset"], int, where + "alphas_per_dataset", src, low=1),
                     typed(b["path"], str, where + "path", src, choices=PATHS),
                     existing(b["policy_from"], where + "policy_from", src))


def parse_pipeline(raw: dict, src: str, text: str = "") -> PipelineConfig:
    top = take(raw, ("case", "profile", "work_dir", "days", "scenario", "read_mode", "run"), "", src,
               optional=("barra", "ridge"))
    typed(top["case"], str, "case", src, choices=("pipeline",))
    if top.get("barra") is None and top.get("ridge") is None:
        raise ConfigError(f"{src}: set at least one of 'barra' or 'ridge'")
    ridge = existing(top["ridge"], "ridge", src) if top.get("ridge") is not None else None
    return PipelineConfig(src, text, typed(top["profile"], str, "profile", src),
                          path_of(top["work_dir"], "work_dir", src), typed(top["days"], int, "days", src, low=2),
                          typed(top["scenario"], str, "scenario", src, choices=("base", "timing")),
                          typed(top["read_mode"], str, "read_mode", src, choices=READ_MODES),
                          _barra_part(top["barra"], "barra.", src) if top.get("barra") is not None else None,
                          ridge, _run(top["run"], "run.", src))


# ----------------------------------------------------------------------------- benchmark
@dataclass(frozen=True)
class Layout:
    datasets: int
    alphas_per_dataset: int


@dataclass(frozen=True)
class BenchmarkConfig:
    """Single-day incremental update latency at scale, paired single-process vs Dask, and backfill scaling."""
    source: str
    text: str
    profile: str
    work_dir: Path
    out_dir: Path
    barra_profile: str
    path: str
    policy_from: Path
    layouts: tuple[Layout, ...]       # same alpha count, different output-group sizes; first = headline
    history_days: tuple[int, ...]     # committed use_days before the timed day (headline layout)
    warmup_runs: int
    repetitions: int
    read_modes: tuple[str, ...]       # paired read modes of the headline layout (first = default daily path)
    threads: int
    fresh_process: bool
    dask_workers: tuple[int, ...]
    dask_daily_tasks: tuple[str, ...]  # per_group | per_worker
    backfill_days: int
    backfill_shard_days: tuple[int, ...]
    backfill_repetitions: int
    chain: Path | None                # pipeline config timed full / incremental / sharded (combined chain)


def _with_default(modes: tuple[str, ...], src: str) -> tuple[str, ...]:
    if DEFAULT_MODE not in modes:
        raise ConfigError(f"{src}: 'read_modes' must include {DEFAULT_MODE!r} (Dask and fresh-process runs use it)")
    return modes


def parse_benchmark(raw: dict, src: str, text: str = "") -> BenchmarkConfig:
    keys = ("case", "profile", "work_dir", "out_dir", "barra_profile", "path", "policy_from", "layouts",
            "history_days", "warmup_runs", "repetitions", "read_modes", "threads", "fresh_process", "dask",
            "backfill")
    top = take(raw, keys, "", src, optional=("chain",))
    typed(top["case"], str, "case", src, choices=("benchmark",))
    if not isinstance(top["layouts"], list) or not top["layouts"]:
        raise ConfigError(f"{src}: 'layouts' must be a non-empty list")
    layouts = []
    for i, item in enumerate(top["layouts"]):
        w = f"layouts[{i}]."
        item = take(item, ("datasets", "alphas_per_dataset"), w, src)
        layouts.append(Layout(typed(item["datasets"], int, w + "datasets", src, low=1),
                              typed(item["alphas_per_dataset"], int, w + "alphas_per_dataset", src, low=1)))
    dk = take(top["dask"], ("workers", "daily_tasks"), "dask.", src)
    bf = take(top["backfill"], ("days", "shard_days", "repetitions"), "backfill.", src)
    from .barra.kernel import PATHS
    sizes = {lay.datasets * lay.alphas_per_dataset for lay in layouts}
    if len(sizes) != 1:
        raise ConfigError(f"{src}: every entry of 'layouts' must hold the same number of alphas "
                          f"(datasets x alphas_per_dataset), got {sorted(sizes)}")
    return BenchmarkConfig(
        src, text, typed(top["profile"], str, "profile", src), path_of(top["work_dir"], "work_dir", src),
        path_of(top["out_dir"], "out_dir", src),
        typed(top["barra_profile"], str, "barra_profile", src, choices=tuple(lab()["barra"]["profiles"])),
        typed(top["path"], str, "path", src, choices=PATHS), existing(top["policy_from"], "policy_from", src),
        tuple(layouts), list_of(top["history_days"], int, "history_days", src, low=1),
        typed(top["warmup_runs"], int, "warmup_runs", src, low=0),
        typed(top["repetitions"], int, "repetitions", src, low=1),
        _with_default(list_of(top["read_modes"], str, "read_modes", src, choices=READ_MODES), src), typed(top["threads"], int, "threads", src, low=1),
        typed(top["fresh_process"], bool, "fresh_process", src),
        list_of(dk["workers"], int, "dask.workers", src, low=1),
        list_of(dk["daily_tasks"], str, "dask.daily_tasks", src, choices=("per_group", "per_worker")),
        typed(bf["days"], int, "backfill.days", src, low=1),
        list_of(bf["shard_days"], int, "backfill.shard_days", src, low=1),
        typed(bf["repetitions"], int, "backfill.repetitions", src, low=1),
        existing(top["chain"], "chain", src) if top.get("chain") is not None else None)


# ----------------------------------------------------------------------------- acceptance
@dataclass(frozen=True)
class AcceptanceConfig:
    """One profile's acceptance: which cases run, with which configs, and where evidence goes."""
    source: str
    text: str
    profile: str
    results: Path            # top-level deliverables folder (results/)
    core: bool               # T-01..T-14 (tiny fixtures only)
    barra: Path | None       # configs/barra/<profile>.yaml
    ridge: Path | None       # configs/ridge/<profile>.yaml
    ridge_timings: bool
    benchmark: Path | None   # configs/benchmark/<profile>.yaml
    chain: Path | None       # configs/pipeline/<profile>.yaml: combined chain parity evidence
    access: bool             # A01..A13 + LT003-S5 (tiny only) -> results/access
    access_timings: bool     # rerun the A13 scale grid (else judged from its committed evidence)
    access_base_rev: str | None   # git revision for the A12 before/after Barra/Ridge parity (None: evidence kept)
    sweep: Path | None = None     # configs/sweep/<profile>.yaml: Ridge K sweep (single vs Dask threads / processes)
    access_grid: Path | None = None   # A13 grid config run when access_timings (default configs/access/grid.yaml)
    multivalue: Path | None = None    # configs/multivalue/<profile>.yaml: TC04 M-01..M-07 -> results/multivalue/<profile>


def parse_acceptance(raw: dict, src: str, text: str = "") -> AcceptanceConfig:
    top = take(raw, ("case", "profile", "results", "core", "barra", "ridge", "ridge_timings", "benchmark", "chain",
                     "access", "access_timings", "access_base_rev"), "", src, optional=("sweep", "access_grid", "multivalue"))
    typed(top["case"], str, "case", src, choices=("acceptance",))
    opt = (lambda k: existing(top[k], k, src) if top[k] is not None else None)
    return AcceptanceConfig(src, text, typed(top["profile"], str, "profile", src, choices=("tiny", "dev", "realistic")),
                            path_of(top["results"], "results", src), typed(top["core"], bool, "core", src),
                            opt("barra"), opt("ridge"), typed(top["ridge_timings"], bool, "ridge_timings", src),
                            opt("benchmark"), opt("chain"), typed(top["access"], bool, "access", src),
                            typed(top["access_timings"], bool, "access_timings", src),
                            None if top["access_base_rev"] is None else
                            typed(top["access_base_rev"], str, "access_base_rev", src),
                            existing(top["sweep"], "sweep", src) if top.get("sweep") is not None else None,
                            existing(top["access_grid"], "access_grid", src) if top.get("access_grid") else None,
                            existing(top["multivalue"], "multivalue", src) if top.get("multivalue") else None)


# ----------------------------------------------------------------------------- ridge K sweep
@dataclass(frozen=True)
class SweepConfig:
    """Ridge K sweep at the profile's N: single process vs Dask threads / processes per K (quant_engine/ridge/sweep.py)."""
    source: str
    text: str
    profile: str                   # config/lab.json ridge profile (n, warmup, gap, refit rule, rolling L, lambda)
    days: int                      # use days of the sweep fixtures
    k: tuple[int, ...]             # config/lab.json ridge.k_sweep
    ridge_config: Path             # inputs + series (configs/ridge/<profile>.yaml)
    work_dir: Path
    out_dir: Path
    schedulers: tuple[str, ...]
    workers: tuple[int, ...]
    shard_days: tuple[int, ...]
    warmup_runs: int
    repetitions: int
    threads: int                   # BLAS / Polars threads per process, pinned before import


def parse_sweep(raw: dict, src: str, text: str = "") -> SweepConfig:
    top = take(raw, ("case", "profile", "days", "k", "ridge_config", "work_dir", "out_dir", "schedulers", "workers",
                     "shard_days", "warmup_runs", "repetitions", "threads"), "", src)
    typed(top["case"], str, "case", src, choices=("sweep",))
    return SweepConfig(src, text, typed(top["profile"], str, "profile", src, choices=tuple(lab()["ridge"]["profiles"])),
                       typed(top["days"], int, "days", src, low=2), list_of(top["k"], int, "k", src, low=2),
                       existing(top["ridge_config"], "ridge_config", src), path_of(top["work_dir"], "work_dir", src),
                       path_of(top["out_dir"], "out_dir", src),
                       list_of(top["schedulers"], str, "schedulers", src, choices=("threads", "processes")),
                       list_of(top["workers"], int, "workers", src, low=1),
                       list_of(top["shard_days"], int, "shard_days", src, low=1),
                       typed(top["warmup_runs"], int, "warmup_runs", src, low=0),
                       typed(top["repetitions"], int, "repetitions", src, low=1),
                       typed(top["threads"], int, "threads", src, low=1))


PARSERS = {"mock": parse_mock, "sweep": parse_sweep, "pipeline": parse_pipeline, "benchmark": parse_benchmark,
           "acceptance": parse_acceptance}


def load(path: str | Path, case: str):
    """Read and validate one config of the given case."""
    raw, text = read_yaml(path)
    if raw.get("case") != case:
        raise ConfigError(f"{path}: 'case' must be {case!r} for this command, got {raw.get('case')!r}")
    return PARSERS[case](raw, str(path), text)
