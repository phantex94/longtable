"""A13 scale-grid benchmark of the Data Access Engine (LT-003 §8-§9): independent vs shared scan/map/block/ring.

Synthetic data only (mock.tc03.Writer); every route computes the same alphas from the same PIT plans.
python -m quant_engine.eval.access.bench --config configs/access/grid.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from ...catalog import Catalog
from ...planner import Dag, Planner
from ...records import Status
from ...temporal import Calendar
from ...access.alpha import Alpha, AlphaMeta, ReadDecl
from ...access.context import DataAccess
from ...access.family import FamilyRegistry
from ...access.symbols import SymbolMaster

ROOT = Path(__file__).resolve().parents[3]
ROUTES = ("independent", "shared_scan", "shared_map", "shared_block", "shared_ring", "dask_time_slices")
MASKS = ("correlated", "independent")
MAPPINGS = ("identity", "symbol_master")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
              "POLARS_MAX_THREADS", "NUMEXPR_NUM_THREADS")
GROUP = "bench"
SUMMED = ("opens", "bytes_read", "file_bytes", "column_chunks", "rows_decoded", "raw_hits", "raw_misses",
          "raw_evictions", "raw_rebuilds", "layout_builds", "map_builds", "map_hits", "map_evictions", "block_builds",
          "block_hits", "axes_built", "axis_hits", "scan_ms", "layout_ms", "map_ms", "gather_ms", "align_ms",
          "context_ms")
CSV_COLUMNS = ("cell", "alphas", "families", "coverage", "mask", "window", "tickers", "days", "repeats", "route",
               "status", "STOP_REASON", "estimate_s", "child_s", "plan_s", "wall_p50_s", "wall_p95_s", "wall_runs",
               "opens", "bytes_read", "file_bytes", "rows_decoded", "map_builds", "map_hits", "block_builds",
               "block_hits", "layout_builds", "raw_evictions", "raw_rebuilds", "map_evictions", "axes_built",
               "scan_ms", "layout_ms", "map_ms", "gather_ms", "align_ms", "context_ms", "alpha_ms", "peak_rss_mb",
               "rss_scope", "families_touched", "output_rows", "outputs_equal", "reference_route", "dataset")


class BenchConfigError(ValueError):
    """Invalid benchmark config; names the file and the dotted field."""


@dataclass(frozen=True)
class Cell:
    alphas: int
    families: int
    coverage: float
    mask: str
    window: int

    @property
    def name(self) -> str:
        return f"a{self.alphas}_f{self.families}_c{round(self.coverage * 1000):04d}_{self.mask}_w{self.window}"


@dataclass(frozen=True)
class BenchConfig:
    source: str
    seed: int
    tickers: int
    days: int                      # T output days
    repeats: int
    reads_per_alpha: int
    instrument_mapping: str
    start: str
    nan_rate: float
    data_dir: Path                 # generated datasets (gitignored, rebuildable)
    out_dir: Path
    scratch_dir: Path              # child results and outputs (deleted after comparison)
    grid: dict                     # alphas, families, coverage, masks, windows -> lists
    pinned: tuple[Cell, ...]
    routes: tuple[str, ...]
    independent_cache: bool        # fresh DataAccess per (alpha, DI) with its own (private) caches
    raw_budget_mb: float
    map_budget_mb: float
    block_budget_mb: float
    dask_shards: int
    per_cell_s: float
    total_s: float
    disk_gb: float
    child_timeout_s: float
    safety: float
    isolate: bool                  # one subprocess per cell x route (clean peak RSS)

    @property
    def sessions(self) -> int:
        """Max window + T + 2 (alpha offset and the one-session family shift)."""
        return max(self.grid["windows"]) + self.days + 2


def _need(cond: bool, src: str, field: str, why: str) -> None:
    if not cond:
        raise BenchConfigError(f"{src}: '{field}' {why}")


def _ints(raw, src, field, low=1) -> list:
    _need(isinstance(raw, list) and raw and all(isinstance(v, int) and v >= low for v in raw), src, field,
          f"must be a non-empty list of integers >= {low}")
    return list(raw)


def _path(value, src, field) -> Path:
    _need(isinstance(value, str) and value, src, field, "must be a path")
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


KEYS = {"seed", "tickers", "days", "repeats", "reads_per_alpha", "instrument_mapping", "start", "nan_rate",
        "data_dir", "out_dir", "scratch_dir", "grid", "pinned", "routes", "access", "dask", "budget", "isolate"}


def parse_config(raw: dict, src: str = "<dict>") -> BenchConfig:
    """Validate a mapping (from YAML) into a BenchConfig; every field is required."""
    _need(isinstance(raw, dict), src, "<root>", "must be a mapping")
    _need(not set(raw) - KEYS, src, ",".join(sorted(set(raw) - KEYS)), "is not a benchmark field")
    _need(not KEYS - set(raw), src, ",".join(sorted(KEYS - set(raw))), "is missing")
    for k in ("seed", "tickers", "days", "repeats", "reads_per_alpha"):
        _need(isinstance(raw[k], int) and raw[k] >= (0 if k == "seed" else 1), src, k, "must be a positive integer")
    _need(raw["instrument_mapping"] in MAPPINGS, src, "instrument_mapping", f"must be one of {MAPPINGS}")
    _need(isinstance(raw["nan_rate"], (int, float)) and 0 <= raw["nan_rate"] < 1, src, "nan_rate", "must be in [0, 1)")
    try:
        date.fromisoformat(str(raw["start"]))
    except ValueError:
        _need(False, src, "start", "must be an ISO date")
    g = raw["grid"]
    _need(isinstance(g, dict) and set(g) == {"alphas", "families", "coverage", "masks", "windows"}, src, "grid",
          "needs exactly alphas, families, coverage, masks, windows")
    grid = {"alphas": _ints(g["alphas"], src, "grid.alphas"),
            "families": _ints(g["families"], src, "grid.families", raw["reads_per_alpha"]),
            "windows": _ints(g["windows"], src, "grid.windows")}
    _need(isinstance(g["coverage"], list) and g["coverage"] and
          all(isinstance(c, (int, float)) and 0 < c <= 1 for c in g["coverage"]), src, "grid.coverage",
          "must be a non-empty list in (0, 1]")
    _need(isinstance(g["masks"], list) and g["masks"] and set(g["masks"]) <= set(MASKS), src, "grid.masks",
          f"must be a non-empty subset of {MASKS}")
    grid["coverage"], grid["masks"] = [float(c) for c in g["coverage"]], list(g["masks"])
    pinned = []
    for i, p in enumerate(raw["pinned"] or []):
        _need(isinstance(p, dict) and set(p) == {"alphas", "families", "coverage", "mask", "window"}, src,
              f"pinned[{i}]", "needs alphas, families, coverage, mask, window")
        cell = Cell(p["alphas"], p["families"], float(p["coverage"]), p["mask"], p["window"])
        _need(cell in grid_cells(grid), src, f"pinned[{i}]", "must be a cell of the grid")
        pinned.append(cell)
    _need(isinstance(raw["routes"], list) and raw["routes"] and set(raw["routes"]) <= set(ROUTES), src, "routes",
          f"must be a non-empty subset of {ROUTES}")
    acc, dk, bud = raw["access"], raw["dask"], raw["budget"]
    _need(isinstance(acc, dict) and set(acc) == {"independent_cache", "raw_budget_mb", "map_budget_mb",
                                                 "block_budget_mb"}, src, "access",
          "needs independent_cache, raw_budget_mb, map_budget_mb, block_budget_mb")
    _need(isinstance(dk, dict) and set(dk) == {"shards"} and isinstance(dk["shards"], int) and dk["shards"] >= 1,
          src, "dask", "needs shards >= 1")
    _need(isinstance(bud, dict) and set(bud) == {"per_cell_s", "total_s", "disk_gb", "child_timeout_s", "safety"}
          and all(isinstance(v, (int, float)) and v > 0 for v in bud.values()), src, "budget",
          "needs positive per_cell_s, total_s, disk_gb, child_timeout_s, safety")
    return BenchConfig(src, raw["seed"], raw["tickers"], raw["days"], raw["repeats"], raw["reads_per_alpha"],
                       raw["instrument_mapping"], str(raw["start"]), float(raw["nan_rate"]),
                       _path(raw["data_dir"], src, "data_dir"), _path(raw["out_dir"], src, "out_dir"),
                       _path(raw["scratch_dir"], src, "scratch_dir"), grid, tuple(pinned), tuple(raw["routes"]),
                       bool(acc["independent_cache"]), float(acc["raw_budget_mb"]), float(acc["map_budget_mb"]),
                       float(acc["block_budget_mb"]), dk["shards"], float(bud["per_cell_s"]), float(bud["total_s"]),
                       float(bud["disk_gb"]), float(bud["child_timeout_s"]), float(bud["safety"]), bool(raw["isolate"]))


def load_config(path: Path | str, **overrides) -> BenchConfig:
    path = Path(path)
    cfg = parse_config(yaml.safe_load(path.read_text()), str(path))
    return replace(cfg, **overrides) if overrides else cfg


def grid_cells(grid: dict) -> list[Cell]:
    return [Cell(a, f, c, m, w) for a in grid["alphas"] for f in grid["families"] for c in grid["coverage"]
            for m in grid["masks"] for w in grid["windows"]]


# ---------------------------------------------------------------------- synthetic data
def dataset_params(cfg: BenchConfig, cell: Cell) -> dict:
    return {"families": cell.families, "coverage": cell.coverage, "mask": cell.mask, "tickers": cfg.tickers,
            "sessions": cfg.sessions, "seed": cfg.seed, "instrument_mapping": cfg.instrument_mapping,
            "start": cfg.start, "nan_rate": cfg.nan_rate}


def dataset_dir(cfg: BenchConfig, cell: Cell) -> Path:
    return cfg.data_dir / (f"f{cell.families:03d}_c{round(cell.coverage * 1000):04d}_{cell.mask}"
                           f"_n{cfg.tickers}_s{cfg.sessions}")


def dataset_ready(cfg: BenchConfig, cell: Cell) -> bool:
    man = dataset_dir(cfg, cell) / "run_manifest.json"
    if not man.is_file():
        return False
    m = json.loads(man.read_text())
    return m.get("status") == "complete" and m.get("params") == dataset_params(cfg, cell)


def generate(cfg: BenchConfig, cell: Cell) -> Path:
    """Write (or reuse) the dataset of this cell's (families, coverage, mask); fixed seed, no faults."""
    from mock.generate import trading_calendar
    from mock.tc03 import Writer, stamp
    root = dataset_dir(cfg, cell)
    if dataset_ready(cfg, cell):
        return root
    if root.exists():
        shutil.rmtree(root)
    t0 = time.perf_counter()
    params = dataset_params(cfg, cell)
    w = Writer(root)
    sessions = trading_calendar(cfg.sessions, cfg.start)
    w.calendar(sessions)
    n, f, c = cfg.tickers, cell.families, cell.coverage
    ids = np.arange(1, n + 1, dtype=np.int64)
    tickers = np.array([f"T{k:05d}" for k in ids])
    if cfg.instrument_mapping == "symbol_master":
        w.symbols([{"ticker": str(t), "instrument_id": int(i), "valid_from": sessions[0].isoformat(),
                    "valid_to": None} for t, i in zip(tickers, ids)])
    for k in range(f):
        w.family(f"{GROUP}/f{k:03d}", {"di_index": f"d{k}", "ii_index": f"t{k}", "di_shift_back_days": k % 2,
                                       "instrument_mapping": cfg.instrument_mapping,
                                       "fields": {f"x{k}": "float64", f"y{k}": "float64"}})
    rng = np.random.default_rng([cfg.seed, f, round(c * 1000), MASKS.index(cell.mask)])
    sub = math.sqrt(c)
    for d in sessions:
        base = rng.random(n) < sub
        for k in range(f):
            keep = (base & (rng.random(n) < sub)) if cell.mask == "correlated" else rng.random(n) < c
            if c >= 1.0:
                keep = np.ones(n, dtype=bool)
            pos = rng.permutation(np.flatnonzero(keep))                 # rows out of key order
            x, y = rng.normal(size=pos.size), rng.normal(size=pos.size)
            x[rng.random(pos.size) < cfg.nan_rate] = np.nan
            di = [d] * pos.size
            di_col = pl.Series(di, dtype=pl.Date) if k % 3 == 0 else \
                pl.Series([d.isoformat()] * pos.size, dtype=pl.String) if k % 3 == 1 else \
                pl.Series([int(d.strftime("%Y%m%d"))] * pos.size, dtype=pl.Int64)
            ii_col = pl.Series(ids[pos], dtype=pl.Int64) if cfg.instrument_mapping == "identity" else \
                pl.Series(tickers[pos].tolist(), dtype=pl.String)     # explicit dtypes: empty partitions stay legal
            frame = pl.DataFrame({f"d{k}": di_col, f"t{k}": ii_col, f"x{k}": pl.Series(x, dtype=pl.Float64),
                                  f"y{k}": pl.Series(y, dtype=pl.Float64),
                                  "available_time": pl.Series([stamp(d)] * pos.size, dtype=pl.String)})
            w.partition(f"{GROUP}/f{k:03d}", d, frame, stamp(d))
    nbytes = sum(p.stat().st_size for p in root.rglob("*.parquet"))
    (root / "run_manifest.json").write_text(json.dumps({
        "status": "complete", "params": params, "files": f * len(sessions), "parquet_bytes": nbytes,
        "generate_s": round(time.perf_counter() - t0, 3), "actual_data_kind": "synthetic",
        "created": datetime.now().isoformat(timespec="seconds")}, indent=2))
    return root


# ---------------------------------------------------------------------- alphas
class WindowUnionSum(Alpha):
    """Union-coverage sum (fill 0) of the last row plus the window mean of observed values, over its reads."""

    def compute(self, ctx) -> None:
        series = [ctx.read(r.source, lookback=r.lookback, fields=r.fields) for r in self.meta.reads]
        filled = ctx.align(*series, coverage="union", fill_value=0.0)
        filled = filled if isinstance(filled, tuple) else (filled,)
        window = self.meta.reads[0].lookback
        last = np.zeros(ctx.axis.size)
        win = np.zeros(ctx.axis.size)
        for s, f in zip(series, filled):
            last = last + f.values[-1, :, 0]
            obs = np.where(s.observed_valid[..., 0], s.values[..., 0], 0.0)
            for t in range(window):
                win = win + obs[t]
        dom = filled[0].domain[-1]
        ctx.emit_rows(ctx.axis.ids[dom], (last + win / window)[dom][:, None])


def make_alphas(cfg: BenchConfig, cell: Cell) -> list[WindowUnionSum]:
    """A alphas, each reading reads_per_alpha distinct random families with one random field (fixed seed)."""
    rng = np.random.default_rng([cfg.seed, cell.alphas, cell.families, 7])
    out = []
    for j in range(cell.alphas):
        fams = sorted(rng.choice(cell.families, size=cfg.reads_per_alpha, replace=False).tolist())
        reads = tuple(ReadDecl(f"{GROUP}/f{k:03d}", (f"{'xy'[int(rng.integers(2))]}{k}",), cell.window)
                      for k in fams)
        out.append(WindowUnionSum(AlphaMeta(f"a{j:05d}", "1", "L1", ("value",), reads)))
    return out


def families_touched(alphas: list[Alpha]) -> int:
    return len({r.source for a in alphas for r in a.meta.reads})


# ---------------------------------------------------------------------- routes
@dataclass
class Env:
    registry: FamilyRegistry
    catalog: Catalog
    calendar: Calendar
    symbols: SymbolMaster | None
    universe: np.ndarray


def load_env(root: Path) -> Env:
    registry = FamilyRegistry.load(root / "families")
    catalog, calendar = Catalog(root, registry), Calendar.from_json(root / "calendar.json")
    master = root / "symbol_master.json"
    symbols = SymbolMaster.load(master) if master.is_file() else None
    tickers = json.loads((root / "run_manifest.json").read_text())["params"]["tickers"]
    return Env(registry, catalog, calendar, symbols, np.arange(1, tickers + 1, dtype=np.int64))


def plan_days(env: Env, alphas: list[Alpha], days: tuple[date, ...]) -> dict:
    """Manifest-level PIT plans of every (DI, alpha); all must be FRESH (no vacuous comparisons)."""
    planner = Planner(env.catalog, env.calendar, Dag(tuple(a.spec(env.registry) for a in alphas)))
    plans = {di: [planner.resolve(a.meta.name, di) for a in alphas] for di in days}
    bad = [(p.alpha, di.isoformat(), p.status.value) for di, ps in plans.items() for p in ps
           if p.status != Status.FRESH]
    if bad:
        raise RuntimeError(f"benchmark plans must all be FRESH, got {bad[:5]}")
    return plans


def _access(env: Env, cfg: BenchConfig, **kw) -> DataAccess:
    budgets = {"raw_budget_mb": cfg.raw_budget_mb, "map_budget_mb": cfg.map_budget_mb,
               "block_budget_mb": cfg.block_budget_mb}
    return DataAccess(env.catalog, env.calendar, registry=env.registry, symbols=env.symbols, **{**budgets, **kw})


def _add(total: dict, stats: dict) -> None:
    for k in SUMMED:
        total[k] = total.get(k, 0) + stats.get(k, 0)


def _share(access: DataAccess, di: date, plans: list, universe: np.ndarray) -> None:
    """Global request of one DI: one fused prefetch over every plan, then one axis anchored on the universe."""
    access.prefetch([inp for p in plans for inp in access.inputs_of(p)], plans[0].cutoff)
    access.share_day_axis(di, plans, anchors=[universe])


def _run_alphas(access: DataAccess, alphas: list[Alpha], plans: list, outputs: list, timer: list) -> None:
    for a, plan in zip(alphas, plans):
        t0 = time.perf_counter()
        outputs.append(a.run(access.context(plan, meta=a.meta), {}))
        timer[0] += time.perf_counter() - t0


def route_body(route: str, env: Env, cfg: BenchConfig, alphas: list[Alpha], plans: dict) -> tuple[list, dict]:
    """One measured pass of a route over every DI; returns outputs [(ids, values)] in (DI, alpha) order and counters."""
    outputs, total, timer = [], {}, [0.0]
    if route == "independent":
        for di, ps in plans.items():
            for a, plan in zip(alphas, ps):
                acc = _access(env, cfg, cache=cfg.independent_cache)
                _run_alphas(acc, [a], [plan], outputs, timer)
                _add(total, acc.snapshot_stats())
    elif route in ("shared_scan", "shared_map", "shared_block"):
        kw = {"shared_scan": {"map_budget_mb": 0, "block_budget_mb": 0}, "shared_map": {"block_budget_mb": 0},
              "shared_block": {}}[route]
        for di, ps in plans.items():
            acc = _access(env, cfg, **kw)
            if route == "shared_scan":
                acc.prefetch([inp for p in ps for inp in acc.inputs_of(p)], ps[0].cutoff)
            else:
                _share(acc, di, ps, env.universe)
            _run_alphas(acc, alphas, ps, outputs, timer)
            _add(total, acc.snapshot_stats())
    elif route == "shared_ring":
        acc = _access(env, cfg)
        for di, ps in plans.items():
            _share(acc, di, ps, env.universe)
            _run_alphas(acc, alphas, ps, outputs, timer)
        _add(total, acc.snapshot_stats())
    else:
        raise ValueError(f"route {route} has no in-process body")
    total["alpha_ms"] = timer[0] * 1e3
    return outputs, total


def run_shard(cfg_raw: dict, root: str, cell: dict, days: list[str]) -> dict:
    """Dask task: one shared_ring DataAccess over a contiguous slice of DIs (plans resolved in the worker)."""
    cfg, cell = config_from_json(cfg_raw), Cell(**cell)
    env = load_env(Path(root))
    alphas = make_alphas(cfg, cell)
    t0 = time.perf_counter()
    plans = plan_days(env, alphas, tuple(date.fromisoformat(d) for d in days))
    plan_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    outputs, stats = route_body("shared_ring", env, cfg, alphas, plans)
    return {"outputs": outputs, "stats": stats, "plan_s": plan_s, "route_s": time.perf_counter() - t0,
            "rss": peak_rss_mb()}


def dask_body(cfg: BenchConfig, root: Path, cell: Cell, days: tuple[date, ...]) -> tuple[list, dict]:
    import dask
    shards = [s for s in np.array_split(np.array([d.isoformat() for d in days]), cfg.dask_shards) if s.size]
    tasks = [dask.delayed(run_shard)(config_to_json(cfg), str(root), asdict(cell), s.tolist()) for s in shards]
    parts = dask.compute(*tasks, scheduler="processes", num_workers=len(tasks))
    outputs, total = [], {"alpha_ms": 0.0}
    for p in parts:
        outputs += p["outputs"]
        _add(total, p["stats"])
        total["alpha_ms"] += p["stats"]["alpha_ms"]
    total["shard_plan_s_max"] = max(p["plan_s"] for p in parts)
    total["shard_route_s_max"] = max(p["route_s"] for p in parts)
    total["worker_rss_mb_max"] = max(p["rss"] for p in parts)
    return outputs, total


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024


def run_cell_route(cfg: BenchConfig, cell: Cell, route: str, out_npz: Path) -> dict:
    """Plan once (untimed), then R measured repeats of the route; writes outputs to out_npz and returns metrics."""
    t_child = time.perf_counter()
    root = dataset_dir(cfg, cell)
    env = load_env(root)
    alphas = make_alphas(cfg, cell)
    days = env.calendar.sessions[-cfg.days:]
    walls, stats, outputs, plan_s = [], {}, [], 0.0
    if route != "dask_time_slices":
        t0 = time.perf_counter()
        plans = plan_days(env, alphas, days)
        plan_s = time.perf_counter() - t0
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        if route == "dask_time_slices":
            outputs, stats = dask_body(cfg, root, cell, days)
        else:
            outputs, stats = route_body(route, env, cfg, alphas, plans)
        walls.append(time.perf_counter() - t0)
    rows = np.array([o[0].size for o in outputs], dtype=np.int64)
    np.savez(out_npz, rows=rows, ids=np.concatenate([o[0] for o in outputs]),
             values=np.concatenate([o[1].reshape(-1) for o in outputs]))
    return {"walls": walls, "plan_s": plan_s, "stats": stats, "output_rows": int(rows.sum()),
            "families_touched": families_touched(alphas), "peak_rss_mb": peak_rss_mb(),
            "child_s": time.perf_counter() - t_child}


# ---------------------------------------------------------------------- cost model and budget
def units(cfg: BenchConfig, cell: Cell, route: str) -> tuple[float, float]:
    """(partition reads, alpha-window reads) a route performs; independent reads do not depend on F."""
    a, f, w, t, r = cell.alphas, cell.families, cell.window, cfg.days, cfg.reads_per_alpha
    touched = f * (1 - (1 - r / f) ** a)
    gather = float(a * t * r * w)
    parts = {"independent": gather, "shared_scan": t * touched * w, "shared_map": t * touched * w,
             "shared_block": t * touched * w, "shared_ring": touched * (w + t - 1),
             "dask_time_slices": touched * (cfg.dask_shards * (w - 1) + t)}[route]
    return float(parts), gather


class CostModel:
    """Per route: child_s ~ startup + kp * partition_reads + kg * alpha_window_reads (non-negative least squares)."""

    def __init__(self, cfg: BenchConfig):
        self.cfg, self.obs = cfg, {}

    def add(self, cell: Cell, route: str, child_s: float, startup_s: float) -> None:
        self.obs.setdefault(route, []).append((*units(self.cfg, cell, route), child_s, startup_s))

    def estimate(self, cell: Cell, route: str) -> float | None:
        obs = self.obs.get(route)
        if not obs:
            return None
        x = np.array([[p, g] for p, g, _, _ in obs])
        start = min(s for *_, s in obs)
        y = np.array([max(c - start, 0.0) for _, _, c, _ in obs])
        k = np.linalg.lstsq(x, y, rcond=None)[0] if len(obs) >= 2 else np.array([-1.0, -1.0])
        if (k < 0).any():
            k = np.full(2, float(np.max(y / x.sum(axis=1))))       # one proportional coefficient on p + g
        p, g = units(self.cfg, cell, route)
        return (start + float(k @ [p, g])) * self.cfg.safety


def bytes_estimate(cfg: BenchConfig, cell: Cell, per_row: float = 40.0, per_file: float = 2500.0) -> float:
    rows = cfg.tickers * cell.coverage
    return cell.families * cfg.sessions * (per_file + per_row * rows)


# ---------------------------------------------------------------------- orchestration
def config_to_json(cfg: BenchConfig) -> dict:
    out = asdict(cfg)
    for k in ("data_dir", "out_dir", "scratch_dir"):
        out[k] = str(out[k])
    out["pinned"] = [asdict(c) for c in cfg.pinned]
    return out


def config_from_json(raw: dict) -> BenchConfig:
    raw = dict(raw)
    for k in ("data_dir", "out_dir", "scratch_dir"):
        raw[k] = Path(raw[k])
    raw["pinned"] = tuple(Cell(**c) for c in raw["pinned"])
    raw["routes"] = tuple(raw["routes"])
    return BenchConfig(**raw)


def thread_env() -> dict:
    return {k: "1" for k in THREAD_ENV}


def run_child(cfg: BenchConfig, cell: Cell, route: str, tag: str) -> dict:
    """One cell x route: a subprocess (isolate) or in-process; result dict with status."""
    cfg.scratch_dir.mkdir(parents=True, exist_ok=True)
    npz, res = cfg.scratch_dir / f"{tag}.npz", cfg.scratch_dir / f"{tag}.json"
    t0 = time.perf_counter()
    if not cfg.isolate:
        try:
            out = run_cell_route(cfg, cell, route, npz)
            return {**out, "status": "MEASURED", "npz": npz, "rss_scope": "shared_process"}
        except Exception as exc:  # recorded as a failed row, never hidden
            return {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
    cfg_file = cfg.scratch_dir / "config.json"
    cfg_file.write_text(json.dumps(config_to_json(cfg)))
    cmd = [sys.executable, "-m", "quant_engine.eval.access.bench", "--child-config", str(cfg_file), "--child-cell",
           json.dumps(asdict(cell)), "--child-route", route, "--child-out", str(npz), "--child-result", str(res)]
    env = {**os.environ, **thread_env(), "PYTHONPATH": str(ROOT)}
    try:
        proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=cfg.child_timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "error": f"child exceeded {cfg.child_timeout_s:.0f} s",
                "child_s": time.perf_counter() - t0}
    if proc.returncode != 0 or not res.is_file():
        return {"status": "FAILED", "error": (proc.stderr or proc.stdout)[-600:], "child_s": time.perf_counter() - t0}
    out = json.loads(res.read_text())
    res.unlink()
    out["process_s"] = time.perf_counter() - t0
    return {**out, "status": "MEASURED", "npz": npz, "rss_scope": "own_process"}


def compare_outputs(paths: dict) -> tuple[bool | None, str | None]:
    """Exact equality of every route's (rows, ids, values) with the first measured route; NaN masks must match."""
    if len(paths) < 2:
        return None, None
    ref_route = next(iter(paths))
    ref = np.load(paths[ref_route])
    ok = True
    for route, path in paths.items():
        got = np.load(path)
        same = all(np.array_equal(ref[k], got[k]) for k in ("rows", "ids")) and \
            np.array_equal(ref["values"], got["values"], equal_nan=True)
        ok = ok and same
    return ok, ref_route


def _percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs), q)) if xs else float("nan")


def csv_row(cfg: BenchConfig, cell: Cell, route: str, status: str, reason: str = "", est: float | None = None,
            res: dict | None = None) -> dict:
    row = {k: "" for k in CSV_COLUMNS}
    row.update(cell=cell.name, alphas=cell.alphas, families=cell.families, coverage=cell.coverage, mask=cell.mask,
               window=cell.window, tickers=cfg.tickers, days=cfg.days, repeats=cfg.repeats, route=route, status=status,
               STOP_REASON=reason, estimate_s="" if est is None else round(est, 2))
    if res and res.get("status") == "MEASURED":
        st = res["stats"]
        row.update(child_s=round(res["child_s"], 3), plan_s=round(res["plan_s"], 3),
                   wall_p50_s=round(_percentile(res["walls"], 50), 4), wall_p95_s=round(_percentile(res["walls"], 95), 4),
                   wall_runs=";".join(f"{w:.4f}" for w in res["walls"]), alpha_ms=round(st.get("alpha_ms", 0), 1),
                   peak_rss_mb=round(max(res["peak_rss_mb"], st.get("worker_rss_mb_max", 0)), 1),
                   rss_scope=res["rss_scope"] + ("+dask_workers_max" if "worker_rss_mb_max" in st else ""),
                   families_touched=res["families_touched"], output_rows=res["output_rows"],
                   dataset=dataset_dir(cfg, cell).name)
        for k in CSV_COLUMNS:
            if k in st and k not in ("alpha_ms",):
                row[k] = round(st[k], 3) if isinstance(st[k], float) else st[k]
    elif res:
        row["STOP_REASON"] = res.get("error", "")[-300:].replace("\n", " ")
    return row


def environment(cfg: BenchConfig, argv: list[str]) -> dict:
    import dask
    import pyarrow
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else None
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() \
        if sys.platform == "darwin" else platform.processor()
    return {"platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
            "ram_gb": round(mem / 2**30, 1) if mem else None, "python": sys.version.split()[0],
            "packages": {"numpy": np.__version__, "polars": pl.__version__, "pyarrow": pyarrow.__version__,
                         "dask": dask.__version__, "pyyaml": yaml.__version__},
            "child_thread_env": thread_env() if cfg.isolate else {k: os.environ.get(k) for k in THREAD_ENV},
            "seed": cfg.seed, "config": cfg.source, "command": " ".join([sys.executable, *argv]),
            "page_cache": "warm, not purged between repeats or routes (OS file cache state not controlled)"}


def order_cells(cfg: BenchConfig, model: CostModel) -> list[Cell]:
    cells = grid_cells(cfg.grid)
    rest = [c for c in cells if c not in cfg.pinned]
    smallest = min(rest or cells, key=lambda c: (c.alphas * c.families * c.window, c.coverage, c.mask))
    return [smallest] + [c for c in cfg.pinned if c != smallest] + [c for c in rest if c != smallest]


def run_grid(cfg: BenchConfig, argv: list[str] | None = None) -> dict:
    """Measure the grid cheapest-first within the per-cell, total and disk budgets; write CSV + summary."""
    t_start = time.perf_counter()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    model, rows, done = CostModel(cfg), [], set()
    pending = order_cells(cfg, model)
    pinned = [pending[0], *cfg.pinned]
    disk_used = sum(json.loads((p / "run_manifest.json").read_text()).get("parquet_bytes", 0)
                    for p in cfg.data_dir.glob("f*") if (p / "run_manifest.json").is_file()) if cfg.data_dir.is_dir() else 0
    gen_rate = None                                              # seconds per generated file
    seq = 0
    csv_path = cfg.out_dir / "scale_grid.csv"

    def flush():
        """Every cell x route has a row at every moment; cells not reached yet say so (if the run dies)."""
        waiting = [csv_row(cfg, c, r, "NOT_RUN", "pending: grid run not finished (interrupted before this cell)")
                   for c in pending for r in cfg.routes]
        with csv_path.open("w", newline="") as h:
            wr = csv.DictWriter(h, fieldnames=CSV_COLUMNS)
            wr.writeheader()
            wr.writerows(rows + waiting)

    def stop(cell: Cell, reason: str, ests: dict) -> None:
        for r in cfg.routes:
            rows.append(csv_row(cfg, cell, r, "NOT_RUN", reason, ests.get(r)))

    while pending:
        fixed = [c for c in pending if c in pinned]
        ests = {c: {r: model.estimate(c, r) for r in cfg.routes} for c in pending}
        cost = {c: sum(v for v in ests[c].values() if v is not None) for c in pending}
        cell = fixed[0] if fixed else min(pending, key=lambda c: cost[c])
        pending.remove(cell)
        elapsed = time.perf_counter() - t_start
        need_gen = not dataset_ready(cfg, cell)
        files = cell.families * cfg.sessions
        gen_est = (gen_rate * files if gen_rate else 0.0) if need_gen else 0.0
        routes = list(cfg.routes)
        skipped = {r: f"estimate {ests[cell][r]:.0f} s > per_cell_budget {cfg.per_cell_s:.0f} s (route skipped)"
                   for r in routes if ests[cell][r] is not None and ests[cell][r] > cfg.per_cell_s}
        run_routes = [r for r in routes if r not in skipped]
        est_cell = gen_est + sum(ests[cell][r] or 0.0 for r in run_routes)
        reason = None
        if need_gen and disk_used + bytes_estimate(cfg, cell) > cfg.disk_gb * 2**30:
            reason = (f"disk estimate {(disk_used + bytes_estimate(cfg, cell)) / 2**30:.2f} GB (estimated) > "
                      f"disk_budget {cfg.disk_gb:.1f} GB")
        elif len(run_routes) < 2:
            reason = f"fewer than two routes fit per_cell_budget {cfg.per_cell_s:.0f} s (estimates: " + \
                ", ".join(f"{r}={ests[cell][r]:.0f}s" for r in routes if ests[cell][r] is not None) + ")"
        elif elapsed + est_cell > cfg.total_s and done:
            reason = (f"cell estimate {est_cell:.0f} s (estimated) + elapsed {elapsed:.0f} s > total_budget "
                      f"{cfg.total_s:.0f} s")
        if reason:
            stop(cell, reason, ests[cell])
            flush()
            continue
        if need_gen:
            t0 = time.perf_counter()
            root = generate(cfg, cell)
            gen_rate = (time.perf_counter() - t0) / files
            disk_used += json.loads((root / "run_manifest.json").read_text())["parquet_bytes"]
        print(f"[{time.perf_counter() - t_start:7.1f}s] {cell.name} est={est_cell:.1f}s", flush=True)
        results, paths = {}, {}
        for r in routes:
            if r in skipped:
                continue
            seq += 1
            res = run_child(cfg, cell, r, f"run{seq:05d}_{cell.name}_{r}")
            results[r] = res
            if res["status"] == "MEASURED":
                paths[r] = res["npz"]
                startup = res.get("process_s", res["child_s"]) - sum(res["walls"]) - res["plan_s"]
                model.add(cell, r, res.get("process_s", res["child_s"]), max(startup, 0.0))
        equal, ref_route = compare_outputs(paths)
        for p in paths.values():
            Path(p).unlink(missing_ok=True)
        for r in routes:
            if r in skipped:
                rows.append(csv_row(cfg, cell, r, "NOT_RUN", skipped[r], ests[cell][r]))
                continue
            row = csv_row(cfg, cell, r, results[r]["status"], "", ests[cell][r], results[r])
            if r in paths:
                row["outputs_equal"] = "" if equal is None else equal
                row["reference_route"] = ref_route or ""
            rows.append(row)
        done.add(cell)
        flush()
    summary = summarize(cfg, rows, time.perf_counter() - t_start, argv or [])
    (cfg.out_dir / "scale_grid_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def summarize(cfg: BenchConfig, rows: list[dict], wall_s: float, argv: list[str]) -> dict:
    measured = [r for r in rows if r["status"] == "MEASURED"]
    cells = sorted({r["cell"] for r in measured})
    full = [c for c in cells if {r["route"] for r in measured if r["cell"] == c} >= set(cfg.routes)]
    by = {(r["cell"], r["route"]): r for r in measured}
    routes = {}
    for route in cfg.routes:
        p50 = [by[c, route]["wall_p50_s"] for c in cells if (c, route) in by]
        routes[route] = {"cells_measured": len(p50),
                         "sum_wall_p50_s_common_cells": round(sum(by[c, route]["wall_p50_s"] for c in full), 4),
                         "sum_wall_p95_s_common_cells": round(sum(by[c, route]["wall_p95_s"] for c in full), 4),
                         "median_cell_wall_p50_s": round(_percentile(p50, 50), 4) if p50 else None}
    ladder = [r for r in ("independent", "shared_scan", "shared_map", "shared_block", "shared_ring") if r in cfg.routes]
    shape = {r["cell"]: (r["alphas"], r["families"], r["window"], r["coverage"], r["mask"]) for r in measured}
    first = cfg.pinned[0].name if cfg.pinned else None
    base = first if first in cells else (min(cells, key=shape.get) if cells else None)   # first pinned, else smallest

    def ratios(a: str, b: str, cs: list[str]) -> dict:
        out = {}
        for k in ("opens", "bytes_read", "map_builds", "wall_p50_s"):
            vals = [by[c, a][k] / by[c, b][k] for c in cs if (c, a) in by and (c, b) in by and by[c, b][k]]
            out[k] = {"median": round(_percentile(vals, 50), 3), "cells": len(vals)} if vals else None
        return out
    gains = {f"{a}->{b}": ratios(a, b, cells) for a, b in zip(ladder, ladder[1:])}
    if "independent" in cfg.routes and "shared_ring" in cfg.routes:
        gains["independent->shared_ring"] = ratios("independent", "shared_ring", cells)
    base_ratios = ratios("independent", "shared_ring", [base]) if base else None
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ("MEASURED", "NOT_RUN", "FAILED", "TIMEOUT")}
    equal = [r["outputs_equal"] for r in measured if r["outputs_equal"] != ""]
    summary = {
        "benchmark": "LT-003 A13 scale grid (synthetic data, measured on this machine; not production numbers)",
        "environment": environment(cfg, argv), "config": config_to_json(cfg), "grid_wall_s": round(wall_s, 1),
        "cells_total": len(grid_cells(cfg.grid)), "cells_measured": len(cells), "cells_all_routes": len(full),
        "cells_not_run": len({r["cell"] for r in rows} - set(cells)),
        "rows_by_status": counts, "outputs_equal_all_measured": bool(equal) and all(e is True for e in equal),
        "repeats_per_route": cfg.repeats, "p95_note": f"P95 over n={cfg.repeats} repeats (interpolated)",
        "routes": routes,
        "gains_note": "ratio = earlier route / later route, median over cells measured in both; "
                      "independent->shared_scan is the Shared Scan increment (opens, bytes); estimates are never mixed in",
        "gains": gains, "base_cell": base, "base_cell_independent_over_shared_ring": base_ratios}
    print(json.dumps({"cells_measured": len(cells), "rows_by_status": counts,
                      "outputs_equal_all_measured": summary["outputs_equal_all_measured"],
                      "routes": routes, "base_cell": base, "base_ratio": base_ratios}, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--child-config", type=Path)
    parser.add_argument("--child-cell")
    parser.add_argument("--child-route")
    parser.add_argument("--child-out", type=Path)
    parser.add_argument("--child-result", type=Path)
    args = parser.parse_args(argv)
    if args.child_config:
        cfg = config_from_json(json.loads(args.child_config.read_text()))
        out = run_cell_route(cfg, Cell(**json.loads(args.child_cell)), args.child_route, args.child_out)
        args.child_result.write_text(json.dumps(out))
        return 0
    if args.config is None:
        parser.error("--config is required")
    summary = run_grid(load_config(args.config), ["-m", "quant_engine.eval.access.bench", *argv])
    bad = summary["rows_by_status"].get("FAILED", 0) + summary["rows_by_status"].get("TIMEOUT", 0)
    unequal = summary["cells_measured"] and not summary["outputs_equal_all_measured"]
    return 1 if bad or unequal or not summary["cells_measured"] else 0


if __name__ == "__main__":
    sys.exit(main())
