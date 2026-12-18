"""TC04 pipeline functions: each takes one MultivalueConfig (from YAML) and returns a JSON-able summary."""
from __future__ import annotations

import json
import resource
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import dask

from mock.tc04 import FAMILY_JSON, PROFILES, generate
from ..api import run_use_day
from .case import GROUPS, case_engine, run_days
from .config import MultivalueConfig

FIXTURE_SPEC_FILE = "fixture_spec.json"


def self_peak_rss_mb() -> float:
    """Cumulative peak resident set of this process in MiB (ru_maxrss: bytes on macOS, KiB on Linux)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 2**10


def current_rss_mb() -> float:
    """Current resident set size of this process in MiB."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return self_peak_rss_mb()


def expected_fixture_spec(cfg: MultivalueConfig) -> dict:
    """Logical identity of the mock fixture: generator, seed, shape, scenario, masks and registry."""
    p = PROFILES[cfg.mock.profile]
    registry = json.loads(FAMILY_JSON.read_text())
    return {
        "generator": "mock.tc04",
        "case": "tc04_analyst_eps",
        "profile": cfg.mock.profile,
        "seed": cfg.mock.seed,
        "shape": {"sessions": p.sessions, "instruments": p.instruments, "analysts": p.analysts,
                  "start": p.start, "rate": p.rate},
        "scenario": {"faults": list(cfg.mock.faults)},
        "masks": {"empty_every": p.empty_every, "late_share": p.late_share, "null_share": p.null_share},
        "registry": registry,
    }


def _is_empty_target(path: Path) -> bool:
    return not path.exists() or (path.is_dir() and not any(path.iterdir()))


def _fixture_matches(path: Path, cfg: MultivalueConfig) -> bool:
    """Direct content check: reuse only when generator, seed, shape, scenario, masks and registry match."""
    spec = expected_fixture_spec(cfg)
    req = (path / "run_manifest.json", path / "calendar.json", path / "symbol_master.json",
           path / "partitions.jsonl", path / "families" / "analyst" / "eps.json")
    if not all(f.is_file() for f in req):
        return False
    try:
        manifest = json.loads(req[0].read_text())
        cal = json.loads(req[1].read_text())
        sym = json.loads(req[2].read_text())
        fam = json.loads(req[4].read_text())
    except (OSError, json.JSONDecodeError):
        return False
    shape = spec["shape"]
    if (manifest.get("status") != "complete" or manifest.get("case") != spec["case"]
            or manifest.get("profile") != spec["profile"] or manifest.get("seed") != spec["seed"]
            or manifest.get("sessions") != shape["sessions"] or manifest.get("instruments") != shape["instruments"]
            or manifest.get("analysts") != shape["analysts"] or manifest.get("faults") != spec["scenario"]["faults"]
            or manifest.get("family_shift") != spec["registry"]["di_shift_back_days"]):
        return False
    if fam != spec["registry"]:
        return False
    sessions = cal.get("sessions") or []
    if len(sessions) != shape["sessions"] or sessions[0] != shape["start"]:
        return False
    if len(sym.get("entries") or []) != shape["instruments"]:
        return False
    spec_file = path / FIXTURE_SPEC_FILE
    if spec_file.is_file():
        try:
            if json.loads(spec_file.read_text()) != spec:
                return False
        except (OSError, json.JSONDecodeError):
            return False
    return True


def _allocate_snapshot(cfg: MultivalueConfig) -> tuple[Path, bool]:
    """Return (snapshot_dir, reused); allocate a readable sibling snapshot when cfg.fixture mismatches."""
    if _is_empty_target(cfg.fixture):
        return cfg.fixture, False
    if _fixture_matches(cfg.fixture, cfg):
        return cfg.fixture, True
    fault_tag = f"-faults{len(cfg.mock.faults)}" if cfg.mock.faults else ""
    base_name = f"{cfg.fixture.name}-{cfg.mock.profile}-seed{cfg.mock.seed}{fault_tag}"
    seq = 1
    while True:
        cand = cfg.fixture.parent / (base_name if seq == 1 else f"{base_name}-{seq}")
        if _is_empty_target(cand):
            return cand, False
        if _fixture_matches(cand, cfg):
            return cand, True
        seq += 1


def prepare_fixture(cfg: MultivalueConfig) -> tuple[Path, dict]:
    """Reuse an identical fixture or generate into a clean snapshot directory without overwriting mismatches."""
    target, reused = _allocate_snapshot(cfg)
    if reused:
        return target, {"fixture": "reused", "snapshot": target.name, "path": str(target),
                        "allocated": target != cfg.fixture, "profile": cfg.mock.profile, "seed": cfg.mock.seed}
    summary = generate(target, profile=cfg.mock.profile, seed=cfg.mock.seed, faults=cfg.mock.faults)
    (target / FIXTURE_SPEC_FILE).write_text(json.dumps(expected_fixture_spec(cfg), indent=2))
    return target, {"fixture": "generated", "snapshot": target.name, "path": str(target),
                    "allocated": target != cfg.fixture, **summary}


def fixture_dir(cfg: MultivalueConfig) -> Path:
    """Return the verified fixture directory for cfg, allocating a new snapshot on mismatch."""
    return prepare_fixture(cfg)[0]


def prepare(cfg: MultivalueConfig) -> dict:
    """Generate or reuse a matching mock fixture; allocates a new snapshot on spec mismatch."""
    return prepare_fixture(cfg)[1]


def store_of(cfg: MultivalueConfig, name: str = "store"):
    return cfg.work_dir / name


def run(cfg: MultivalueConfig, days: list[date] | None = None, store_name: str = "store") -> dict:
    """Every use_day (or `days`) of the four groups, full / incremental / Dask date shards (run.mode)."""
    fixture_path, prep = prepare_fixture(cfg)
    store = store_of(cfg, store_name)
    eng = case_engine(fixture_path, store, cfg.params, snapshot=cfg.profile)
    days = list(days or eng.calendar.sessions)
    t0 = time.perf_counter()
    if cfg.run.mode == "full":
        for d in days:
            run_use_day(eng, d)
    elif cfg.run.mode == "incremental":
        for d in days:
            run_use_day(case_engine(fixture_path, store, cfg.params, snapshot=cfg.profile), d)
    else:
        iso = [d.isoformat() for d in days]
        blocks = [iso[i:i + cfg.run.shard_days] for i in range(0, len(iso), cfg.run.shard_days)]
        dask.compute(*[dask.delayed(run_days)(str(fixture_path), str(store), b, cfg.params, cfg.profile)
                       for b in blocks], scheduler=cfg.run.scheduler, num_workers=cfg.run.workers)
    seconds = time.perf_counter() - t0
    eng = case_engine(fixture_path, store, cfg.params, snapshot=cfg.profile)
    statuses = {g: Counter() for g in GROUPS}
    for r in eng.store.receipts():
        statuses[r.output_group][r.status.value] += 1
    return {"command": "multivalue run", "mode": cfg.run.mode, "days": len(days), "seconds": round(seconds, 3),
            "statuses": {g: dict(c) for g, c in statuses.items()}, "store": store.name, "mock": prep["fixture"],
            "snapshot": prep["snapshot"]}


def update_day(cfg: MultivalueConfig, store: Path, day: date) -> dict:
    """Open a fresh engine on `store` and run every TC04 group at `day`; wall ms, stage ms, RSS and counts."""
    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    eng = case_engine(cfg.fixture, store, cfg.params, snapshot=cfg.profile)
    open_ms = (time.perf_counter() - t0) * 1e3
    before, logged = eng.watch.snapshot(), len(eng.catalog.read_log)
    commits = eng.watch.calls.get("commit", 0)
    eng.prepare_day(day)
    receipts = {g: eng.run(g, day) for g in eng.dag.order}
    wall = (time.perf_counter() - t0) * 1e3
    rss_after = current_rss_mb()
    peak_rss = self_peak_rss_mb()
    opens: dict[str, int] = {}
    for _, purpose in eng.catalog.read_log[logged:]:
        opens[purpose] = opens.get(purpose, 0) + 1
    statuses = [r.status.value for r in receipts.values()]
    return {"wall_ms": wall, "stages": {"open": open_ms, **eng.watch.since(before)},
            "statuses": {g: r.status.value for g, r in receipts.items()},
            "fresh": statuses.count("FRESH"), "not_fresh": len(statuses) - statuses.count("FRESH"),
            "active_rows": receipts["mv_active"].row_count, "partition_reads": opens.get("read", 0),
            "integrity_checks": opens.get("integrity", 0),
            "bytes_read": eng.access.scan.bytes_read if eng.access is not None else 0,
            "commits": eng.watch.calls.get("commit", 0) - commits,
            "driver_rss_mb": max(rss_before, rss_after), "driver_peak_rss_mb": peak_rss}


def daily(cfg: MultivalueConfig, day: date, store_name: str = "store") -> dict:
    """Single-day incremental update: a fresh engine on the existing store, every group at one use_day."""
    fixture_path, _ = prepare_fixture(cfg)
    res = update_day(replace(cfg, fixture=fixture_path), store_of(cfg, store_name), day)
    return {"command": "multivalue daily", "day": day.isoformat(), "wall_ms": round(res["wall_ms"], 3),
            "stages_ms": {k: round(v, 3) for k, v in res["stages"].items()},
            "worker_rss_mb": round(res["driver_rss_mb"], 1),
            "worker_peak_rss_mb": round(res["driver_peak_rss_mb"], 1),
            **{k: v for k, v in res.items() if k not in ("wall_ms", "stages", "driver_rss_mb", "driver_peak_rss_mb")}}
