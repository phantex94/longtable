"""TC04 pipeline functions: each takes one MultivalueConfig (from YAML) and returns a JSON-able summary."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import dask

from mock.tc04 import FAMILY_JSON, PROFILES, generate
from ...api import run_use_day
from ...utils.environment import current_or_peak_rss_mb as current_rss_mb, peak_rss_mb as self_peak_rss_mb
from ...utils.fixtures import FIXTURE_SPEC_FILE, FixtureSpec, allocate_snapshot
from ...operators.multivalue.case import GROUPS, case_engine, run_days
from ...operators.multivalue.config import MultivalueConfig


def expected_fixture_spec(cfg: MultivalueConfig) -> FixtureSpec:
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


def _multivalue_matches(path: Path, spec: FixtureSpec, manifest: dict, calendar: dict) -> bool:
    shape = spec["shape"]
    family = json.loads((path / "families" / "analyst" / "eps.json").read_text())
    symbols = json.loads((path / "symbol_master.json").read_text())
    sessions = calendar.get("sessions")
    entries = symbols.get("entries") if isinstance(symbols, dict) else None
    return (manifest.get("profile") == spec["profile"]
            and all(manifest.get(k) == shape[k] for k in ("sessions", "instruments", "analysts"))
            and isinstance(spec["scenario"], dict) and manifest.get("faults") == spec["scenario"]["faults"]
            and manifest.get("family_shift") == spec["registry"]["di_shift_back_days"]
            and family == spec["registry"]
            and isinstance(sessions, list) and len(sessions) == shape["sessions"] and sessions[0] == shape["start"]
            and isinstance(entries, list) and len(entries) == shape["instruments"])


def prepare_fixture(cfg: MultivalueConfig) -> tuple[Path, dict]:
    """Reuse an identical fixture or generate into a clean snapshot directory without overwriting mismatches."""
    spec = expected_fixture_spec(cfg)
    fault_tag = f"-faults{len(cfg.mock.faults)}" if cfg.mock.faults else ""
    suffix = f"-{cfg.mock.profile}-seed{cfg.mock.seed}{fault_tag}"
    target, reused = allocate_snapshot(cfg.fixture, suffix, spec, _multivalue_matches, require_spec=False)
    if reused:
        return target, {"fixture": "reused", "snapshot": target.name, "path": str(target),
                        "allocated": target != cfg.fixture, "profile": cfg.mock.profile, "seed": cfg.mock.seed}
    summary = generate(target, profile=cfg.mock.profile, seed=cfg.mock.seed, faults=cfg.mock.faults)
    (target / FIXTURE_SPEC_FILE).write_text(json.dumps(spec, indent=2))
    return target, {"fixture": "generated", "snapshot": target.name, "path": str(target),
                    "allocated": target != cfg.fixture, **summary}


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
