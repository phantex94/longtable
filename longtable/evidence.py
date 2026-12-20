"""S4 combined-chain evidence: one planner for Barra + Ridge, run-mode parity, faults, ridge unchanged by Barra.

Each check returns a dict with `pass` and readable detail; acceptance turns them into
correctness rows (variant "chain") next to the case rows.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

from .api import Calendar, OutputStore, Status, frames_identical, parse_time
from .utils.comparison import compare_stores
from .config import PipelineConfig
from . import chain

DATA_GAPS = {"missing_partition", "not_committed", "not_available_at_cutoff", "corrupt_partition",
             "history_window_incomplete", "parent_degraded", "model_not_ready"}
CHAIN_NUMERIC_TOL = 1e-9   # Ridge infer tolerance (provisional O1); Barra + Ridge share one store


def _run(cfg: PipelineConfig, mode: str, label: str) -> tuple[PipelineConfig, float]:
    """One run of the chain in `mode` into its own store (fixture shared through the same folder name)."""
    run = replace(cfg, work_dir=cfg.work_dir / "evidence" / label, run=replace(cfg.run, mode=mode))
    shutil.rmtree(run.work_dir, ignore_errors=True)
    (run.work_dir / "fixtures").mkdir(parents=True)
    chain.fixture_root(run).symlink_to(chain.fixture_root(cfg).resolve(), target_is_directory=True)
    t0 = time.perf_counter()
    chain.run(run)
    return run, (time.perf_counter() - t0) * 1e3


def same_planner(run: PipelineConfig) -> dict:
    """T-08: every group has a receipt for every use_day; L2/L3 parents are same-use_day; one snapshot."""
    receipts = OutputStore(chain.store_root(run) / "alpha").receipts()
    days = {d.isoformat() for d in chain.use_days(run)}
    groups = {r.output_group for r in receipts}
    by = {(r.output_group, r.use_day): r for r in receipts}
    missing = [f"{g}:{d}" for g in groups for d in days if (g, d) not in by]
    wrong_parent = [r.key for r in receipts for p in r.parents if p.split(":")[1] != r.use_day]
    snapshots = {r.snapshot for r in receipts}
    ok = not missing and not wrong_parent and len(snapshots) == 1
    return {"pass": ok, "groups": sorted(groups), "use_days": len(days), "receipts": len(receipts),
            "missing": missing[:10], "parent_day_mismatch": wrong_parent[:10], "snapshots": sorted(snapshots)}


def fault_statuses(run: PipelineConfig) -> dict:
    """Timing scenario: each Barra group is FRESH exactly when its latest alpha partition is legal at the cutoff
    (checked from the manifest, independently of the planner); degraded days carry a data-gap reason."""
    root = chain.fixture_root(run)
    cal = Calendar.from_json(root / "calendar.json")
    lines = [json.loads(t) for t in (root / "partitions.jsonl").read_text().splitlines() if t.strip()]
    receipts = OutputStore(chain.store_root(run) / "alpha").receipts()
    book = chain.book_of(run)
    bad, table = [], {}
    for r in receipts:
        if not r.output_group.startswith("book_"):
            continue
        g = int(r.output_group.split("_")[1])
        d = date.fromisoformat(r.use_day)
        raw_day = cal.prev_td(d, 1).isoformat()
        cutoff = cal.cutoff(d)
        legal = any(x["dataset"] == book.fixture.dataset(g) and x["file_day"] == raw_day and
                    x["status"] == "committed" and parse_time(x["available_time"]) <= cutoff for x in lines)
        fresh = r.status == Status.FRESH
        table.setdefault(r.use_day, set()).add(f"{r.status.value}:{r.fallback_reason}:{r.row_count}")
        if fresh != legal or (not fresh and r.status == Status.FALLBACK and r.fallback_reason not in DATA_GAPS):
            bad.append(r.key)
    mixed = {d: sorted(s) for d, s in table.items() if len(s) > 1}
    return {"pass": not bad and not mixed, "violations": bad[:10], "days_with_mixed_group_status": mixed,
            "per_day": {d: sorted(s)[0] for d, s in sorted(table.items())},
            "degraded_days": sum(1 for s in table.values() if not next(iter(s)).startswith("FRESH")),
            "empty_fresh_days": sum(1 for s in table.values() if next(iter(s)).endswith(":0")
                                    and next(iter(s)).startswith("FRESH"))}


def ridge_unchanged(run: PipelineConfig, ridge_out: Path) -> dict:
    """Ridge outputs of the chain equal a ridge-only run on the ridge part (frames bitwise, statuses equal)."""
    a = OutputStore(chain.store_root(run) / "alpha")
    b = OutputStore(ridge_out / "alpha")
    rb = {(r.output_group, r.use_day): r for r in b.receipts()}
    diffs, compared = [], 0
    for r in a.receipts():
        if r.output_group.startswith("book_"):
            continue
        other = rb.get((r.output_group, r.use_day))
        compared += 1
        if other is None or other.status != r.status or other.fallback_reason != r.fallback_reason or \
                other.model_ref != r.model_ref or bool(other.path) != bool(r.path) or \
                (r.path and not frames_identical(a.read(r), b.read(other))):
            diffs.append(f"{r.output_group}:{r.use_day}")
    return {"pass": compared > 0 and not diffs and compared == len(rb), "compared": compared,
            "ridge_only_receipts": len(rb), "differences": diffs[:10]}


def chain_evidence(cfg: PipelineConfig, out: Path) -> dict:
    """Base fixture: full / incremental / sharded parity + same planner + ridge unchanged; timing: faults."""
    out.mkdir(parents=True, exist_ok=True)
    chain.build_fixture(cfg)
    from .utils.environment import _git_revision
    result = {"config": cfg.source, "git_revision": _git_revision(), "fixture": chain.fixture_name(cfg), "timings_ms": {}}
    runs = {}
    for mode in ("full", "incremental", "sharded"):
        runs[mode], result["timings_ms"][mode] = _run(cfg, mode, f"base-{mode}")
    full = chain.store_root(runs["full"]) / "alpha"
    result["parity"] = {m: compare_stores(chain.store_root(runs[m]) / "alpha", full) for m in ("incremental", "sharded")}
    result["same_planner"] = same_planner(runs["full"])
    result["status_counts"] = chain.status_counts(runs["full"])
    if cfg.ridge is not None:
        from .models.ridge.lab import RidgeLab, run_full
        rc = chain._ridge_cfg(cfg)
        part = cfg.work_dir / "fixtures" / chain.PARTS / f"{chain.fixture_name(cfg)}-ridge"
        ridge_out = cfg.work_dir / "evidence" / "ridge-only"
        shutil.rmtree(ridge_out, ignore_errors=True)
        run_full(RidgeLab(part, ridge_out, rc.profile, rc.series, snapshot=chain.fixture_name(cfg)))
        result["ridge_unchanged"] = ridge_unchanged(runs["full"], ridge_out)
    timing = replace(cfg, scenario="timing", work_dir=cfg.work_dir / "timing")
    chain.build_fixture(timing)
    t_full, result["timings_ms"]["timing_full"] = _run(timing, "full", "timing-full")
    t_inc, result["timings_ms"]["timing_incremental"] = _run(timing, "incremental", "timing-incremental")
    result["timing_parity"] = compare_stores(chain.store_root(t_inc) / "alpha", chain.store_root(t_full) / "alpha")
    result["timing_status_counts"] = chain.status_counts(t_full)
    result["faults"] = fault_statuses(t_full) if cfg.barra is not None else {"pass": None}
    modes = list(result["parity"].values()) + [result["timing_parity"]]
    result["parity_semantic_pass"] = all(m["semantic_exact"] and m["mask_exact"] and m["receipts"] > 0 for m in modes)
    result["parity_numeric_pass"] = all(
        m.get("max_abs_diff") is not None and m["max_abs_diff"] <= CHAIN_NUMERIC_TOL for m in modes
    )
    result["parity_bitwise"] = all(m["bitwise_equal"] for m in modes) and result["parity_numeric_pass"]
    result["numeric_tol"] = CHAIN_NUMERIC_TOL
    (out / "chain.json").write_text(json.dumps(result, indent=2, default=str))
    return result
