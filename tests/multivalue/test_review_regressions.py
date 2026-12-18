"""Regression tests for LTQE-7 review findings owned by LTQE-5 (#10, #13, #15, #21, alpha split)."""
from __future__ import annotations

import csv
import inspect
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
import yaml

from quant_engine.access import Alpha, AlphaMetaError, FamilyRegistry, load_alpha, load_alphas
from quant_engine.access.multivalue import DAY_NS, asof_view
from quant_engine.eval.multivalue import acceptance as mv_acc
from quant_engine.operators.multivalue import alphas as mv_alphas
from quant_engine.eval.multivalue import latency as mv_lat
from quant_engine.eval.multivalue import pipeline as mv_pipe
from quant_engine.operators.multivalue.case import GROUPS, CaseParams, case_alphas, case_specs
from quant_engine.operators.multivalue.config import load_config
from quant_engine.records import Refusal
from quant_engine.segmented import SegmentedBlock

from . import oracle
from .helpers import frame_of, okw, run_all

ROOT = Path(__file__).resolve().parents[2]


def _cfg_with(tmp_path: Path, name: str, **change):
    raw = yaml.safe_load((ROOT / "configs" / "multivalue" / "tiny.yaml").read_text())
    for dotted, value in change.items():
        node, *rest = dotted.split("__")
        if rest:
            raw[node][rest[0]] = value
        else:
            raw[node] = value
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path, base=tmp_path)


# ---------------------------------------------------------------------- #10 future forecasts / timestamps
def test_10_probe_impossible_future_forecast_quarantined():
    """LTQE-7 probe 10: Jan 1 view with EPS dated Jan 3 (event > known and event > file_day) is refused."""
    z = SegmentedBlock.build(
        [1], [1], [[88.0]], ("eps",), ("analyst",),
        {"analyst": [1], "revision": [1], "sequence": [1],
         "event_ns": [2 * DAY_NS], "known_ns": [0], "file_day": [0]},
    )
    with pytest.raises(Refusal, match="event_after_known"):
        asof_view(z, date(1970, 1, 1), 7, timezone.utc)


def test_10_event_after_file_day_quarantined_even_when_known_later():
    """A partition for file_day Jan 1 cannot hold a record whose event_day is Jan 3."""
    z = SegmentedBlock.build(
        [1], [1], [[88.0]], ("eps",), ("analyst",),
        {"analyst": [1], "revision": [1], "sequence": [1],
         "event_ns": [2 * DAY_NS], "known_ns": [2 * DAY_NS + 3600 * 10**9], "file_day": [0]},
    )
    with pytest.raises(Refusal, match="event_after_file_day"):
        asof_view(z, date(1970, 1, 3), 7, timezone.utc)


def test_10_bounds_applied_before_latest_revision():
    """Future economic-day or post-cutoff revisions must not shadow earlier eligible revisions."""
    # rev 0 on Jan 1 (valid), rev 1 on Jan 3 (internally valid future day)
    z = SegmentedBlock.build(
        [1], [1, 1], [[10.0], [88.0]], ("eps",), ("analyst",),
        {"analyst": [1, 1], "revision": [0, 1], "sequence": [1, 2],
         "event_ns": [10 * 3600 * 10**9, 2 * DAY_NS + 10 * 3600 * 10**9],
         "known_ns": [19 * 3600 * 10**9, 2 * DAY_NS + 19 * 3600 * 10**9],
         "file_day": [0, 2]},
    )
    view = asof_view(z, date(1970, 1, 1), 7, timezone.utc)
    assert view.values.ravel().tolist() == [10.0]
    assert view.columns["revision"].tolist() == [0]

    # rev 0 known before cutoff, rev 1 known after cutoff (same file_day Jan 1)
    z2 = SegmentedBlock.build(
        [1], [1, 1], [[12.0], [99.0]], ("eps",), ("analyst",),
        {"analyst": [1, 1], "revision": [0, 1], "sequence": [1, 2],
         "event_ns": [10 * 3600 * 10**9, 15 * 3600 * 10**9],
         "known_ns": [19 * 3600 * 10**9, DAY_NS + 9 * 3600 * 10**9],
         "file_day": [0, 0]},
    )
    cutoff = datetime(1970, 1, 2, 8, 30, tzinfo=timezone.utc)
    view2 = asof_view(z2, date(1970, 1, 1), 7, timezone.utc, cutoff=cutoff)
    assert view2.values.ravel().tolist() == [12.0]
    assert view2.columns["revision"].tolist() == [0]


def test_10_future_event_in_partition_quarantines_engine_and_oracle(tc04_copy, tmp_path, P):
    """Injecting a future event_time into a committed partition quarantines mv_active and matches oracle."""
    cal = oracle.sessions(tc04_copy)
    k = P.lookback + 10
    lines = [json.loads(t) for t in (tc04_copy / "partitions.jsonl").read_text().splitlines() if t.strip()]
    target = next(x for x in lines if x["file_day"] == cal[k].isoformat())
    frame = pl.read_parquet(tc04_copy / target["path"])
    assert frame.height > 0
    future_ev = (datetime.combine(cal[k] + timedelta(days=2), datetime.min.time(), oracle._tz(tc04_copy))
                 .replace(hour=10).isoformat())
    first = frame.head(1).with_columns(pl.lit(future_ev).alias("event_time"))
    frame = pl.concat([first, frame.slice(1)])
    frame.write_parquet(tc04_copy / target["path"])
    di = cal[k + 1]
    ostatus, oreason = oracle.active_set(tc04_copy, di, **okw(P))
    assert ostatus == "QUARANTINED" and oreason in ("event_after_known", "event_after_file_day")
    assert oracle.expected_status(tc04_copy, di, **okw(P))[0] == "QUARANTINED"
    eng = run_all(tc04_copy, tmp_path / "store", P, days=cal[k - 1:k + 2])
    r = frame_of(eng, "mv_active", di)[0]
    assert r.status.value == "QUARANTINED" and r.row_count == 0
    child = frame_of(eng, "mv_agg", di)[0]
    assert (child.status.value, child.fallback_reason) == ("FALLBACK", "parent_degraded")


# ---------------------------------------------------------------------- #13 fixture identity & snapshot allocation
def test_13_mismatched_seed_faults_registry_or_masks_allocates_new_snapshot(tmp_path):
    """LTQE-7 probe 13 (multivalue): changing seed/faults/registry/masks allocates a new snapshot, never reuses wrong one."""
    cfg1 = _cfg_with(tmp_path, "seed_default", mock__seed=261219)
    p1 = mv_pipe.prepare(cfg1)
    assert p1["fixture"] == "generated" and p1["seed"] == 261219 and Path(p1["path"]) == cfg1.fixture
    assert mv_pipe.prepare(cfg1)["fixture"] == "reused"

    # Seed mismatch: must not reuse seed 261219 or overwrite original fixture
    cfg_seed = _cfg_with(tmp_path, "seed_1234", mock__seed=1234)
    p2 = mv_pipe.prepare(cfg_seed)
    assert p2["fixture"] == "generated" and p2["allocated"] is True
    snap2 = Path(p2["path"])
    assert snap2 != cfg1.fixture and "seed1234" in snap2.name
    assert json.loads((snap2 / "run_manifest.json").read_text())["seed"] == 1234
    assert json.loads((cfg1.fixture / "run_manifest.json").read_text())["seed"] == 261219
    assert mv_pipe.prepare(cfg_seed)["fixture"] == "reused"
    assert Path(mv_pipe.prepare(cfg_seed)["path"]) == snap2

    # Scenario (faults) mismatch
    cfg_fault = _cfg_with(tmp_path, "faulted", mock__seed=261219, mock__faults=["missing@5"])
    p3 = mv_pipe.prepare(cfg_fault)
    assert p3["fixture"] == "generated" and p3["allocated"] is True
    assert json.loads((Path(p3["path"]) / "run_manifest.json").read_text())["faults"] == ["missing@5"]

    # Registry mismatch on original fixture
    fam_path = cfg1.fixture / "families" / "analyst" / "eps.json"
    orig_fam = json.loads(fam_path.read_text())
    fam_path.write_text(json.dumps({**orig_fam, "di_shift_back_days": 2}))
    p4 = mv_pipe.prepare(cfg1)
    assert p4["fixture"] == "generated" and p4["allocated"] is True and Path(p4["path"]) != cfg1.fixture
    assert json.loads((Path(p4["path"]) / "families" / "analyst" / "eps.json").read_text()) == orig_fam

    # Masks mismatch on allocated snapshot spec
    spec_path = Path(p4["path"]) / mv_pipe.FIXTURE_SPEC_FILE
    bad_spec = json.loads(spec_path.read_text())
    bad_spec["masks"]["null_share"] = 0.99
    spec_path.write_text(json.dumps(bad_spec))
    p5 = mv_pipe.prepare(cfg1)
    assert p5["fixture"] == "generated" and Path(p5["path"]) != Path(p4["path"])


# ---------------------------------------------------------------------- #15 failed latency must fail M-07
def test_15_probe_failed_latency_never_passes_on_stale_summary(tmp_path):
    """LTQE-7 probe 15: injected run_latency exception over prior summary fails M-07 and retains cause."""
    out_dir = tmp_path / "mv"
    out_dir.mkdir()
    stale = out_dir / "daily_latency_summary.json"
    stale.write_text(json.dumps({"summary": {"single": {"all_fresh": True, "runs": 1, "p50_ms": 1, "p95_ms": 1}}}))
    mc = replace(mv_acc.load_config("configs/multivalue/tiny.yaml"), out_dir=out_dir)
    with patch.object(mv_acc, "load_config", return_value=mc), \
            patch("quant_engine.eval.multivalue.latency.run_latency", side_effect=RuntimeError("failed")), \
            patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
            patch("quant_engine.utils.environment._git_revision", return_value="new"), \
            patch("quant_engine.utils.environment._environment", return_value={}), \
            patch("builtins.print"):
        rc = mv_acc.main("configs/multivalue/tiny.yaml")
    assert rc == 1
    assert not stale.exists()
    rows = list(csv.DictReader((out_dir / "correctness.csv").open()))
    m07 = [r for r in rows if r["test_id"] == "M-07"]
    assert len(m07) == 1 and m07[0]["actual_status"] == "FAIL" and m07[0]["semantic_pass"] == "false"
    assert "RuntimeError: failed" in m07[0]["notes"]
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    assert manifest["semantic_exact"] == "FAIL"
    assert "RuntimeError: failed" in (manifest["stop_reason"] or "")


def test_15_noop_or_disabled_latency_cannot_reuse_stale_summary(tmp_path):
    """A run_latency that produces no fresh summary fails M-07; timings=False marks M-07 NOT_RUN."""
    out_dir = tmp_path / "mv_noop"
    out_dir.mkdir()
    (out_dir / "daily_latency_summary.json").write_text(
        json.dumps({"summary": {"single": {"all_fresh": True, "runs": 1, "p50_ms": 1, "p95_ms": 1}}})
    )
    mc = replace(mv_acc.load_config("configs/multivalue/tiny.yaml"), out_dir=out_dir)
    with patch.object(mv_acc, "load_config", return_value=mc), \
            patch("quant_engine.eval.multivalue.latency.run_latency", return_value={}), \
            patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
            patch("quant_engine.utils.environment._git_revision", return_value="new"), \
            patch("quant_engine.utils.environment._environment", return_value={}), \
            patch("builtins.print"):
        rc = mv_acc.main("configs/multivalue/tiny.yaml", timings=True)
    assert rc == 1
    m07 = [r for r in csv.DictReader((out_dir / "correctness.csv").open()) if r["test_id"] == "M-07"]
    assert m07[0]["actual_status"] == "FAIL"

    (out_dir / "daily_latency_summary.json").write_text(
        json.dumps({"summary": {"single": {"all_fresh": True, "runs": 1, "p50_ms": 1, "p95_ms": 1}}})
    )
    with patch.object(mv_acc, "load_config", return_value=mc), \
            patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
            patch("quant_engine.utils.environment._git_revision", return_value="new"), \
            patch("quant_engine.utils.environment._environment", return_value={}), \
            patch("builtins.print"):
        mv_acc.main("configs/multivalue/tiny.yaml", timings=False)
    m07_off = [r for r in csv.DictReader((out_dir / "correctness.csv").open()) if r["test_id"] == "M-07"]
    assert m07_off[0]["actual_status"] == "NOT_RUN"


# ---------------------------------------------------------------------- #21 driver vs child worker RSS
def test_21_latency_separates_driver_and_child_worker_rss(tmp_path):
    """LTQE-7 probe 21 (multivalue): fresh_process reports child's own peak RSS, never driver RUSAGE_SELF."""
    cfg = _cfg_with(tmp_path, "lat_rss", latency={"history_days": 2, "days": 1, "warmup_runs": 0,
                                                  "repetitions": 1, "threads": 1, "fresh_process": True})
    sentinel_driver_peak = 99999.0
    with patch.object(mv_lat, "self_peak_rss_mb", return_value=sentinel_driver_peak), \
            patch.object(mv_pipe, "self_peak_rss_mb", return_value=sentinel_driver_peak):
        out = mv_lat.run_latency(cfg)
    rows = list(csv.DictReader((cfg.out_dir / "daily_latency.csv").open()))
    single = [r for r in rows if r["mode"] == "single"][0]
    fresh = [r for r in rows if r["mode"] == "fresh_process"][0]

    assert single["rss_scope"] == "driver_in_process"
    assert single["worker_peak_rss_mb"] == ""
    assert float(single["driver_peak_rss_mb"]) == sentinel_driver_peak
    assert float(single["driver_rss_mb"]) > 0
    assert float(single["aggregate_rss_mb"]) == float(single["driver_rss_mb"])

    assert fresh["rss_scope"] == "child_worker_peak"
    assert float(fresh["driver_peak_rss_mb"]) == sentinel_driver_peak
    assert 0 < float(fresh["worker_peak_rss_mb"]) < 5000.0
    assert float(fresh["peak_rss_mb"]) == float(fresh["worker_peak_rss_mb"])
    assert float(fresh["aggregate_rss_mb"]) == pytest.approx(
        round(float(fresh["driver_rss_mb"]) + float(fresh["worker_peak_rss_mb"]), 1), abs=0.2
    )
    summary = out["summary"]
    assert summary["single"]["worker_peak_rss_mb_max"] is None
    assert summary["fresh_process"]["worker_peak_rss_mb_max"] == float(fresh["worker_peak_rss_mb"])


# ---------------------------------------------------------------------- Major #1 alpha .py + .json split
def test_multivalue_alphas_split_into_individual_py_and_json_files(tc04_root):
    """All 4 TC04 alphas live in individual alphas/multivalue/<name>.{py,json} files and validate via load_alpha."""
    loaded = load_alphas(mv_alphas.ALPHAS_DIR)
    assert sorted(a.meta.name for a in loaded) == sorted(GROUPS)
    for name in GROUPS:
        json_path = mv_alphas.ALPHAS_DIR / f"{name}.json"
        py_path = mv_alphas.ALPHAS_DIR / f"{name}.py"
        assert json_path.is_file() and py_path.is_file()
        a = load_alpha(json_path)
        assert isinstance(a, Alpha) and a.meta.name == name
    # quant_engine/operators/multivalue/alphas.py must not define Alpha subclasses inline
    inline_alphas = [c for _, c in inspect.getmembers(mv_alphas, inspect.isclass)
                     if issubclass(c, Alpha) and c is not Alpha and c.__module__ == mv_alphas.__name__]
    assert inline_alphas == []

    # case_alphas + case_specs respect YAML overrides and validate them through parse_meta
    reg = FamilyRegistry.load(tc04_root / "families")
    alphas = case_alphas(CaseParams(lookback=10, staleness_days=12))
    assert tuple(a.meta.name for a in alphas) == GROUPS
    assert tuple(a.meta.level for a in alphas) == ("L1", "L1", "L2", "L3")
    assert alphas[0].meta.reads[0].lookback == 10 and alphas[0].meta.params["staleness_days"] == 12
    specs = case_specs(reg, CaseParams(lookback=10, staleness_days=12))
    assert tuple(s.name for s in specs) == GROUPS
    with pytest.raises(AlphaMetaError):
        mv_alphas.load_multivalue_alpha("mv_active", overrides={"outputs": ["eps__filled"]})
