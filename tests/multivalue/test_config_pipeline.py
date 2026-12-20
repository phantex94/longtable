"""TC04 YAML config validation and the pipeline functions (run modes agree, daily = one incremental day)."""
from __future__ import annotations

import csv
import inspect
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from quant_engine.access import Alpha, AlphaMetaError, FamilyRegistry, load_alpha, load_alphas
from quant_engine.eval.access.parity import compare_store
from quant_engine.eval.multivalue import acceptance as mv_acc
from quant_engine.eval.multivalue import latency as mv_lat
from quant_engine.eval.multivalue import pipeline
from quant_engine.operators.multivalue import alphas as mv_alphas
from quant_engine.operators.multivalue.case import GROUPS, CaseParams, case_alphas, case_specs
from quant_engine.operators.multivalue.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("profile", ["tiny", "dev", "realistic"])
def test_example_configs_load(profile):
    cfg = load_config(ROOT / "configs" / "multivalue" / f"{profile}.yaml")
    assert cfg.profile == profile and cfg.mock.profile == profile and cfg.latency is not None


def _write(tmp_path: Path, name: str, **change) -> Path:
    raw = yaml.safe_load((ROOT / "configs" / "multivalue" / "tiny.yaml").read_text())
    for dotted, value in change.items():
        node, *rest = dotted.split("__")
        if rest:
            raw[node][rest[0]] = value
        else:
            raw[node] = value
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("change,match", [
    ({"alpha__lookback": 2}, "staleness_days"),
    ({"alpha__aggregates": {"x": {"how": "mode", "field": "eps"}}}, "how"),
    ({"alpha__aggregates": {"x": {"how": "mean"}}}, "'field' is required"),
    ({"run__mode": "nightly"}, "'run.mode'"),
    ({"mock__faults": ["gone@3"]}, "kind@session_index"),
    ({"extra": 1}, "unknown field"),
])
def test_invalid_config_names_the_key(tmp_path, change, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, "bad", **change), base=tmp_path)


@pytest.mark.slow
def test_pipeline_run_modes_agree_and_daily_is_idempotent(tmp_path):
    stores = {}
    for mode in ("full", "sharded", "incremental"):
        cfg = load_config(_write(tmp_path, mode, run__mode=mode, run__scheduler="threads"), base=tmp_path)
        summary = pipeline.run(cfg, store_name=f"store_{mode}")
        assert summary["statuses"]["mv_active"]["FRESH"] > 30
        stores[mode] = cfg.work_dir / f"store_{mode}"
    for mode in ("sharded", "incremental"):
        r = compare_store(stores["full"], stores[mode])
        assert r["semantic_exact"] and r["bitwise_equal"], r["differences"]
    cfg = load_config(_write(tmp_path, "full", run__mode="full"), base=tmp_path)
    last = pipeline.case_engine(cfg.fixture, stores["full"], cfg.params).calendar.sessions[-1]
    out = pipeline.daily(cfg, last, store_name="store_full")    # already committed: same receipts, no new rows
    assert out["statuses"]["mv_active"] == "FRESH" and out["commits"] == 0
    assert set(out["stages_ms"]) >= {"open", "plan"} and out["wall_ms"] > 0


@pytest.mark.slow
def test_latency_rows_carry_stage_breakdown_and_cli_daily_runs(tmp_path):
    from quant_engine import cli
    from quant_engine.book import STAGES
    from quant_engine.eval.multivalue.latency import run_latency
    path = _write(tmp_path, "lat", latency={"history_days": 2, "days": 1, "warmup_runs": 0, "repetitions": 2,
                                            "threads": 1, "fresh_process": True})
    cfg = load_config(path, base=tmp_path)
    out = run_latency(cfg)
    import csv
    rows = list(csv.DictReader((cfg.out_dir / "daily_latency.csv").open()))
    assert out["rows"] == len(rows) == 4 and {r["mode"] for r in rows} == {"single", "fresh_process"}
    for r in rows:
        assert int(r["fresh"]) == 4 and int(r["commits"]) == 4 and float(r["wall_ms"]) > 0
        staged = sum(float(r[f"{s}_ms"]) for s in STAGES)
        assert staged > 0 and abs(staged + float(r["other_ms"]) - float(r["wall_ms"])) < 0.001 * (len(STAGES) + 2)
    assert out["summary"]["single"]["all_fresh"]
    raw = yaml.safe_load(path.read_text())
    raw.update(fixture=str(cfg.fixture), work_dir=str(cfg.work_dir), out_dir=str(cfg.out_dir))
    abs_path = tmp_path / "abs.yaml"
    abs_path.write_text(yaml.safe_dump(raw))
    assert cli.main(["multivalue", "daily", "-c", str(abs_path)]) == 2          # --date is required for daily
    assert cli.main(["multivalue", "run", "-c", str(abs_path), "--dry-run"]) == 0


def _cfg_with(tmp_path: Path, name: str, **change):
    return load_config(_write(tmp_path, name, **change), base=tmp_path)


def test_mismatched_seed_faults_registry_or_masks_allocates_new_snapshot(tmp_path):
    """changing seed/faults/registry/masks allocates a new snapshot, never reuses wrong one."""
    cfg1 = _cfg_with(tmp_path, "seed_default", mock__seed=261219)
    p1 = pipeline.prepare(cfg1)
    assert p1["fixture"] == "generated" and p1["seed"] == 261219 and Path(p1["path"]) == cfg1.fixture
    assert pipeline.prepare(cfg1)["fixture"] == "reused"

    # Seed mismatch: must not reuse seed 261219 or overwrite original fixture
    cfg_seed = _cfg_with(tmp_path, "seed_1234", mock__seed=1234)
    p2 = pipeline.prepare(cfg_seed)
    assert p2["fixture"] == "generated" and p2["allocated"] is True
    snap2 = Path(p2["path"])
    assert snap2 != cfg1.fixture and "seed1234" in snap2.name
    assert json.loads((snap2 / "run_manifest.json").read_text())["seed"] == 1234
    assert json.loads((cfg1.fixture / "run_manifest.json").read_text())["seed"] == 261219
    assert pipeline.prepare(cfg_seed)["fixture"] == "reused"
    assert Path(pipeline.prepare(cfg_seed)["path"]) == snap2

    # Scenario (faults) mismatch
    cfg_fault = _cfg_with(tmp_path, "faulted", mock__seed=261219, mock__faults=["missing@5"])
    p3 = pipeline.prepare(cfg_fault)
    assert p3["fixture"] == "generated" and p3["allocated"] is True
    assert json.loads((Path(p3["path"]) / "run_manifest.json").read_text())["faults"] == ["missing@5"]

    # Registry mismatch on original fixture
    fam_path = cfg1.fixture / "families" / "analyst" / "eps.json"
    orig_fam = json.loads(fam_path.read_text())
    fam_path.write_text(json.dumps({**orig_fam, "di_shift_back_days": 2}))
    p4 = pipeline.prepare(cfg1)
    assert p4["fixture"] == "generated" and p4["allocated"] is True and Path(p4["path"]) != cfg1.fixture
    assert json.loads((Path(p4["path"]) / "families" / "analyst" / "eps.json").read_text()) == orig_fam

    # Masks mismatch on allocated snapshot spec
    spec_path = Path(p4["path"]) / pipeline.FIXTURE_SPEC_FILE
    bad_spec = json.loads(spec_path.read_text())
    bad_spec["masks"]["null_share"] = 0.99
    spec_path.write_text(json.dumps(bad_spec))
    p5 = pipeline.prepare(cfg1)
    assert p5["fixture"] == "generated" and Path(p5["path"]) != Path(p4["path"])


def test_failed_latency_never_passes_on_stale_summary(tmp_path):
    """injected run_latency exception over prior summary fails M-07 and retains cause."""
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


def test_noop_or_disabled_latency_cannot_reuse_stale_summary(tmp_path):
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


@pytest.mark.slow
def test_latency_separates_driver_and_child_worker_rss(tmp_path):
    """fresh_process reports child's own peak RSS, never driver RUSAGE_SELF."""
    cfg = _cfg_with(tmp_path, "lat_rss", latency={"history_days": 2, "days": 1, "warmup_runs": 0,
                                                  "repetitions": 1, "threads": 1, "fresh_process": True})
    sentinel_driver_peak = 99999.0
    with patch.object(mv_lat, "self_peak_rss_mb", return_value=sentinel_driver_peak), \
            patch.object(pipeline, "self_peak_rss_mb", return_value=sentinel_driver_peak):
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
