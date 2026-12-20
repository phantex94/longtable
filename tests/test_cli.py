"""The one CLI: every shipped YAML validates, bad YAML is refused with the file and field, tiny commands run."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from operator import itemgetter
from pathlib import Path

import pytest
import yaml

from quant_engine import cli, registry
from quant_engine.config import ConfigError, load
from quant_engine.utils.environment import blas_env

ROOT = Path(__file__).resolve().parents[1]
COMMAND_OF = {"alpha_check": ["alpha", "check"], "sweep": ["sweep"],
              "alpha_workspace": ["alpha", "check"], "mock_dataset": ["mock", "dataset"], "prod": ["prod", "plan"],
              "access_grid": ["access", "grid"], "access_workload": ["access", "workload"],
              "pipeline": ["pipeline"], "benchmark": ["benchmark"], "acceptance": ["acceptance"], "mock": ["mock"],
              "barra": ["barra", "evaluate"], "ridge": ["ridge", "run"], "multivalue": ["multivalue", "run"]}


def shipped_configs() -> list[Path]:
    return sorted(ROOT.glob("configs/*/*.yaml"))


@pytest.mark.parametrize("path", shipped_configs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_shipped_config_validates(path, capsys, request, monkeypatch):
    if path.parent.name == "taxonomy":
        from quant_engine.utils.taxonomy import taxonomy
        assert path.name == "tags.yaml"
        assert {key: list(values) for key, values in taxonomy().items()} == yaml.safe_load(path.read_text())
        return
    if path.parent.name == "regions":
        from quant_engine.utils.config import load_regions
        assert load_regions(path.parent)[path.stem].region == path.stem
        assert cli.main(["guide", "regions", "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out) == {"command": "guide", "action": "regions", "valid": True}
        return
    case = yaml.safe_load(path.read_text()).get("case", f"{path.parent.name}_grid")
    extra = []
    if case == "alpha_workspace":
        monkeypatch.chdir(request.getfixturevalue("regional_project"))
        extra = ["--dataset", "data/mock/dataset_tiny/base/dataset.json", "--alpha-dir", "alphas"]
    if case == "prod":
        path = request.getfixturevalue("regional_project") / path.relative_to(ROOT)
    assert cli.main([*COMMAND_OF[case], "-c", str(path), *extra, "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True
    command, *actions = COMMAND_OF[case]
    assert result["command"] == command
    assert result["action"] == (actions[0] if actions else None)


def _write(tmp_path, raw: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_invalid_configs_name_file_and_field(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "configs" / "pipeline" / "tiny.yaml").read_text())
    for broken, field in (({**raw, "extra": 1}, "extra"), ({k: v for k, v in raw.items() if k != "days"}, "days"),
                          ({**raw, "days": "16"}, "days"), ({**raw, "run": {**raw["run"], "mode": "fast"}}, "run.mode"),
                          ({**raw, "barra": {**raw["barra"], "policy_from": "nope.yaml"}}, "barra.policy_from")):
        path = _write(tmp_path, broken)
        with pytest.raises(ConfigError, match=field.replace(".", r"\.")) as err:
            load(path, "pipeline")
        assert str(path) in str(err.value)
        assert cli.main(["pipeline", "-c", str(path)]) == 2
        assert "invalid_config" in capsys.readouterr().err


@pytest.mark.parametrize("field,value", [
    ("grid.windows", [True]),
    ("access.independent_cache", "false"),
    ("budget.per_cell_s", 0),
    ("dask.shards", True),
])
def test_grid_refuses_invalid_nested_fields(tmp_path, capsys, field, value):
    raw = yaml.safe_load((ROOT / "configs/access/grid_smoke.yaml").read_text())
    section, key = field.split(".")
    raw[section][key] = value
    path = _write(tmp_path, raw)
    assert cli.main(["access", "grid", "-c", str(path), "--dry-run"]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["refusal"] == "invalid_config"
    assert str(path) in error["error"] and field in error["error"]


def test_grid_refuses_invalid_yaml(tmp_path, capsys):
    path = tmp_path / "broken.yaml"
    path.write_text("grid: [")
    assert cli.main(["access", "grid", "-c", str(path), "--dry-run"]) == 2
    assert str(path) in json.loads(capsys.readouterr().err)["error"]


def test_wrong_case_for_command_is_refused(capsys):
    assert cli.main(["daily", "-c", str(ROOT / "configs/benchmark/tiny.yaml"), "--date", "2020-01-03"]) == 2
    assert "'case' must be 'pipeline'" in capsys.readouterr().err


def test_unknown_flag_is_rejected():
    with pytest.raises(SystemExit):
        cli.main(["pipeline", "-c", "configs/pipeline/tiny.yaml", "--profile", "tiny"])


@pytest.fixture
def tiny_pipeline(tmp_path) -> Path:
    raw = yaml.safe_load((ROOT / "configs" / "pipeline" / "tiny.yaml").read_text())
    raw["work_dir"] = str(tmp_path / "work")
    return _write(tmp_path, raw)


def test_pipeline_daily_backfill_tiny(tiny_pipeline, tmp_path, capsys):
    assert cli.main(["daily", "-c", str(tiny_pipeline), "--date", "2020-01-10"]) == 0
    daily = json.loads(capsys.readouterr().out)
    assert daily["status_counts"] == {"FRESH": 5, "UNAVAILABLE": 2}   # L2/L3 before the first anchor
    assert {"plan", "read", "align", "kernel", "verify", "commit"} <= set(daily["stages_ms"])
    record = json.loads(Path(daily["run_record"]).read_text())
    assert record["config_text"] == tiny_pipeline.read_text()
    assert cli.main(["backfill", "-c", str(tiny_pipeline), "--start", "2020-01-02", "--end", "2020-01-09"]) == 0
    assert json.loads(capsys.readouterr().out)["use_days"] == 6
    assert cli.main(["pipeline", "-c", str(tiny_pipeline)]) == 0
    counts = json.loads(capsys.readouterr().out)["status_counts"]
    assert counts["book:FRESH"] == 32 and counts["l3:FRESH"] == 9
    assert cli.main(["daily", "-c", str(tiny_pipeline), "--date", "2019-12-31"]) == 2


def _check_fallbacks(store, stderr, *, prior_receipts=b"", prior_events=b"", reused=0):
    def appended(name, prefix):
        data = (store / name).read_bytes()
        assert data.startswith(prefix) and data.endswith(b"\n")
        return [json.loads(line) for line in data[len(prefix):].splitlines()]

    receipts = [r for r in appended("receipts.jsonl", prior_receipts) if r["status"] == "FALLBACK"]
    events = appended("fallback.jsonl", prior_events)
    warnings = [line for line in stderr.splitlines() if "WARNING" in line and "FALLBACK" in line]
    key = itemgetter("output_group", "requested_di", "snapshot")
    expected = Counter(map(key, receipts))
    assert all(count == 1 for count in expected.values())
    assert Counter(map(key, events)) == expected
    fields = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in warnings]
    assert Counter(map(key, fields)) == expected
    assert re.findall(r"FALLBACK reuse count=(\d+)", stderr) == ([str(reused)] if reused else [])
    by_key = {key(r): r for r in receipts}
    for event in events:
        receipt = by_key[key(event)]
        assert datetime.fromisoformat(event["timestamp"]).utcoffset() is not None
        for name in ("resolved_di", "fallback_depth", "fallback_reason", "commit_seq",
                     "origin_data_day", "source_file_days", "source_snapshots"):
            assert event[name] == receipt[name]
        assert event.get("model_ref") == receipt["model_ref"]
    for warning in fields:
        receipt = by_key[key(warning)]
        for name in ("resolved_di", "fallback_depth", "fallback_reason", "model_ref"):
            if receipt[name] is not None:
                assert warning[name] == str(receipt[name])
    return events


@pytest.mark.parametrize("command", ["pipeline", "backfill"])
@pytest.mark.slow
def test_timing_fallback_audit_and_replay(tiny_pipeline, tmp_path, command):
    raw = yaml.safe_load(tiny_pipeline.read_text())
    raw["scenario"] = "timing"
    raw["run"].update(scheduler="processes", workers=2)
    config = _write(tmp_path, raw)
    store = Path(raw["work_dir"]) / "store" / "alpha"

    def run():
        result = subprocess.run([sys.executable, "-m", "quant_engine", command, "-c", str(config)],
                                cwd=ROOT, capture_output=True, text=True, env={**os.environ, **blas_env(1)})
        assert result.returncode == 0, result.stderr
        summary = json.loads(result.stdout)
        record = json.loads(Path(summary.pop("run_record")).read_text())
        assert record["summary"] == summary
        assert summary["command"] == command and summary["use_days"] == 16
        if command == "backfill":
            assert summary["topology"] == "contiguous" and summary["workers"] == 2
        return result.stderr

    events = _check_fallbacks(store, run())
    assert len(events) == 12
    assert {e["fallback_reason"] for e in events} == {
        "missing_partition", "not_available_at_cutoff", "parent_degraded", "model_not_ready"}
    missing = next(e for e in events if e["output_group"] == "l1_pv" and e["requested_di"] == "2020-01-06")
    source, = missing["trigger"]["sources"]
    assert source["dataset"] == "ridge/raw/pv" and source["file_days"] == ["2020-01-03"]
    assert missing["source_file_days"] == {"ridge/raw/pv": ["2020-01-02"]}
    parent = next(e for e in events if e["fallback_reason"] == "parent_degraded")
    assert [p["output_group"] for p in parent["trigger"]["parents"]] == ["l1_pv"]
    assert parent["model_ref"] == "expanding_lam1:2020-01-07"
    carried = [e for e in events if e["fallback_reason"] == "model_not_ready"]
    assert all(e["trigger"]["model"] == "model_not_ready" and e["model_ref"] == parent["model_ref"] for e in carried)

    before = (store / "fallback.jsonl").read_bytes()
    receipts = (store / "receipts.jsonl").read_bytes()
    assert any(r["status"] == "UNAVAILABLE" and r["fallback_reason"] == "model_not_ready"
               for r in map(json.loads, receipts.splitlines()))
    assert not _check_fallbacks(store, run(), prior_receipts=receipts, prior_events=before, reused=len(events))
    assert (store / "fallback.jsonl").read_bytes() == before
    assert (store / "receipts.jsonl").read_bytes() == receipts


def test_daily_then_pipeline_mixed_reuse_preserves_loguru(tiny_pipeline, tmp_path, capsys):
    from loguru import logger

    raw = yaml.safe_load(tiny_pipeline.read_text())
    config = _write(tmp_path, {**raw, "scenario": "timing"})
    store = Path(raw["work_dir"]) / "store" / "alpha"
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        assert cli.main(["daily", "-c", str(config), "--date", "2020-01-06"]) == 0
        daily = capsys.readouterr()
        assert json.loads(daily.out)["status_counts"]["FALLBACK"] == 3
        assert len(_check_fallbacks(store, daily.err)) == 3
        before = (store / "fallback.jsonl").read_bytes()
        receipts = (store / "receipts.jsonl").read_bytes()
        assert cli.main(["pipeline", "-c", str(config)]) == 0
        pipeline = capsys.readouterr()
        assert set(json.loads(pipeline.out)) == {
            "command", "mode", "fixture", "store", "use_days", "elapsed_ms", "status_counts", "run_record"}
        assert len(_check_fallbacks(store, pipeline.err, prior_receipts=receipts, prior_events=before, reused=3)) == 9
        logger.info("application marker")
        assert messages == ["application marker\n"]
    finally:
        logger.remove(sink)


def test_barra_residualize_and_dump_tiny(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "configs" / "barra" / "tiny.yaml").read_text())
    raw.update(work_dir=str(tmp_path / "work"), out_dir=str(tmp_path / "out"),
               run={"variant": "timing", "path": "B3", "store": str(tmp_path / "store"),
                    "dump": str(tmp_path / "dump" / "timing.parquet")})
    path = _write(tmp_path, raw)
    assert cli.main(["barra", "residualize", "-c", str(path)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["status_counts"]["FALLBACK"] == 3 and res["use_days"] == 8
    assert cli.main(["barra", "dump", "-c", str(path)]) == 0
    dump = json.loads(capsys.readouterr().out)
    assert dump["receipts"] == 8 and Path(dump["dump"]).is_file()
    raw.pop("run")
    assert cli.main(["barra", "dump", "-c", str(_write(tmp_path, raw))]) == 2


def test_ridge_fit_then_infer_tiny(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "configs" / "ridge" / "tiny.yaml").read_text())
    raw.update(fixture=str(tmp_path / "fixture"), out=str(tmp_path / "out"))
    path = _write(tmp_path, raw)
    assert cli.main(["ridge", "fit", "-c", str(path)]) == 0
    fit = json.loads(capsys.readouterr().out)
    assert fit["fit"]["opens"]
    assert cli.main(["ridge", "infer", "-c", str(path)]) == 0
    infer = json.loads(capsys.readouterr().out)
    assert infer["book_reads"] > 0 and "train_label" not in infer["opens"]


def test_mock_generates_then_keeps(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    path = _write(tmp_path, {"case": "mock", "fixtures": [
        {"case": "barra", "profile": "tiny", "scenario": "timing", "out": str(tmp_path / "b")}]})
    assert cli.main(["mock", "-c", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"][0]["status"] == "generated"
    assert cli.main(["mock", "-c", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"][0]["status"] == "kept (complete)"
    shutil.rmtree(tmp_path / "b")
