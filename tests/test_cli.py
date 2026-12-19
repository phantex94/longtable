"""The one CLI: every shipped YAML validates, bad YAML is refused with the file and field, tiny commands run."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from quant_engine import cli
from quant_engine.config import ConfigError, load

ROOT = Path(__file__).resolve().parents[1]
COMMAND_OF = {"alpha_check": ["alpha", "check"], "sweep": ["sweep"],
              "access_grid": ["access", "grid"], "access_workload": ["access", "workload"],
              "pipeline": ["pipeline"], "benchmark": ["benchmark"], "acceptance": ["acceptance"], "mock": ["mock"],
              "barra": ["barra", "evaluate"], "ridge": ["ridge", "run"], "multivalue": ["multivalue", "run"]}


def shipped_configs() -> list[Path]:
    return sorted(ROOT.glob("configs/*/*.yaml"))


@pytest.mark.parametrize("path", shipped_configs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_shipped_config_validates(path, capsys):
    case = yaml.safe_load(path.read_text()).get("case", f"{path.parent.name}_grid")
    assert cli.main([*COMMAND_OF[case], "-c", str(path), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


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


def test_mock_generates_then_keeps(tmp_path, capsys):
    path = _write(tmp_path, {"case": "mock", "fixtures": [
        {"case": "barra", "profile": "tiny", "scenario": "timing", "out": str(tmp_path / "b")}]})
    assert cli.main(["mock", "-c", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"][0]["status"] == "generated"
    assert cli.main(["mock", "-c", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"][0]["status"] == "kept (complete)"
    shutil.rmtree(tmp_path / "b")
