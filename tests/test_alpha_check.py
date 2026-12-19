"""CLI checks for alpha authoring and input diagnostics."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from quant_engine import cli
from quant_engine.api import project_panel
from tests.access.helpers import EXAMPLE, S5_DAYS, s5_fixture

CHECK = Path(__file__).resolve().parents[1] / "configs" / "alpha" / "check_tiny.yaml"


def _check(tmp_path, **overrides):
    raw = yaml.safe_load(CHECK.read_text())
    raw.update(work_dir=str(tmp_path / "work"), **overrides)
    config = tmp_path / "check.yaml"
    config.write_text(yaml.safe_dump(raw))
    return ["alpha", "check", "-c", str(config)]


def test_alpha_check_tiny(tmp_path, capsys):
    args = _check(tmp_path)
    assert cli.main(args + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    work = tmp_path / "work"
    assert not work.exists()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert all(s in text for s in ("PIT", "Spearman Rank IC", "inf_sanitized", "layout/map", "write/commit"))
    report = json.loads((work / "alpha_check.json").read_text())
    assert report["ok"] and not report["warnings"]
    assert report["statuses"] == {"FRESH": 5}
    assert report["shared_views"] and report["readonly"]
    assert set(report["equivalence"]) == {"full_vs_incremental", "shared_day_vs_independent"}
    for check in report["equivalence"].values():
        assert check["bitwise_equal"] and check["semantic_exact"] and check["max_abs_diff"] == 0
        assert check["min_rank_ic"] == pytest.approx(1.0)
    assert any(r["late_rows_dropped"] > 0 for r in report["pit"])
    assert any(v.endswith(":r1") for row in report["pit"] for v in row["manifest_versions"])
    assert len(report["stages_ms"]) == 5 and report["stages_ms"]["2023-02-13"]["read_ms"] > 0
    assert report["columns"]["sig_09"]["inf_sanitized"] == 3
    assert report["columns"]["sig_00"]["lag1_autocorr"] is not None
    assert json.loads(next((work / "runs").glob("*.json")).read_text())["config_text"] == Path(args[-1]).read_text()


def test_alpha_check_lints_actual_reads_and_marks(tmp_path, capsys):
    root = s5_fixture(tmp_path / "example")
    target = tmp_path / "signal.json"
    target.write_text(EXAMPLE.read_text())
    target.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Rows(Alpha):
    def compute(self, ctx):
        a = ctx.read('example/a.value')
        ctx.emit_rows(ctx.axis.ids, a.last())
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(target), start=S5_DAYS[-1], end=S5_DAYS[-1],
                  raw_budget_mb=0.0001)
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "emit_rows" in text and "__filled/__absent" in text
    assert "Unused ReadDecl" in text and "example/b.value" in text.split("Unused ReadDecl")[-1]
    assert "example/a.value" not in text.split("Unused ReadDecl")[-1]
    assert "working set" in text and "Recommended raw_budget_mb" in text
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["columns"]["alpha_001"]["observed_pct"] is None
    assert report["working_set"]["estimated_mb"] * 2**20 > 2 * 5 * 2 * 8


def test_alpha_check_refuses_bad_dates_and_reports_nonfresh(tmp_path, capsys):
    assert cli.main(_check(tmp_path, start="2024-01-01") + ["--dry-run"]) == 2
    assert "start" in capsys.readouterr().err
    args = _check(tmp_path, fixture=str(s5_fixture(tmp_path / "example")), alpha=str(EXAMPLE),
                  start=S5_DAYS[1], end=S5_DAYS[2])
    assert cli.main(args) == 1
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["statuses"] == {"UNAVAILABLE": 1, "FRESH": 1}
    assert report["pit"][0]["fallback_reason"]


def test_alpha_check_with_same_day_parent(tmp_path):
    root = s5_fixture(tmp_path / "example")
    child = tmp_path / "child.json"
    child.write_text(json.dumps({"name": "child", "level": "L2", "version": "1", "outputs": ["value"],
                                 "reads": [{"alpha": "example_union_sum", "fields": ["alpha_001"]}]}))
    child.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Child(Alpha):
    def compute(self, ctx):
        ctx.emit(value=ctx.read('example_union_sum.alpha_001'))
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(child), upstream=[str(EXAMPLE)],
                  start=S5_DAYS[-1], end=S5_DAYS[-1])
    assert cli.main(args) == 0
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["ok"] and report["pit"][0]["manifest_versions"]
    matrix = project_panel(Path(report["store"]) / "full", "child", [S5_DAYS[-1]], range(1, 6), squeeze=True)
    np.testing.assert_equal(matrix, [[10, 22, 33, 4, 50]])


def test_alpha_check_explains_attempted_shared_mutation(tmp_path, capsys):
    root = s5_fixture(tmp_path / "example")
    target = tmp_path / "mutating.json"
    target.write_text(EXAMPLE.read_text())
    target.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Mutating(Alpha):
    def compute(self, ctx):
        ctx.read("example/a.value").values[:] = 0
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(target), start=S5_DAYS[-1], end=S5_DAYS[-1])
    assert cli.main(args) == 2
    assert "read-only shared view" in capsys.readouterr().err
