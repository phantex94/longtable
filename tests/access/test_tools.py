"""The access acceptance case and the before/after parity tool report honestly."""
from __future__ import annotations

import shutil

from quant_engine import acceptance
from quant_engine.eval.access.acceptance import correctness_rows
from quant_engine.eval.access.parity import compare_runs, compare_store

from .helpers import S5_DAYS, engine_for, example_spec, s5_fixture


def test_access_case_refuses_unknown_profile_and_keeps_missing_rows_not_run(tmp_path):
    assert acceptance.main(["--case", "access", "--profile", "dev"]) == 2
    rows = correctness_rows([{"test_id": "A01", "variant": "x", "status": "PASS", "nodeid": "n", "notes": ""}], tmp_path)
    status = {r["test_id"]: r["actual_status"] for r in rows}
    assert status["A01"] == "PASS" and {v for k, v in status.items() if k != "A01"} == {"NOT_RUN"}
    assert len(status) == 14


def test_parity_tool_finds_value_and_provenance_changes(tmp_path):
    fx = s5_fixture(tmp_path / "s5")
    spec = example_spec(fx)
    eng = engine_for(fx, tmp_path / "before" / "store", (spec,))
    eng.run(spec.name, S5_DAYS[2])
    shutil.copytree(tmp_path / "before", tmp_path / "same")
    same = compare_runs(tmp_path / "before", tmp_path / "same")["store"]
    assert same["semantic_exact"] and same["bitwise_equal"] and same["max_abs_diff"] == 0.0
    other = engine_for(fx, tmp_path / "after" / "store", (example_spec(fx, fill=1.0),))
    other.run(spec.name, S5_DAYS[2])
    diff = compare_store(tmp_path / "before" / "store", tmp_path / "after" / "store")
    assert diff["semantic_exact"] and not diff["bitwise_equal"] and diff["max_abs_diff"] == 1.0


def test_evidence_rows_never_pass_on_pytest_status_alone(tmp_path):
    import json
    outcomes = [{"test_id": "A12", "variant": "barra", "status": "PASS", "nodeid": "n", "notes": ""}]
    rows = {(r["test_id"], r["variant"]): r for r in correctness_rows(outcomes, tmp_path)}
    assert rows[("A12", "barra")]["bitwise_pass"] == ""                       # pytest PASS says nothing bitwise
    assert rows[("A12", "before_after_parity")]["actual_status"] == "NOT_RUN"
    (tmp_path / "scale_grid_summary.json").write_text(json.dumps({
        "cells_measured": 1, "cells_total": 2, "rows_by_status": {"MEASURED": 1, "FAILED": 1},
        "outputs_equal_all_measured": True}))
    rows = {(r["test_id"], r["variant"]): r for r in correctness_rows(outcomes, tmp_path, grid_exit=1)}
    assert rows[("A13", "scale_grid")]["actual_status"] == "FAIL"


def test_readme_example_is_constructible(tmp_path):
    import subprocess
    import sys
    from quant_engine.access import FamilyRegistry, load_alpha
    from .helpers import ROOT, EXAMPLE
    out = tmp_path / "s5"
    subprocess.run([sys.executable, str(ROOT / "mock" / "tc03.py"), "--example", "--out", str(out)], check=True,
                   capture_output=True)
    spec = load_alpha(EXAMPLE).spec(FamilyRegistry.load(out / "families"))
    eng = engine_for(out, tmp_path / "store", (spec,))
    frame = eng.store.read(eng.run(spec.name, S5_DAYS[2]))
    assert frame["alpha_001"].to_list() == [10.0, 22.0, 33.0, 4.0, 50.0]


def test_parity_fails_on_measured_value_difference(tmp_path):
    from quant_engine.eval.access.parity import summarize
    fx = s5_fixture(tmp_path / "s5")
    for name, fill in (("before", 0), ("after", 1.0)):
        eng = engine_for(fx, tmp_path / name / "store", (example_spec(fx, fill=fill),))
        eng.run("example_union_sum", S5_DAYS[2])
    rep = summarize(compare_runs(tmp_path / "before", tmp_path / "after"))
    assert rep["all_semantic_exact"] and rep["all_mask_exact"] and not rep["passed"]
    import json
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "case_parity.json").write_text(json.dumps({**rep, "base_rev": "x" * 12, "after_rev": "y" * 12}))
    row = next(r for r in correctness_rows([], out) if r["variant"] == "before_after_parity")
    assert row["actual_status"] == "FAIL" and row["numeric_pass"] == "false"


def test_ridge_root_refuses_a_second_sample_policy(tmp_path):
    import pytest
    import yaml
    from pathlib import Path
    from tests.fixtures import generate
    from quant_engine.api import Refusal
    from quant_engine.models.ridge.config import parse_config
    from quant_engine.models.ridge.lab import lab_from_config, run_pipeline
    from .helpers import ROOT
    fx = generate(tmp_path / "ridge_tiny_base", "ridge", "base")
    raw = yaml.safe_load((ROOT / "configs" / "ridge" / "tiny.yaml").read_text())
    raw.update(fixture=str(fx), out=str(tmp_path / "out"))
    raw["run"]["mode"] = "full"
    run_pipeline(parse_config(raw, Path("tiny.yaml"), ROOT))
    raw["inputs"].update(sample_policy="include_filled", feature_fill=0.0)
    with pytest.raises(Refusal, match="already_holds"):
        lab_from_config(parse_config(raw, Path("tiny.yaml"), ROOT))
    raw.update(out=str(tmp_path / "out_fill"))                       # fills that print alike are still different
    raw["inputs"]["feature_fill"] = 1.0
    run_pipeline(parse_config(raw, Path("tiny.yaml"), ROOT))
    raw["inputs"]["feature_fill"] = 1.000004
    with pytest.raises(Refusal, match="already_holds"):
        lab_from_config(parse_config(raw, Path("tiny.yaml"), ROOT))
