"""Acceptance status, output ownership, evidence freshness and release gates."""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quant_engine import acceptance, benchmark, cli, config, owned, report, scale
from quant_engine.eval.access import acceptance as access_acc
from quant_engine.eval.access.bench import load_config as load_grid
from quant_engine.eval.barra import pipeline as barra_pipeline
from quant_engine.eval.ridge import acceptance as ridge_acc
from quant_engine.eval.ridge import sweep as ridge_sweep

ROOT = Path(__file__).resolve().parents[2]
IGNORED = ("__pycache__", ".venv", ".git")


def test_unsupported_profile_is_refused():
    assert acceptance.main(["--case", "core", "--profile", "dev"]) == 2
    assert acceptance.main(["--profile", "no_such_profile"]) == 2


def test_missing_outcomes_stay_not_run():
    rows = acceptance._correctness([{"test_id": "T-01", "variant": "core", "status": "PASS",
                                     "nodeid": "x", "notes": ""}], {}, "snap")
    status = {r["test_id"]: r["actual_status"] for r in rows}
    assert status["T-01"] == "PASS"
    assert {v for k, v in status.items() if k != "T-01"} == {"NOT_RUN"}
    assert len(status) == 14


@pytest.mark.skipif(bool(os.environ.get("QE_ACCEPTANCE_OUT")), reason="runs a nested acceptance; not inside one")
@pytest.mark.slow
def test_barra_case_writes_only_under_out(tmp_path):
    marker = time.time()
    time.sleep(0.01)
    out = tmp_path / "barra_out"
    assert acceptance.main(["--case", "barra", "--profile", "tiny", "--out", str(out)]) == 0
    touched = [p for p in ROOT.rglob("*") if p.is_file() and not set(p.relative_to(ROOT).parts) & set(IGNORED)
               and p.stat().st_mtime > marker]
    assert not touched, touched[:10]
    assert (out / "correctness.csv").is_file() and (out / "run_manifest.json").is_file()
    assert (out / "work" / "fixtures").is_dir()
    log = (out / "test_log.txt").read_text()
    assert "test_barra_safety.py::" in log


def test_scale_mock_never_deletes_missing_or_unowned_dir(tmp_path):
    absent = tmp_path / "configs"
    cfg = config.parse_mock(
        {"case": "mock", "fixtures": [{"case": "ridge", "profile": "tiny", "scenario": "base", "out": str(absent)}]},
        "probe",
    )
    with patch("shutil.rmtree") as rm, patch("subprocess.run"):
        scale.generate_mock(cfg)
        assert rm.call_args is None

    unowned = tmp_path / "user_data"
    unowned.mkdir()
    keep = unowned / "keep.txt"
    keep.write_text("important")
    cfg_unowned = config.parse_mock(
        {"case": "mock", "fixtures": [{"case": "ridge", "profile": "tiny", "scenario": "base", "out": str(unowned)}]},
        "probe",
    )
    with patch("shutil.rmtree") as rm, patch("subprocess.run"):
        with pytest.raises(owned.NotOwned):
            scale.generate_mock(cfg_unowned)
        assert rm.call_args is None
    assert keep.read_text() == "important"

    with pytest.raises(owned.NotOwned):
        scale.build(scale.ScaleFixture(unowned, "tiny", 2, 1, 1))
    with pytest.raises(owned.NotOwned):
        scale.generate_profile("barra", {"days": 2, "n": 4, "p": 2, "m": 2, "mask_groups": 1, "coverage": 1.0}, unowned)
    assert keep.read_text() == "important"

    link = tmp_path / "link_dir"
    link.symlink_to(unowned, target_is_directory=True)
    with pytest.raises(owned.NotOwned):
        owned.clear(link)
    with pytest.raises(owned.NotOwned):
        owned.ensure_target(link)
    assert keep.read_text() == "important"


def test_ridge_acceptance_refuses_unowned_out_and_keeps_unrelated_r_json(tmp_path):
    unowned = tmp_path / "user_out"
    unowned.mkdir()
    user_json = unowned / "report.json"
    user_json.write_text('{"keep": true}')
    with pytest.raises(owned.NotOwned):
        ridge_acc.main("tiny", unowned, timings=False)
    assert user_json.read_text() == '{"keep": true}'

    eng_dir = owned.fresh(tmp_path / "engine_out")
    extra = eng_dir / "report.json"
    extra.write_text('{"keep": true}')
    fake_done = SimpleNamespace(returncode=1, stdout="", stderr="")
    with patch.object(ridge_acc.subprocess, "run", return_value=fake_done), patch("builtins.print"):
        ridge_acc.main("tiny", eng_dir, timings=False)
    assert extra.read_text() == '{"keep": true}'


def test_chain_rows_and_mandatory_status_fail_on_numeric_miss(tmp_path):
    (tmp_path / "chain.json").write_text(json.dumps({
        "parity": {"shard": {"max_abs_diff": 99.0}},
        "timing_parity": {"max_abs_diff": 0.0},
        "parity_semantic_pass": True,
        "parity_bitwise": False,
        "same_planner": {"pass": True},
        "faults": {"pass": True},
    }))
    rows = report._chain_rows("tiny", tmp_path)
    t12 = next(r for r in rows if r["test_id"] == "T-12")
    assert t12["actual_status"] == "FAIL"
    assert t12["semantic_pass"] == "true"
    assert t12["numeric_pass"] == "false"
    assert t12["bitwise_pass"] == "false"

    # mandatory_status must fail any ID whose row has numeric_pass == "false", even if actual_status was "PASS"
    status = {s["id"]: s["status"] for s in report.mandatory_status([
        {"test_id": "T-12", "variant": "chain", "profile": "tiny", "actual_status": "PASS", "numeric_pass": "false"},
    ])}
    assert status["T-12"] == "FAIL"

    # Within tolerance but not bitwise -> PASS research gate, bitwise reported separately as false
    (tmp_path / "chain.json").write_text(json.dumps({
        "parity": {"shard": {"max_abs_diff": 1e-10}},
        "timing_parity": {"max_abs_diff": 0.0},
        "parity_semantic_pass": True,
        "parity_bitwise": False,
        "same_planner": {"pass": True},
        "faults": {"pass": True},
    }))
    t12_ok = next(r for r in report._chain_rows("tiny", tmp_path) if r["test_id"] == "T-12")
    assert t12_ok["actual_status"] == "PASS"
    assert t12_ok["numeric_pass"] == "true"
    assert t12_ok["bitwise_pass"] == "false"


def test_ridge_sweep_gates_numeric_tolerance_and_separates_bitwise(tmp_path):
    cfg = replace(
        config.load(ROOT / "configs" / "sweep" / "tiny.yaml", "sweep"),
        k=(3,), schedulers=("threads",), workers=(1,), shard_days=(4,),
        warmup_runs=0, repetitions=1, work_dir=tmp_path / "work", out_dir=tmp_path / "out",
    )
    fake_cell = {
        "wall_ms": 10.0, "lane_ms": {x: 2.0 for x in ridge_sweep.LANES}, "fits": 1, "statuses": {"FRESH": 4},
        "polars_threads": 1, "blas": {}, "peak_rss_mb": 50.0, "peak_rss_children_mb": 0.0,
    }
    bad_par = {"receipts": 4, "semantic_exact": True, "mask_exact": True, "max_abs_diff": 99.0, "bitwise_equal": False}
    with patch.object(ridge_sweep, "fixture", return_value=tmp_path / "fx"), \
         patch.object(ridge_sweep, "_spawn", return_value=fake_cell), \
         patch.object(ridge_sweep, "compare_stores", return_value=bad_par):
        res = ridge_sweep.run_sweep(cfg)
    assert res["parity_semantic_all"] is True
    assert res["parity_numeric_all"] is False
    assert res["parity_all"] is False
    assert res["bitwise_all"] is False

    ok_par = {"receipts": 4, "semantic_exact": True, "mask_exact": True, "max_abs_diff": 1e-11, "bitwise_equal": False}
    with patch.object(ridge_sweep, "fixture", return_value=tmp_path / "fx"), \
         patch.object(ridge_sweep, "_spawn", return_value=fake_cell), \
         patch.object(ridge_sweep, "compare_stores", return_value=ok_par):
        res2 = ridge_sweep.run_sweep(cfg)
    assert res2["parity_numeric_all"] is True
    assert res2["parity_all"] is True
    assert res2["bitwise_all"] is False


@pytest.mark.parametrize("argv,summary", [
    (["benchmark", "-c", "configs/benchmark/tiny.yaml"], {"parity_ok": False}),
    (["sweep", "-c", "configs/sweep/tiny.yaml"], {"parity_all": False}),
    (["barra", "evaluate", "-c", "configs/barra/tiny.yaml"], {"numeric_tolerance_pass": False}),
    (["access", "grid", "-c", "configs/access/grid_smoke.yaml"],
     {"cells_measured": 1, "outputs_equal_all_measured": False, "rows_by_status": {"MEASURED": 2}}),
    (["access", "grid", "-c", "configs/access/grid_smoke.yaml"],
     {"cells_measured": 0, "outputs_equal_all_measured": False, "rows_by_status": {"FAILED": 1}}),
    (["acceptance", "-c", "configs/acceptance/tiny.yaml"], {"all_pass": False}),
])
def test_cli_normalizes_failures_to_exit_1(argv, summary, capsys):
    with patch.object(cli, "execute", return_value=summary), patch.object(cli, "record", return_value=Path("rec.json")):
        assert cli.main(argv) == 1
    capsys.readouterr()


def test_cli_returns_exit_2_on_not_owned(capsys):
    with patch.object(cli, "execute", side_effect=owned.NotOwned("refused")):
        assert cli.main(["mock", "-c", "configs/mock/tiny.yaml"]) == 2
    assert "not_owned" in capsys.readouterr().err


def test_access_failed_parity_overwrites_stale_and_checks_revisions(tmp_path):
    (tmp_path / "case_parity.json").write_text(json.dumps({
        "passed": True, "max_abs_diff": 0.0, "all_bitwise_equal": True, "stores": 1,
        "base_rev": "old", "after_rev": "old",
    }))
    side_effects = [SimpleNamespace(stdout="", stderr="", returncode=rc) for rc in (0, 1, 0)]
    with patch.object(access_acc.subprocess, "run", side_effect=side_effects) as cmd, \
         patch("builtins.print"), \
         patch("quant_engine.utils.environment._git_revision", return_value="newrev123456"), \
         patch("quant_engine.utils.environment._environment", return_value={}):
        rc = access_acc.main("tiny", tmp_path, grid=ROOT / "configs/access/grid_smoke.yaml", base_rev="newbase12345")
    assert rc == 1
    a12 = next(r for r in access_acc.evidence_rows(tmp_path, None) if r["test_id"] == "A12")
    assert a12["status"] == "FAIL"
    grid_arg = Path(cmd.call_args_list[2].args[0][-1])
    assert grid_arg.is_relative_to(tmp_path)

    # Even without subprocess failure, mismatched revisions fail evidence_rows
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "case_parity.json").write_text(json.dumps({
        "passed": True, "max_abs_diff": 0.0, "all_bitwise_equal": True, "stores": 1,
        "base_rev": "oldbase", "after_rev": "oldafter",
    }))
    a12_rev = next(r for r in access_acc.evidence_rows(stale, None, expected_base_rev="newbase",
                                                       expected_after_rev="newafter") if r["test_id"] == "A12")
    assert a12_rev["status"] == "FAIL"


def test_empty_acceptance_steps_cannot_pass_on_stale_csvs(tmp_path):
    results = tmp_path / "results"
    with (ROOT / "acceptance" / "correctness_template.csv").open() as h:
        fields = next(csv.reader(h))
    with (ROOT / "acceptance" / "test_matrix.csv").open() as h:
        matrix = list(csv.DictReader(h))
    by_sub = {"Temporal": "core", "Access": "access", "Barra": "barra/tiny", "Ridge": "ridge/tiny"}
    for case, sub in by_sub.items():
        d = results / sub
        d.mkdir(parents=True, exist_ok=True)
        with (d / "correctness.csv").open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=fields)
            w.writeheader()
            for m in matrix:
                if m["case"] == case:
                    w.writerow({**dict.fromkeys(fields, ""), "test_id": m["id"], "variant": "core",
                                "actual_status": "PASS", "semantic_pass": "true"})
    cfg = replace(
        config.load(ROOT / "configs" / "acceptance" / "tiny.yaml", "acceptance"),
        results=results, core=False, barra=None, ridge=None, access=False, multivalue=None, chain=None, sweep=None, benchmark=None,
    )
    res = acceptance.run_acceptance(cfg)
    assert res["steps"] == []
    assert res["all_pass"] is False
    assert res["deliverables"]["all_mandatory_pass"] is False
    assert len(res["deliverables"]["historical_sources"]) == 4


def test_ridge_prepare_invalidates_stale_done_stamp(tmp_path):
    done = tmp_path / "base.done"
    done.write_text("run_full complete")
    stamp = {"git_revision": "abc123", "config_text": "k: 3", "profile": "tiny", "scenario": "base"}
    assert ridge_acc._stamp_matches(done, stamp) is False
    done.write_text(json.dumps({**stamp, "git_revision": "old"}))
    assert ridge_acc._stamp_matches(done, stamp) is False
    done.write_text(json.dumps(stamp))
    assert ridge_acc._stamp_matches(done, stamp) is True


def test_acceptance_passes_custom_ridge_config_and_rebases_results(tmp_path):
    custom_ridge = tmp_path / "custom.yaml"
    custom_ridge.write_text((ROOT / "configs" / "ridge" / "tiny.yaml").read_text())
    cfg = replace(
        config.load(ROOT / "configs" / "acceptance" / "tiny.yaml", "acceptance"),
        results=tmp_path / "other", core=False, barra=None, access=False,
        chain=None, sweep=None, benchmark=None, multivalue=None, ridge=custom_ridge,
    )
    with patch.object(ridge_acc, "main", return_value=0) as run, \
         patch.object(report, "write_deliverables", return_value={"all_mandatory_pass": True}) as wd:
        acceptance.run_acceptance(cfg)
    assert run.call_args.args == ("tiny", (tmp_path / "other" / "ridge" / "tiny").resolve())
    assert run.call_args.kwargs["config_path"] == custom_ridge
    assert wd.call_args.args == ((tmp_path / "other").resolve(),)


def test_access_rebases_grid_config_beneath_out(tmp_path):
    scratch = tmp_path / "scratch"
    run_dir = owned.fresh(scratch / "run")
    rebased, grid_out = access_acc._rebased_grid_yaml(
        ROOT / "configs" / "access" / "grid_smoke.yaml", tmp_path, scratch, run_dir,
    )
    loaded = load_grid(rebased)
    assert grid_out == tmp_path
    assert loaded.out_dir == tmp_path
    assert loaded.data_dir.is_relative_to(tmp_path)
    assert loaded.scratch_dir.is_relative_to(tmp_path)


def test_memory_figures_separate_driver_child_worker_and_aggregate(tmp_path):
    cfg = config.load(ROOT / "configs" / "benchmark" / "tiny.yaml", "benchmark")
    lay = cfg.layouts[0]
    day = date(2020, 1, 6)
    with patch.object(benchmark, "peak_rss_mb", return_value=999.0):
        dask_row = benchmark._row(cfg, lay, 1, day, "dask", "timed1", {
            "wall_ms": 50.0, "stages": {}, "statuses": {"g": "FRESH"},
            "driver_peak_rss_mb": 218.4, "worker_peak_rss_mb": 77.2, "simultaneous_aggregate_rss_mb": 340.5,
        }, workers=2, tasks="per_worker")
        assert dask_row["worker_peak_rss_mb"] == 77.2
        assert dask_row["driver_peak_rss_mb"] == 218.4
        assert dask_row["aggregate_rss_mb"] == 340.5
        assert dask_row["worker_peak_rss_mb"] != dask_row["driver_peak_rss_mb"]

        child_row = benchmark._row(cfg, lay, 1, day, "fresh_process", "timed1", {
            "wall_ms": 80.0, "stages": {}, "statuses": {"g": "FRESH"},
            "driver_peak_rss_mb": 218.4, "child_peak_rss_mb": 64.1,
        })
        assert child_row["child_peak_rss_mb"] == 64.1
        assert child_row["worker_peak_rss_mb"] == 64.1
        assert child_row["driver_peak_rss_mb"] == 218.4

    # Verify report.timings uses worker_peak_rss_mb (never driver) and sweep processes uses children peak
    s4 = tmp_path / "s4" / "tiny"
    s4.mkdir(parents=True)
    benchmark.write_csv(s4 / "daily_latency.csv", [dask_row, child_row], benchmark.ROW_FIELDS)
    sw = tmp_path / "ridge_sweep" / "tiny"
    sw.mkdir(parents=True)
    ridge_sweep._write(sw / "sweep_runs.csv", [{
        **dict.fromkeys(ridge_sweep.ROW_FIELDS, "0"),
        "k": "3", "n": "6", "days": "16", "scheduler": "processes", "workers": "2", "shard_days": "4",
        "repeat": "timed1", "wall_ms": "10", "peak_rss_mb": "210.0", "peak_rss_children_mb": "88.5",
        "parity_semantic": "True", "parity_numeric": "True", "parity_bitwise": "True",
    }], ridge_sweep.ROW_FIELDS)
    trows = report.timings(tmp_path)
    daily_dask = next(r for r in trows if r["path"] == "daily_dask")
    assert daily_dask["peak_rss_per_worker_mb"] == "77.2"
    assert daily_dask["peak_rss_aggregate_mb"] == "340.5"
    assert "driver_peak_rss_mb=218.4" in daily_dask["notes"]
    sweep_proc = next(r for r in trows if r["path"] == "sweep_processes")
    assert sweep_proc["peak_rss_per_worker_mb"] == "88.5"
    assert "driver_peak_rss_mb=210.0" in sweep_proc["notes"]

    # Barra Dask timing row separates worker peak, driver peak and simultaneous aggregate
    bcfg = barra_pipeline.load_config(ROOT / "configs" / "barra" / "tiny.yaml") if hasattr(barra_pipeline, "load_config") else None
    if bcfg is None:
        from quant_engine.operators.barra.config import load_config as load_barra
        bcfg = load_barra(ROOT / "configs" / "barra" / "tiny.yaml")
    brow = barra_pipeline._timing_row(
        bcfg, path="B4", mode="dask", repeat="timed1", workers=2, shard_days=4, cold_warm="warm",
        blocks=[
            {"pid": 101, "peak_rss_mb": 60.0, "stage_ms": {}, "counts": {}, "reads": 1, "logical_bytes": 10,
             "kernel_runs": 1, "statuses": {"2020-01-02": "FRESH"},
             "driver_peak_rss_mb": 190.0, "simultaneous_aggregate_rss_mb": 285.0},
            {"pid": 102, "peak_rss_mb": 72.5, "stage_ms": {}, "counts": {}, "reads": 1, "logical_bytes": 10,
             "kernel_runs": 1, "statuses": {"2020-01-03": "FRESH"},
             "driver_peak_rss_mb": 190.0, "simultaneous_aggregate_rss_mb": 285.0},
        ],
        elapsed_ms=25.0,
    )
    assert brow["peak_rss_per_worker_mb"] == 72.5
    assert brow["peak_rss_aggregate_mb"] == 285.0
    assert "driver_peak_rss_mb=190.0" in brow["notes"]


def test_research_tolerance_and_strict_bitwise_gates():
    same_path_tol_only = {
        "daily_2x2-h1_dask": {"semantic_exact": True, "mask_exact": True, "receipts": 2,
                              "max_rel_raw": 1e-10, "max_rel_weighted": 1e-10, "bitwise_equal": False},
        "layout_4x1-h1_vs_2x2": {"semantic_exact": True, "mask_exact": True, "receipts": 4,
                                 "max_rel_raw": 1e-12, "max_rel_weighted": 1e-12, "bitwise_equal": False},
    }
    assert benchmark.parity_ok(same_path_tol_only) is True
    assert benchmark.bitwise_ok(same_path_tol_only) is False

    same_path_bitwise = {
        "daily_2x2-h1_dask": {"semantic_exact": True, "mask_exact": True, "receipts": 2,
                              "max_rel_raw": 0.0, "max_rel_weighted": 0.0, "bitwise_equal": True},
        "layout_4x1-h1_vs_2x2": {"semantic_exact": True, "mask_exact": True, "receipts": 4,
                                 "max_rel_raw": 1e-12, "max_rel_weighted": 1e-12, "bitwise_equal": False},
    }
    assert benchmark.parity_ok(same_path_bitwise) is True
    assert benchmark.bitwise_ok(same_path_bitwise) is True
