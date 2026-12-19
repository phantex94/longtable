"""A13 smoke: the scale-grid benchmark runs, routes agree exactly and sharing cuts opens / map builds."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from quant_engine.eval.access import bench

SMOKE = Path(__file__).resolve().parents[2] / "configs" / "access" / "grid_smoke.yaml"
SHARED = ("shared_map", "shared_block", "shared_ring")


def test_worker_config_round_trip():
    cfg = bench.load_config(SMOKE.with_name("grid.yaml"))
    payload = json.dumps(bench.config_to_json(cfg))
    assert bench.config_from_json(json.loads(payload)) == cfg


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bench")
    cfg = bench.load_config(SMOKE, data_dir=tmp / "data", scratch_dir=tmp / "scratch", out_dir=tmp / "out")
    summary = bench.run_grid(cfg)
    with (cfg.out_dir / "scale_grid.csv").open() as h:
        rows = list(csv.DictReader(h))
    return cfg, summary, rows


@pytest.mark.slow
@pytest.mark.acceptance("A13", variant="smoke_grid")
def test_csv_columns_and_all_routes_measured(grid):
    cfg, summary, rows = grid
    assert set(bench.CSV_COLUMNS) <= set(rows[0])
    assert {r["status"] for r in rows} == {"MEASURED"}
    assert len(rows) == len(bench.grid_cells(cfg.grid)) * len(cfg.routes)
    assert (cfg.out_dir / "scale_grid_summary.json").is_file() and summary["cells_measured"] == len(bench.grid_cells(cfg.grid))


@pytest.mark.slow
@pytest.mark.acceptance("A13", variant="smoke_route_parity")
def test_routes_give_identical_outputs(grid):
    _, summary, rows = grid
    assert all(r["outputs_equal"] == "True" for r in rows)
    assert all(int(r["output_rows"]) > 0 for r in rows)
    assert summary["outputs_equal_all_measured"] is True


@pytest.mark.slow
@pytest.mark.acceptance("A13", variant="smoke_sharing")
def test_opens_ladder_and_map_builds_flat_in_alpha_count(grid):
    cfg, _, rows = grid
    by = {(int(r["alphas"]), r["route"]): r for r in rows if float(r["coverage"]) == 0.5}
    for a in cfg.grid["alphas"]:
        opens = {route: int(by[a, route]["opens"]) for route in ("independent", "shared_scan", "shared_ring")}
        assert opens["shared_ring"] <= opens["shared_scan"] <= opens["independent"]
        assert int(by[a, "independent"]["families_touched"]) == cfg.grid["families"][0]   # every family read
    lo, hi = cfg.grid["alphas"]
    for route in SHARED:
        assert int(by[hi, route]["map_builds"]) == int(by[lo, route]["map_builds"])
    assert int(by[hi, "independent"]["map_builds"]) > int(by[lo, "independent"]["map_builds"])


def test_compare_outputs_detects_a_changed_value(tmp_path):
    rows, ids, values = np.array([2]), np.array([1, 2]), np.array([0.5, np.nan])
    np.savez(tmp_path / "a.npz", rows=rows, ids=ids, values=values)
    np.savez(tmp_path / "b.npz", rows=rows, ids=ids, values=values.copy())
    np.savez(tmp_path / "c.npz", rows=rows, ids=ids, values=np.array([0.5, 0.0]))
    assert bench.compare_outputs({"x": tmp_path / "a.npz", "y": tmp_path / "b.npz"}) == (True, "x")
    assert bench.compare_outputs({"x": tmp_path / "a.npz", "z": tmp_path / "c.npz"})[0] is False
