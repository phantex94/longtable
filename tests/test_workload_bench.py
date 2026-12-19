"""Tests for Issue #5 realistic workload benchmark harness (TC-B1..B6)."""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

from quant_engine import cli
from quant_engine.access.context import DataAccess
from quant_engine.access.family import FamilyRegistry
from quant_engine.catalog import Catalog
from quant_engine.eval.access.workload import CSV_COLUMNS, load_config
from quant_engine.eval.access.workload_fixture import (
    ALL_FAMILIES, D1_OHLCV, D2_MICRO, D3_VALUATION, D4_EVENTS, D5_SENTIMENT,
    FixtureSpec, build_workload_fixture,
)
from quant_engine.temporal import Calendar
from quant_engine.utils.config import ConfigError

ROOT = Path(__file__).resolve().parents[1]


def test_fixture_heterogeneity_and_pit_properties(tmp_path):
    spec = FixtureSpec(tickers=120, days=20, backdays=10, seed=77, events_per_day_min=20,
                       events_per_day_max=35, late_row_rate=0.04, d2_zero_vol_days=2)
    root = tmp_path / "fx"
    manifest = build_workload_fixture(root, spec)
    assert manifest["status"] == "complete"
    assert manifest["physical_sessions"] == 31
    assert manifest["use_days_count"] == 20
    assert manifest["listing_drift_total"] > 0
    assert manifest["delist_total"] > 0

    # Distinct key columns and dtypes across the 5 families
    reg = FamilyRegistry.load(root / "families")
    assert set(reg.families) == set(ALL_FAMILIES)
    assert len({reg[f].di_index for f in ALL_FAMILIES}) == 5
    assert len({reg[f].ii_index for f in ALL_FAMILIES}) == 5
    assert reg[D4_EVENTS].is_sparse

    cov = manifest["coverage_observed"]
    assert 0.95 <= cov[D1_OHLCV] <= 1.0
    assert 0.92 <= cov[D2_MICRO] <= 0.99
    assert 0.88 <= cov[D3_VALUATION] <= 0.99
    assert 0.78 <= cov[D5_SENTIMENT] <= 0.92

    # Distinct di dtypes on disk (Date, String, Int64)
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")
    d0 = cal.sessions[0]
    di_dtypes = {}
    for fam in ALL_FAMILIES:
        ref = cat.entries(fam, d0)[0]
        di_dtypes[fam] = pl.read_parquet_schema(cat.path(ref))[reg[fam].di_index]
    assert di_dtypes[D1_OHLCV] == pl.Date
    assert di_dtypes[D2_MICRO] == pl.String
    assert di_dtypes[D3_VALUATION] == pl.Int64

    # D2 zero-volume rows present on declared sessions
    assert len(manifest["d2_zero_vol_days"]) == 2
    zv = manifest["d2_zero_vol_days"][0]
    zv_ref = cat.entries(D2_MICRO, date.fromisoformat(zv["file_day"]))[0]
    zv_df = pl.read_parquet(cat.path(zv_ref))
    assert int((zv_df["trade_vol"] == 0.0).sum()) == zv["count"]

    # D4 mid-month revision PIT visibility
    assert manifest["d4_revisions"]
    rev = manifest["d4_revisions"][0]
    orig_d = date.fromisoformat(rev["orig_day"])
    before_ref, _ = cat.resolve(D4_EVENTS, orig_d, cal.cutoff(date.fromisoformat(rev["before_use_day"])))
    after_ref, _ = cat.resolve(D4_EVENTS, orig_d, cal.cutoff(date.fromisoformat(rev["first_visible_use_day"])))
    assert before_ref.revision_id == "r0"
    assert after_ref.revision_id == "r1"

    # D4 late known_at > cutoff row exclusion before visible_use_day
    assert 0.01 <= manifest["d4_late_row_rate"] <= 0.10
    assert manifest["d4_late_sample_days"]
    late = manifest["d4_late_sample_days"][0]
    acc = DataAccess(cat, cal, registry=reg)
    fday = date.fromisoformat(late["file_day"])
    ref_b, _ = cat.resolve(D4_EVENTS, fday, cal.cutoff(date.fromisoformat(late["blocked_use_day"])))
    ref_v, _ = cat.resolve(D4_EVENTS, fday, cal.cutoff(date.fromisoformat(late["visible_use_day"])))
    lay_b = acc.layout(reg[D4_EVENTS], ref_b, cal.cutoff(date.fromisoformat(late["blocked_use_day"])))
    lay_v = acc.layout(reg[D4_EVENTS], ref_v, cal.cutoff(date.fromisoformat(late["visible_use_day"])))
    assert lay_b.late == late["late_count"]
    assert lay_v.late == 0

    # Idempotent reuse
    again = build_workload_fixture(root, spec)
    assert again["created"] == manifest["created"]


def test_fixture_symbol_master_mode(tmp_path):
    spec = FixtureSpec(tickers=60, days=8, backdays=5, seed=11, instrument_mapping="symbol_master",
                       events_per_day_min=10, events_per_day_max=15, d2_zero_vol_days=1)
    root = tmp_path / "fx_sym"
    build_workload_fixture(root, spec)
    assert (root / "symbol_master.json").is_file()
    reg = FamilyRegistry.load(root / "families")
    cat = Catalog(root, reg)
    cal = Calendar.from_json(root / "calendar.json")
    acc = DataAccess(cat, cal, registry=reg)
    assert acc.symbols is not None


@pytest.mark.parametrize("cfg_rel", [
    "configs/access/workload_tiny.yaml",
    "configs/access/workload_realistic.yaml",
])
def test_workload_configs_dry_run_valid(cfg_rel, capsys):
    path = ROOT / cfg_rel
    assert cli.main(["access", "workload", "-c", str(path), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["command"] == "access"
    assert out["action"] == "workload"


def test_workload_invalid_config_refused(tmp_path, capsys):
    base = yaml.safe_load((ROOT / "configs/access/workload_tiny.yaml").read_text())
    bad_cases = (
        ({**base, "extra_key": 1}, "extra_key"),
        ({k: v for k, v in base.items() if k != "b4"}, "b4"),
        ({k: v for k, v in base.items() if k != "b6"}, "b6"),
        ({**base, "b6": {"alphas": 4, "short_days": [999]}}, "b6.short_days"),
        ({**base, "case": "pipeline"}, "case"),
        ({**base, "cases": ["TC-B99"]}, "cases"),
        ({**base, "fixture": {**base["fixture"], "start": "not-a-date"}}, "fixture.start"),
    )
    for raw, field in bad_cases:
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
            load_config(p)
        assert cli.main(["access", "workload", "-c", str(p), "--dry-run"]) == 2
        assert "invalid_config" in capsys.readouterr().err


def test_workload_tiny_end_to_end(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "configs/access/workload_tiny.yaml").read_text())
    raw["work_dir"] = str(tmp_path / "tiny_run")
    cfg_path = tmp_path / "workload_tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))

    assert cli.main(["access", "workload", "-c", str(cfg_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["cases_run"] == ["TC-B1", "TC-B2", "TC-B3", "TC-B4", "TC-B5", "TC-B6"]

    csv_path = Path(out["metrics_csv"])
    summary_path = Path(out["summary_json"])
    assert csv_path.is_file()
    assert summary_path.is_file()

    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == CSV_COLUMNS
        rows = list(reader)

    by_key = {(r["case_id"], r["variant"], r["topology"]): r for r in rows}
    expected_keys = {
        ("TC-B1", "1x1", "single_process"),
        ("TC-B2", "10x1", "single_process"),
        ("TC-B2", "50x1", "single_process"),
        ("TC-B3", "1x10_loop", "single_process"),
        ("TC-B3", "1x10_vec", "single_process"),
        ("TC-B4", "1x10_stress", "single_process"),
        ("TC-B5", "B1_1x1", "single_process"),
        ("TC-B5", "B1_1x1", "dask_cold_shards"),
        ("TC-B5", "B1_1x1", "dask_contiguous_ranges"),
        ("TC-B5", "B3_1x10_vec", "single_process"),
        ("TC-B5", "B3_1x10_vec", "dask_cold_shards"),
        ("TC-B5", "B3_1x10_vec", "dask_contiguous_ranges"),
        ("TC-B5", "B5_heavy_1x1", "single_process"),
        ("TC-B5", "B5_heavy_1x1", "dask_cold_shards"),
        ("TC-B5", "B5_heavy_1x1", "dask_contiguous_ranges"),
        ("TC-B6", "heavy_12x1_1d", "single_process_shared_day"),
        ("TC-B6", "heavy_12x1_1d", "dask_1_alpha_per_task"),
        ("TC-B6", "heavy_12x1_1d", "dask_chunked_shared_day"),
        ("TC-B6", "heavy_12x1_3d", "single_process_shared_day"),
        ("TC-B6", "heavy_12x1_3d", "dask_1_alpha_per_task"),
        ("TC-B6", "heavy_12x1_3d", "dask_chunked_shared_day"),
    }
    assert set(by_key) == expected_keys

    # TC-B3 vs TC-B2 (10x1): numeric parity and 10x fewer output files
    b2_10 = by_key[("TC-B2", "10x1", "single_process")]
    b3_vec = by_key[("TC-B3", "1x10_vec", "single_process")]
    assert b3_vec["parity_ok"] == "True"
    assert int(b2_10["output_files"]) == 10 * int(b3_vec["output_files"])

    # TC-B4: M4 +/-inf -> NaN sanitization keeps all days FRESH with exact per-column diagnostics & masks
    summary = json.loads(summary_path.read_text())
    b4_detail = summary["details"]["TC-B4"]
    assert summary["details"]["TC-B3"]["1x10_vec"]["marks_present"] is True
    assert summary["details"]["TC-B3"]["1x10_loop"]["marks_present"] is True
    assert b4_detail["pit_checks"]["d4_revision_pit_ok"] is True
    assert b4_detail["pit_checks"]["d4_late_known_at_pit_ok"] is True
    assert b4_detail["pit_checks"]["inf_sanitized_ok"] is True
    assert b4_detail["pit_checks"]["marks_present_ok"] is True
    assert b4_detail["pit_checks"]["inf_group_quarantined"] is False
    assert int(by_key[("TC-B4", "1x10_stress", "single_process")]["quarantined_group_days"]) == 0
    assert int(by_key[("TC-B4", "1x10_stress", "single_process")]["fresh_group_days"]) == 30
    assert int(by_key[("TC-B4", "1x10_stress", "single_process")]["raw_evictions"]) > 0
    assert b4_detail["incremental_parity"]["parity_ok"] is True
    assert b4_detail["incremental_parity"]["max_abs_diff"] == 0.0
    assert b4_detail["incremental_parity"]["min_rank_ic"] >= 1.0 - 1e-12

    # TC-B5: cold shards have higher halo amplification than contiguous ranges; parity holds (incl. heavy)
    for var in ("B1_1x1", "B5_heavy_1x1"):
        b5_cold = by_key[("TC-B5", var, "dask_cold_shards")]
        b5_contig = by_key[("TC-B5", var, "dask_contiguous_ranges")]
        assert float(b5_cold["halo_ratio"]) > float(b5_contig["halo_ratio"])
        assert b5_cold["parity_ok"] == "True"
        assert b5_contig["parity_ok"] == "True"
    assert float(by_key[("TC-B5", "B5_heavy_1x1", "dask_contiguous_ranges")]["max_abs_diff"]) <= 1e-12
    assert float(by_key[("TC-B5", "B5_heavy_1x1", "dask_contiguous_ranges")]["min_rank_ic"]) >= 0.999999

    # TC-B6: 1d & 3d alpha-parallel parity, I/O sharing, and chunk counts
    for var, w_days in (("heavy_12x1_1d", 1), ("heavy_12x1_3d", 3)):
        r_sp = by_key[("TC-B6", var, "single_process_shared_day")]
        r_fine = by_key[("TC-B6", var, "dask_1_alpha_per_task")]
        r_chunk = by_key[("TC-B6", var, "dask_chunked_shared_day")]
        assert int(r_sp["use_days"]) == w_days
        assert float(r_sp["halo_ratio"]) == 1.0
        assert int(r_fine["shards"]) == 12
        assert int(r_chunk["shards"]) == 2
        assert float(r_fine["halo_ratio"]) > float(r_chunk["halo_ratio"])
        for arm in (r_fine, r_chunk):
            assert arm["parity_ok"] == "True"
            assert float(arm["max_abs_diff"]) <= 1e-12
            assert float(arm["min_rank_ic"]) >= 0.999999
            assert int(arm["fresh_group_days"]) == 12 * w_days
