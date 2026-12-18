"""Regression tests for LTQE-7 Barra critical findings #11, #12 (Barra), #13 (Barra), #14, #20."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest

from quant_engine.api import OutputStore, Reason, Refusal, Status
from quant_engine.operators.barra import FactorCache, Policy, prepare_basis, residualize
from quant_engine.eval.barra import pipeline as bp
from quant_engine.operators.barra.basis import legal_axis
from quant_engine.operators.barra.config import ROOT, load_config
from quant_engine.eval.barra.evaluate import evaluate_day
from reference.oracles import raw_wls_residual


# --------------------------------------------------------------------------- #11 Residual risk
@pytest.mark.parametrize("path", ["B1", "B2", "B3"])
def test_c11_lost_masked_risk_direction_is_quarantined(path):
    """LTQE-7 probe #11: masking out dominant factor leaves 1e-16 direction active; never publish EXACT_ZERO."""
    x = np.array([[1.0, 0.0], [0.0, 1e-16], [0.0, 1e-16]])
    w = np.ones(3)
    y = np.array([np.nan, 1.0, 1.0])
    basis = prepare_basis(np.arange(3), x, w, "probe11", Policy())
    raw = raw_wls_residual(x, w, y)
    assert raw.rank == 1 and np.allclose(raw.residual[1:], 0.0, atol=1e-15)

    res = residualize(basis, y[:, None], path=path, policy=Policy(), cache=FactorCache())
    assert res.columns[0].route == "QUARANTINE"
    assert np.isnan(res.residual).all()


@pytest.mark.parametrize("path", ["B1", "B2", "B3"])
def test_c11_lost_secondary_risk_direction_with_nonzero_qi_is_quarantined(path):
    """When Q_I is non-zero (rank 1) but misses a second direction active on the masked subset, quarantine."""
    x = np.array([
        [1e8, 0.0, 0.0],
        [0.0, 1.0, 1e-5],
        [0.0, -1.0, 1e-5],
        [0.0, 0.0, 1e-5],
    ])
    w = np.ones(4)
    y = np.array([np.nan, 1.0, 1.0, 1.0])
    basis = prepare_basis(np.arange(4), x, w, "probe11-secondary", Policy())
    assert basis.rank == 2  # third direction dropped on full universe (1.7e-13 < rcond)

    res = residualize(basis, y[:, None], path=path, policy=Policy(), cache=FactorCache())
    assert res.columns[0].route == "QUARANTINE"
    assert np.isnan(res.residual).all()


def test_c11_true_zero_design_on_masked_rows_remains_exact_zero():
    """Genuine all-zero raw exposures on the masked subset still publish EXACT_ZERO."""
    x = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    w = np.ones(3)
    y = np.array([np.nan, 1.0, 1.0])
    basis = prepare_basis(np.arange(3), x, w, "true-zero", Policy())
    res = residualize(basis, y[:, None], path="B3", policy=Policy(), cache=FactorCache())
    assert res.columns[0].route == "EXACT_ZERO"
    np.testing.assert_allclose(res.residual[1:, 0], [1.0, 1.0], atol=0.0)


def test_c11_engine_quarantines_group_and_pipeline_retains_both_ranks_and_gates_raw_exposure(tmp_path):
    """Engine quarantines the whole group on lost risk direction; pipeline gate checks raw exposure too."""
    cfg = replace(load_config(ROOT / "configs" / "barra" / "tiny.yaml"),
                  work_dir=tmp_path / "work", out_dir=tmp_path / "out")
    fx = shutil.copytree(bp.fixture(cfg, cfg.variants[0]), tmp_path / "fx")
    day0 = bp.use_days(fx)[0]
    cal = json.loads((fx / "calendar.json").read_text())
    dd = cal["sessions"][cal["sessions"].index(day0.isoformat()) - 1]
    lines = [json.loads(t) for t in (fx / "partitions.jsonl").read_text().splitlines() if t.strip()]
    exp_line = next(x for x in lines if x["dataset"] == "barra/exposure" and x["file_day"] == dd)
    alp_line = next(x for x in lines if x["dataset"] == "barra/raw_alpha" and x["file_day"] == dd)

    exp_df = pl.read_parquet(fx / exp_line["path"]).sort("instrument_id")
    n = exp_df.height
    x0 = np.zeros(n)
    x0[0] = 1.0
    x1 = np.full(n, 1e-16)
    x1[0] = 0.0
    x2 = np.zeros(n)
    exp_df.with_columns(
        pl.Series("x_00", x0), pl.Series("x_01", x1), pl.Series("x_02", x2),
    ).write_parquet(fx / exp_line["path"])

    alp_df = pl.read_parquet(fx / alp_line["path"]).sort("instrument_id")
    y_col = np.ones(n)
    y_col[0] = np.nan
    alp_df.with_columns(pl.Series("alpha_000", y_col)).write_parquet(fx / alp_line["path"])

    res = bp.run_days(fx, tmp_path / "store", [day0], path="B3", policy=cfg.policy, shape=cfg.shape, keep_arrays=True)
    rec = res.receipts[day0.isoformat()]
    assert rec.status == Status.QUARANTINED
    assert rec.path is None
    assert rec.diagnostics["evidence"]["numeric"] == "uncertified_columns"
    assert res.reports[day0.isoformat()].columns[0]["route"] == "QUARANTINE"

    # Pipeline gate keeps both rank reports and fails numeric tolerance if excess raw exposure ever appears
    fake_errors = [{
        "route": "EXACT_ZERO",
        "rank_q": 0,
        "rank_ref_q": 0,
        "rank_raw": 1,
        "rank_agreement": "false",
        "within_budget_q_svd": "true",
        "within_budget_raw_wls": "false",
        "raw_exposure_rel": 1.0,
    }]
    gate = bp.evaluate_gates(fake_errors, cfg.policy)
    assert gate["rank_disagreements_raw_vs_q"] == 1
    assert gate["published_excess_raw_exposure"] == 1
    assert gate["numeric_tolerance_pass"] is False


# --------------------------------------------------------------------------- #12 (Barra) Negative weight hidden
def test_c12_legal_axis_rejects_negative_weight_without_exposure():
    """LTQE-7 probe #12: weight -1 on a row without exposure must raise Refusal, not return False."""
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    w = np.array([1.0, -1.0, 1.0])
    present = np.array([True, False, True])
    with pytest.raises(Refusal) as err:
        legal_axis(x, w, present)
    assert err.value.reason == Reason.INVALID_INPUT
    assert err.value.evidence["barra"] == "negative_weight"


def test_c12_engine_quarantines_negative_weight_missing_from_exposure(tmp_path):
    """Visible negative weight in barra/weight whose instrument_id is absent from barra/exposure quarantines the day."""
    cfg = replace(load_config(ROOT / "configs" / "barra" / "tiny.yaml"),
                  work_dir=tmp_path / "work", out_dir=tmp_path / "out")
    fx = shutil.copytree(bp.fixture(cfg, cfg.variants[0]), tmp_path / "fx")
    day0 = bp.use_days(fx)[0]
    cal = json.loads((fx / "calendar.json").read_text())
    dd = cal["sessions"][cal["sessions"].index(day0.isoformat()) - 1]
    lines = [json.loads(t) for t in (fx / "partitions.jsonl").read_text().splitlines() if t.strip()]
    w_line = next(x for x in lines if x["dataset"] == "barra/weight" and x["file_day"] == dd)
    w_path = fx / w_line["path"]
    w_df = pl.read_parquet(w_path)
    extra = w_df.slice(0, 1).with_columns(
        pl.lit(88_888_888, dtype=pl.Int64).alias("instrument_id"),
        pl.lit(-1.0, dtype=pl.Float64).alias("w"),
    )
    new_w = pl.concat([w_df, extra])
    new_w.write_parquet(w_path)
    w_line["row_count"] = new_w.height
    (fx / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))

    res = bp.run_days(fx, tmp_path / "store", [day0], path="B3", policy=cfg.policy, shape=cfg.shape)
    rec = res.receipts[day0.isoformat()]
    assert rec.status == Status.QUARANTINED
    assert rec.diagnostics["evidence"]["barra"] == "negative_weight"


# --------------------------------------------------------------------------- #13 (Barra) Wrong fixture reuse
def test_c13_fixture_compares_spec_and_allocates_snapshot_on_mismatch(tmp_path):
    """LTQE-7 probe #13: requesting seed 1234 after seed 261217 allocates a new snapshot without clobbering."""
    cfg = replace(load_config(ROOT / "configs" / "barra" / "tiny.yaml"),
                  work_dir=tmp_path / "work", out_dir=tmp_path / "out")
    base = cfg.variants[0]

    fx_orig = bp.fixture(cfg, base)
    assert json.loads((fx_orig / "run_manifest.json").read_text())["seed"] == 261217

    # Exact match reuses
    assert bp.fixture(cfg, base) == fx_orig

    # Seed mismatch allocates a sibling snapshot and preserves original untouched
    cfg_1234 = replace(cfg, seed=1234)
    fx_1234 = bp.fixture(cfg_1234, base)
    assert fx_1234 != fx_orig
    assert json.loads((fx_1234 / "run_manifest.json").read_text())["seed"] == 1234
    assert json.loads((fx_orig / "run_manifest.json").read_text())["seed"] == 261217
    assert bp.fixture(cfg_1234, base) == fx_1234

    # Scenario / mask / coverage mismatch under the same variant name allocates a new snapshot
    alt_mask = replace(base, mask_case="independent")
    fx_mask = bp.fixture(cfg, alt_mask)
    assert fx_mask != fx_orig
    assert json.loads((fx_mask / "run_manifest.json").read_text())["mask_case"] == "independent"

    alt_cov = replace(base, coverage=0.5)
    fx_cov = bp.fixture(cfg, alt_cov)
    assert fx_cov not in (fx_orig, fx_mask)
    assert json.loads((fx_cov / "run_manifest.json").read_text())["coverage"] == 0.5

    # Shape (custom days) mismatch allocates a new snapshot and honors seed
    cfg_days = replace(cfg, days=4, seed=4321)
    fx_days = bp.fixture(cfg_days, base)
    assert fx_days != fx_orig
    m_days = json.loads((fx_days / "run_manifest.json").read_text())
    assert m_days["seed"] == 4321 and m_days["profile_params"]["days"] == 4

    # Registry mismatch recorded in fixture_spec.json forces a new snapshot without deleting original
    spec_path = fx_orig / bp.FIXTURE_SPEC_FILE
    spec = json.loads(spec_path.read_text())
    spec["registry"]["families"]["barra/weight"]["di_shift_back_days"] = 99
    spec_path.write_text(json.dumps(spec, indent=2))
    fx_reg = bp.fixture(cfg, base)
    assert fx_reg != fx_orig
    assert json.loads(spec_path.read_text())["registry"]["families"]["barra/weight"]["di_shift_back_days"] == 99


# --------------------------------------------------------------------------- #14 Mixed export
def test_c14_dump_selects_requested_identity_and_enforces_uniqueness(tmp_path):
    """LTQE-7 probe #14: running base then timing into one store must dump only the requested snapshot cleanly."""
    q = load_config(ROOT / "configs" / "barra" / "tiny.yaml")
    store = tmp_path / "store"
    dump_path = tmp_path / "dump.parquet"
    for v in ("base", "timing"):
        q = replace(q, work_dir=tmp_path / "work",
                    run=replace(q.run, variant=v, store=store, dump=dump_path))
        bp.residualize(q)

    # Dump timing (current q.run.variant == "timing")
    out_timing = bp.dump(q)
    assert out_timing["receipts"] == 8
    assert out_timing["output_group"] == bp.GROUP
    assert out_timing["snapshot"] == "tiny-timing"
    assert out_timing["operator_version"] == "barra_residual@1-B3"

    df = pl.read_parquet(dump_path)
    assert df.select("use_day", "instrument_id").is_duplicated().sum() == 0
    assert df["output_group"].unique().to_list() == [bp.GROUP]
    assert df["snapshot"].unique().to_list() == ["tiny-timing"]
    assert df["operator_version"].unique().to_list() == ["barra_residual@1-B3"]

    rec_df = pl.read_parquet(out_timing["receipts_file"])
    assert rec_df.height == 8
    assert rec_df["snapshot"].unique().to_list() == ["tiny-timing"]
    assert rec_df["output_group"].unique().to_list() == [bp.GROUP]

    # Dump base from the SAME shared store selects only base
    q_base = replace(q, run=replace(q.run, variant="base", dump=tmp_path / "dump_base.parquet"))
    out_base = bp.dump(q_base)
    assert out_base["receipts"] == 8
    assert out_base["snapshot"] == "tiny-base"
    df_base = pl.read_parquet(q_base.run.dump)
    assert df_base.select("use_day", "instrument_id").is_duplicated().sum() == 0
    assert df_base["snapshot"].unique().to_list() == ["tiny-base"]

    # Another output_group in the same store is also excluded
    other_store = OutputStore(store)
    sample_rec = next(r for r in other_store.receipts("alpha") if r.snapshot == "tiny-timing" and r.path)
    other_frame = other_store.read(sample_rec)
    other_draft = replace(sample_rec, output_group="other_group", path=None, commit_seq=0)
    other_store.commit(other_store.stage(other_draft, other_frame))
    assert bp.dump(q)["receipts"] == 8

    # Wrong operator path / version is refused (no silent mix or wrong-version export)
    q_b2 = replace(q, run=replace(q.run, path="B2"))
    with pytest.raises(ValueError, match="no committed receipts"):
        bp.dump(q_b2)

    # Duplicate (use_day, instrument_id) rows inside a snapshot are refused before writing
    dup_rec = replace(sample_rec, commit_seq=999)
    with (store / "receipts.jsonl").open("a", encoding="utf8") as handle:
        handle.write(json.dumps(asdict(dup_rec), default=str) + "\n")
    with pytest.raises(Refusal) as err:
        bp.dump(q)
    assert err.value.reason == Reason.CONTENT_CONFLICT


# --------------------------------------------------------------------------- #20 Biased B0
def test_c20_b0_branches_before_basis_build_and_avoids_basis_rank_refusals(tmp_path):
    """LTQE-7 probe #20: B0 must build 0 bases, charge 0 basis_ms, and avoid basis rank refusals."""
    cfg = replace(load_config(ROOT / "configs" / "barra" / "tiny.yaml"),
                  work_dir=tmp_path / "work", out_dir=tmp_path / "out")
    fx_base = bp.fixture(cfg, cfg.variants[0])
    day0 = bp.use_days(fx_base)[0]

    res = bp.run_days(fx_base, tmp_path / "raw_base", [day0], path="B0", policy=cfg.policy, shape=cfg.shape,
                      keep_arrays=True)
    assert res.basis_builds == 0
    assert res.stage_ms["basis_ms"] == 0.0
    rep = res.reports[day0.isoformat()]
    assert rep.basis_route == "NONE" and rep.basis_rank == 0
    assert rep.arrays["basis"] is None
    # evaluate_day handles B0 reports cleanly too
    eval_rows = evaluate_day(rep)
    assert len(eval_rows) == cfg.shape["m"]

    # Near-threshold matrix with tiny mp_max_size causes B3 prepare_basis to quarantine, but B0 must succeed
    near_var = next(v for v in cfg.variants if v.name == "near_threshold")
    fx_near = bp.fixture(cfg, near_var)
    tight = replace(cfg.policy, mp_max_size=1)
    res_b3 = bp.run_days(fx_near, tmp_path / "near_b3", [day0], path="B3", policy=tight, shape=cfg.shape)
    assert res_b3.receipts[day0.isoformat()].status == Status.QUARANTINED
    assert res_b3.receipts[day0.isoformat()].diagnostics["evidence"]["numeric"] == "basis_rank_unsettled"

    res_b0 = bp.run_days(fx_near, tmp_path / "near_b0", [day0], path="B0", policy=tight, shape=cfg.shape)
    assert res_b0.basis_builds == 0
    assert res_b0.stage_ms["basis_ms"] == 0.0
    assert res_b0.receipts[day0.isoformat()].status == Status.FRESH
