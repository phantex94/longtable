"""Exclusive stage ledger, read cache parity, alpha book on Dask, combined chain evidence (tiny)."""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pytest

from quant_engine.book import Book, backfill, daily_update
from quant_engine.config import load
from quant_engine.eval.barra.pipeline import compare_stores
from quant_engine.evidence import chain_evidence
from quant_engine.profiling import Stopwatch
from quant_engine.scale import ScaleFixture, build

ROOT = Path(__file__).resolve().parents[2]


def test_stopwatch_sections_are_exclusive():
    watch = Stopwatch()
    t0 = time.perf_counter()
    with watch.section("outer"):
        time.sleep(0.01)
        with watch.section("inner"):
            time.sleep(0.04)
    wall = (time.perf_counter() - t0) * 1e3
    assert watch.ms["inner"] >= 40 and watch.ms["outer"] >= 10
    assert abs(watch.ms["outer"] + watch.ms["inner"] - wall) < 1.0   # each ms counted once
    assert watch.calls == {"outer": 1, "inner": 1}


@pytest.fixture(scope="module")
def scale(tmp_path_factory) -> ScaleFixture:
    root = tmp_path_factory.mktemp("scale") / "tiny-6x2"
    fx = ScaleFixture(root, "tiny", 5, 6, 2)
    build(fx)
    return fx


@pytest.mark.acceptance("B11", variant="book")
def test_read_modes_are_speed_only_and_differ_in_reads(scale, tmp_path):
    days = Book(scale).use_days()
    stores, reads = {}, {}
    for mode in ("shared_day", "shared_rings", "independent"):
        store = tmp_path / mode
        backfill(Book(scale, read_mode=mode), store, days[:2])
        res = daily_update(Book(scale, read_mode=mode), store, days[2])
        stores[mode], reads[mode] = store, res["opens"]["read"]
        assert set(res["statuses"].values()) == {"FRESH"}
        assert res["commits"] == scale.datasets and res["bytes_read"] > 0
        assert {"open", "plan", "preflight", "read", "align", "kernel", "write", "verify", "commit"} <= set(res["stages"])
        assert ("prepare" in res["stages"]) == (mode == "shared_day")
    assert reads["shared_day"] == reads["shared_rings"] == 2 + scale.datasets   # each partition once per engine
    assert reads["independent"] == 3 * scale.datasets                          # every group reads its 3 sources
    for mode in ("shared_rings", "independent"):
        par = compare_stores(stores[mode], stores["shared_day"])
        assert par["semantic_exact"] and par["bitwise_equal"] and par["receipts"] > 0


@pytest.mark.acceptance("T-12", variant="chain_unit_test")
@pytest.mark.slow
def test_combined_chain_evidence_tiny(tmp_path):
    cfg = load(ROOT / "configs" / "pipeline" / "tiny.yaml", "pipeline")
    from dataclasses import replace
    result = chain_evidence(replace(cfg, work_dir=tmp_path / "work"), tmp_path / "out")
    assert result["parity_semantic_pass"] and result["parity_bitwise"]
    assert result["same_planner"]["pass"] and result["ridge_unchanged"]["pass"]
    assert result["faults"]["pass"] and result["faults"]["degraded_days"] == 3
    assert result["faults"]["empty_fresh_days"] == 1
    assert result["timing_status_counts"]["book:FALLBACK"] == 6


@pytest.mark.parametrize("mode,instances", [("shared_day", 1), ("shared_rings", 1), ("independent", 4)])
def test_combined_chain_honours_read_mode(tmp_path, mode, instances, monkeypatch):
    """Combined L1 lanes follow read_mode: one access layer per engine, or a fresh one per group."""
    from dataclasses import replace

    from quant_engine import chain
    from quant_engine.access import context
    made = []
    original = context.DataAccess.__init__
    monkeypatch.setattr(context.DataAccess, "__init__", lambda self, *a, **k: (made.append(1), original(self, *a, **k))[1])
    cfg = replace(load(ROOT / "configs" / "pipeline" / "tiny.yaml", "pipeline"), work_dir=tmp_path / "w", read_mode=mode)
    chain.build_fixture(cfg)
    from quant_engine.models.ridge.lab import run_l1
    made.clear()
    run_l1(chain.lab_of(cfg), chain.use_days(cfg)[1:2])
    assert len(made) == instances                     # 2 Barra + 2 Ridge L1 groups


@pytest.mark.parametrize("mode,prepares", [("shared_day", 1), ("shared_rings", 0), ("independent", 0)])
def test_combined_daily_prepares_the_day_only_as_its_read_mode_says(tmp_path, mode, prepares, monkeypatch):
    """No second day scan after the L1 lane: L2 / L3 read committed L1 outputs."""
    from dataclasses import replace

    from quant_engine import chain
    from quant_engine.runtime import Engine
    calls = []
    original = Engine.prepare_day
    monkeypatch.setattr(Engine, "prepare_day", lambda self, di: (calls.append(di), original(self, di))[1])
    cfg = replace(load(ROOT / "configs" / "pipeline" / "tiny.yaml", "pipeline"), work_dir=tmp_path / "w", read_mode=mode)
    out = chain.daily(cfg, date(2020, 1, 6))
    assert len(calls) == prepares and out["status_counts"]


def test_column_errors_match_the_oracle_input_normalised_norms(scale, tmp_path):
    """Benchmark parity uses ACCEPTANCE §A norms: denominators are the raw alpha y and sqrt(w) y, not residuals."""
    import shutil

    import numpy as np
    import polars as pl

    from quant_engine.api import OutputStore
    from quant_engine.benchmark import column_errors, day_inputs
    from reference.oracles import mask_error
    days = Book(scale).use_days()
    a = tmp_path / "a"
    daily_update(Book(scale), a, days[0])
    b = tmp_path / "b"
    shutil.copytree(a, b)
    st = OutputStore(b)
    rec = next(r for r in st.receipts("alpha") if r.output_group == "book_0000")
    frame = st.read(rec)
    col = scale.columns(0)[1]
    frame.with_columns(pl.col(col) + 9e-9).write_parquet(b / rec.path)
    err = column_errors(b, a, scale.root)
    y = day_inputs(scale.root, [days[0].isoformat()]).filter(pl.col("alpha") == col)
    ref = OutputStore(a).read(rec).join(y, on="instrument_id").sort("instrument_id")
    r_ref, y_arr, w = ref[col].to_numpy(), ref["y"].to_numpy(), ref["w"].to_numpy()
    valid = ~np.isnan(r_ref)
    raw = mask_error(r_ref + 9e-9, r_ref, y_arr, valid)
    weighted = mask_error(np.sqrt(w) * (r_ref + 9e-9), np.sqrt(w) * r_ref, np.sqrt(w) * y_arr, valid)
    assert err["max_rel_raw"] == pytest.approx(raw, rel=1e-6)
    assert err["max_rel_weighted"] == pytest.approx(weighted, rel=1e-6)
    assert not err["bitwise_equal"] and err["mask_exact"]
