"""M3 contiguous date-range backfill: helper, book/lifecycle defaults, halo, parity and RSS hygiene."""
from __future__ import annotations

import gc
import json
import weakref
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from quant_engine import cli
from quant_engine.access.alpha import Alpha, AlphaMeta, ReadDecl
from quant_engine.api import Engine, OutputStore
from quant_engine.book import Book, backfill as book_backfill
from quant_engine.config import ConfigError, load as load_qe_config
from quant_engine.eval.access.workload import compare_stores_numeric
from quant_engine.eval.barra.pipeline import compare_stores
from quant_engine.models.ridge import (RidgeLab, load_config as load_ridge_config, run_backfill, run_full,
                                       run_incremental, run_sharded)
from quant_engine.scale import ScaleFixture, build as build_scale
from quant_engine.utils.execution import contiguous_ranges, release_engine

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ contiguous_ranges
def test_contiguous_ranges_edge_cases():
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]

    assert contiguous_ranges([], 1) == []
    assert contiguous_ranges((), 4) == []
    assert contiguous_ranges(days[:2], 4) == [(days[0],), (days[1],)]
    assert contiguous_ranges(days, 1) == [tuple(days)]

    balanced = contiguous_ranges(days, 4)
    assert [len(r) for r in balanced] == [3, 3, 2, 2]
    assert tuple(d for r in balanced for d in r) == tuple(days)
    for r in balanced:
        assert list(r) == sorted(r)
    for a, b in zip(balanced, balanced[1:]):
        assert a[-1] < b[0]

    exact = contiguous_ranges(days[:8], 4)
    assert [len(r) for r in exact] == [2, 2, 2, 2]
    assert tuple(d for r in exact for d in r) == tuple(days[:8])

    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="workers"):
            contiguous_ranges(days, bad)


# ------------------------------------------------------------------ book.backfill
@pytest.fixture(scope="module")
def scale_12d(tmp_path_factory) -> ScaleFixture:
    root = tmp_path_factory.mktemp("scale_m3") / "tiny-2x2-12d"
    fx = ScaleFixture(root, "tiny", 12, 2, 2)
    build_scale(fx)
    return fx


def test_book_backfill_contiguous_default_respects_block_days_and_parity(scale_12d, tmp_path, monkeypatch):
    book = Book(scale_12d)
    days = book.use_days()
    prep_lens: list[int] = []
    orig_prep = Engine.prepare_block

    def spy_prep(self, blk_days, names=None):
        prep_lens.append(len(blk_days))
        return orig_prep(self, blk_days, names)

    monkeypatch.setattr(Engine, "prepare_block", spy_prep)
    st_contig = tmp_path / "contig_single"
    res_contig = book_backfill(book, st_contig, days, block_days=3)
    assert res_contig["topology"] == "contiguous"
    assert res_contig["blocks"] == 1
    assert prep_lens == [3, 3, 3, 3]
    assert res_contig["status_counts"]["FRESH"] == len(days) * scale_12d.datasets

    st_cold = tmp_path / "cold_single"
    res_cold = book_backfill(book, st_cold, days, topology="cold_shards", shard_days=3)
    assert res_cold["topology"] == "cold_shards"
    assert res_cold["blocks"] == 4

    par = compare_stores(st_contig, st_cold)
    assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"]
    assert par["max_abs_diff"] == 0.0
    num = compare_stores_numeric(st_contig, book.groups, st_cold, book.groups, days, scale_12d.root.name)
    assert num["parity_ok"] and num["max_abs_diff"] == 0.0 and num["min_rank_ic"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="topology"):
        book_backfill(book, tmp_path / "bad", days, topology="unknown")


def test_book_backfill_rolling_lookback_fewer_opens_and_exact_parity(scale_12d, tmp_path, monkeypatch):
    """On a multi-day lookback alpha, default contiguous backfill opens strictly fewer partitions than cold shards."""
    from quant_engine import book as book_mod

    book = Book(scale_12d)
    days = book.use_days()[4:]  # 8 use_days with full 5-day lookback history
    ds_name = scale_12d.dataset(0)
    col_name = scale_12d.columns(0)[0]

    class RollMeanAlpha(Alpha):
        def compute(self, ctx) -> None:
            s = ctx.read(f"{ds_name}.{col_name}", lookback=5)
            mat = s.values[:, :, 0]
            valid = np.isfinite(mat)
            cnt = valid.sum(axis=0)
            vals = np.where(cnt > 0, np.where(valid, mat, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
            ctx.emit_rows(ctx.axis.ids, vals[:, None])

    roll_alpha = RollMeanAlpha(AlphaMeta(
        name="roll_0000", version="1", level="L1",
        reads=(ReadDecl(ds_name, (col_name,), 5),), outputs=("sig",),
    ))

    monkeypatch.setattr(book_mod, "book_specs", lambda bk, reg, runner: (roll_alpha.spec(reg),))
    monkeypatch.setattr(Book, "groups", property(lambda self: ("roll_0000",)))

    st_contig = tmp_path / "roll_contig"
    st_cold = tmp_path / "roll_cold"
    res_contig = book_backfill(book, st_contig, days, workers=2)
    res_cold = book_backfill(book, st_cold, days, topology="cold_shards", shard_days=2)

    assert res_contig["topology"] == "contiguous" and res_contig["blocks"] == 2
    assert res_cold["topology"] == "cold_shards" and res_cold["blocks"] == 4
    assert res_contig["opens"]["read"] < res_cold["opens"]["read"]
    assert res_contig["bytes_read"] < res_cold["bytes_read"]

    par = compare_stores(st_contig, st_cold)
    assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"]
    assert par["max_abs_diff"] == 0.0
    num = compare_stores_numeric(st_contig, ("roll_0000",), st_cold, ("roll_0000",), days, scale_12d.root.name)
    assert num["parity_ok"] and num["max_abs_diff"] == 0.0 and num["min_rank_ic"] == pytest.approx(1.0)


def test_book_backfill_dask_detects_workers_and_matches_single_process(scale_12d, tmp_path):
    from distributed import Client, LocalCluster

    book = Book(scale_12d)
    days = book.use_days()[:6]
    st_single = tmp_path / "single"
    st_dask = tmp_path / "dask"
    book_backfill(book, st_single, days)

    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None, silence_logs=40)
    client = Client(cluster)
    try:
        client.wait_for_workers(2)
        res = book_backfill(book, st_dask, days, client=client, block_days=2)
    finally:
        client.close()
        cluster.close()

    assert res["topology"] == "contiguous" and res["blocks"] == 2
    par = compare_stores(st_dask, st_single)
    assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"] and par["max_abs_diff"] == 0.0


# ------------------------------------------------------------------ lifecycle.execution
def test_lifecycle_contiguous_backfill_parity_and_shuffled_preserved(mock_root, tmp_path, monkeypatch):
    """Contiguous run_backfill matches run_full/run_incremental/run_sharded bitwise while keeping run_sharded shuffled."""
    cfg = load_ridge_config(ROOT / "configs/ridge/tiny.yaml")
    src = mock_root("ridge", "timing")
    full_lab = RidgeLab(src, tmp_path / "full", cfg.profile, cfg.series)
    inc_lab = RidgeLab(src, tmp_path / "inc", cfg.profile, cfg.series)
    bf_threads = RidgeLab(src, tmp_path / "bf_threads", cfg.profile, cfg.series)
    bf_procs = RidgeLab(src, tmp_path / "bf_procs", cfg.profile, cfg.series)
    shd_lab = RidgeLab(src, tmp_path / "shd", cfg.profile, cfg.series)

    run_full(full_lab)
    run_incremental(inc_lab)

    prep_lens: list[int] = []
    orig_prep = Engine.prepare_block
    monkeypatch.setattr(Engine, "prepare_block",
                        lambda self, blk_days, names=None: (prep_lens.append(len(blk_days)), orig_prep(self, blk_days, names))[1])
    bf_detail = run_backfill(bf_threads, workers=2, block_days=4, scheduler="threads")
    monkeypatch.undo()

    assert bf_detail["topology"] == "contiguous"
    assert len(bf_detail["blocks"]) == 2
    assert [d for b in bf_detail["blocks"] for d in b] == [d.isoformat() for d in full_lab.use_days]
    assert prep_lens and max(prep_lens) <= 4

    bf_proc_detail = run_backfill(bf_procs, workers=2, block_days=4, scheduler="processes")
    assert bf_proc_detail["topology"] == "contiguous" and len(bf_proc_detail["blocks"]) == 2

    shd_detail = run_sharded(shd_lab, workers=2, shard_days=3, seed=7, scheduler="threads")
    assert shd_detail["topology"] == "shuffled"
    assert len(shd_detail["blocks"]) > 2
    assert [d for b in shd_detail["blocks"] for d in b] != [d.isoformat() for d in full_lab.use_days]

    for other in (inc_lab, bf_threads, bf_procs, shd_lab):
        par = compare_stores(full_lab.out / "alpha", other.out / "alpha")
        assert par["semantic_exact"] and par["mask_exact"] and par["bitwise_equal"] and par["max_abs_diff"] == 0.0
        rpar = compare_stores(full_lab.out / "ridge", other.out / "ridge")
        assert rpar["semantic_exact"] and rpar["mask_exact"] and rpar["bitwise_equal"]


def test_release_engine_breaks_planner_cycle_without_gc(scale_12d, tmp_path):
    """release_engine drops DataAccess caches and breaks Engine <-> Planner cycles immediately."""
    from quant_engine.book import open_engine

    book = Book(scale_12d)
    days = book.use_days()[:2]
    eng, _, _ = open_engine(book, tmp_path / "st")
    eng.prepare_day(days[0])
    eng.stage_group(book.groups[0], days[0], fast=True)
    w_eng = weakref.ref(eng)
    w_acc = weakref.ref(eng.data_access())

    gc.disable()
    try:
        release_engine(eng)
        del eng
        assert w_eng() is None
        assert w_acc() is None
    finally:
        gc.enable()


def test_cli_backfill_defaults_contiguous_and_rejects_bad_topology(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "configs/pipeline/tiny.yaml").read_text())
    raw["work_dir"] = str(tmp_path / "work")
    cfg_path = tmp_path / "pipe.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    assert cli.main(["backfill", "-c", str(cfg_path), "--start", "2020-01-02", "--end", "2020-01-09"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["topology"] == "contiguous" and out["use_days"] == 6

    bad = {**raw, "run": {**raw["run"], "topology": "random_walk"}}
    bad_path = tmp_path / "bad_pipe.yaml"
    bad_path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ConfigError, match=r"run\.topology"):
        load_qe_config(bad_path, "pipeline")

    bench = yaml.safe_load((ROOT / "configs/benchmark/tiny.yaml").read_text())
    bench_contig = {**bench, "backfill": {"days": 6, "topology": "contiguous", "repetitions": 1}}
    bc_path = tmp_path / "bench_contig.yaml"
    bc_path.write_text(yaml.safe_dump(bench_contig))
    parsed = load_qe_config(bc_path, "benchmark")
    assert parsed.backfill_topology == "contiguous" and parsed.backfill_shard_days == ()

    bench_bad = {**bench, "backfill": {"days": 6, "topology": "cold_shards", "repetitions": 1}}
    bb_path = tmp_path / "bench_bad.yaml"
    bb_path.write_text(yaml.safe_dump(bench_bad))
    with pytest.raises(ConfigError, match=r"backfill\.shard_days"):
        load_qe_config(bb_path, "benchmark")
