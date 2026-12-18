"""LTQE-7 probes for Ridge training, model identity and replay."""
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from quant_engine.api import Reason, Refusal, Status, frames_identical
from quant_engine.models.ridge import RidgeLab, SeriesSpec, daily_gram, load_config, run_full, run_sharded, solve_ridge
from quant_engine.models.ridge.lab import BLOCK, BLOCKED, MODEL, STATS
from reference.oracles import raw_ridge

from ..fixtures import copy_fixture, partition_path
from .helpers import attempts, checkpoints, pins


@pytest.fixture
def lab(mock_root, tmp_path):
    cfg = load_config("configs/ridge/tiny.yaml")
    fixture = copy_fixture(mock_root("ridge", "base"), tmp_path / "base")
    return RidgeLab(fixture, tmp_path / "out", cfg.profile, cfg.series)


def delay_rows(lab, dataset, sample, until):
    path = partition_path(lab.fixture, dataset, sample)
    when = lab.calendar.cutoff(until).isoformat()
    pl.read_parquet(path).with_columns(pl.lit(when).alias("available_time")).write_parquet(path)


@pytest.mark.parametrize("dataset", ["ridge/label", "ridge/weight"])
@pytest.mark.parametrize("reverse", [False, True])
def test_02_daily_gram_tracks_visible_rows_in_either_order(lab, dataset, reverse):
    a, b = lab.schedule.anchors[:2]
    t = lab.calendar.sessions[1]
    delay_rows(lab, dataset, t, b)
    days = (b, a) if reverse else (a, b)
    jobs = lab.fit_plan(lab.engine(), (a, b))
    contributions = [lab.day_input(lab.engine(), t, lab.calendar.cutoff(d), compute=True).contribution
                     for d in days]
    assert [c.n_used for c in contributions] == ([4, 0] if reverse else [0, 4])
    assert contributions[0].key != contributions[1].key
    assert {cutoff for sample, cutoff in jobs if sample == t} == {lab.calendar.cutoff(d) for d in days}


def test_03_empty_windows_block_and_retry_without_publishing(lab):
    first, prior, anchor = lab.schedule.anchors[:3]
    delay_rows(lab, "ridge/label", lab.calendar.sessions[1], prior)
    retry = lab.calendar.next_td(anchor, 1)
    for t in lab.schedule.window("rolling", anchor):
        delay_rows(lab, "ridge/label", t, retry)
    run_full(lab)
    exp, roll = (s.name for s in lab.series)
    assert attempts(lab, exp)[0]["status"] == BLOCKED
    assert str(first) not in pins(lab, exp)
    assert all(r.diagnostics["weight_sum"] > 0 for r in lab.ridge_store.receipts(MODEL))
    assert any(r.diagnostics["n_used"] == 0 for r in lab.ridge_store.receipts(STATS))
    engine = lab.engine()
    assert engine.store.receipt(f"l2_{exp}", str(first), "base").status == Status.UNAVAILABLE
    carried = engine.store.receipt(f"l2_{roll}", str(anchor), "base")
    assert carried.status == Status.FALLBACK and carried.model_ref == pins(lab, roll)[str(prior)]
    assert str(anchor) not in pins(lab, roll)
    assert pins(lab, roll)[str(retry)] == f"{roll}:{anchor}"


def test_04_window_change_rejects_attempt_and_output_reuse(lab, tmp_path):
    run_full(lab)
    anchor = lab.schedule.anchors[1]
    roll = lab.series[1].name
    short = replace(lab.cfg, rolling_l=2)
    clean = replace(lab, cfg=short, out=tmp_path / "clean")
    run_full(clean)
    counts = [next(r.diagnostics["n_used"] for r in checkpoints(run, roll) if r.use_day == str(anchor))
              for run in (lab, clean)]
    assert counts == [13, 7]
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        run_full(replace(lab, cfg=short))
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        replace(lab, cfg=short).engine().run(f"l2_{roll}", anchor)


def test_04_close_lambdas_have_distinct_series():
    assert SeriesSpec("rolling", 1.).name != SeriesSpec("rolling", 1.0000001).name


def test_05_single_day_shard_resolves_prior_fallback_origin(lab, mock_root, tmp_path):
    full = replace(lab, fixture=mock_root("ridge", "timing"), snapshot="timing")
    single = replace(full, out=tmp_path / "single")
    day = full.schedule.anchors[1]
    run_full(full)
    run_sharded(single, [day], scheduler="sync", workers=1)
    stores = [x.engine().store for x in (full, single)]
    expected, actual = [s.receipt("l2_expanding_lam1", str(day), "timing") for s in stores]
    assert expected.status == actual.status == Status.FALLBACK
    assert expected.resolved_di == actual.resolved_di == str(lab.calendar.prev_td(day, 1))
    assert expected.model_ref == actual.model_ref
    assert expected.fallback_depth == actual.fallback_depth
    assert frames_identical(stores[0].read(expected), stores[1].read(actual))


def test_06_zero_residual_cannot_certify_ill_conditioned_gram():
    x, y, w = np.array([[1e5, 1e5]]), np.array([1e5]), np.ones(1)
    np.testing.assert_allclose(raw_ridge(x, y, w, 1.)[0], [0.5, 0.5], atol=1e-9, rtol=0)
    with pytest.raises(Refusal, match=Reason.INVALID_INPUT.value):
        solve_ridge(daily_gram(x, y, w)[0], 1.)


def test_06_unsafe_fit_quarantines_prediction_without_pin(lab):
    alt_day, sample = lab.calendar.sessions[:2]
    for dataset, day, fields in (("ridge/raw/pv", sample, lab.cfg.pv_features),
                                 ("ridge/raw/alt", alt_day, lab.cfg.alt_features),
                                 ("ridge/label", sample, ("y",))):
        path = partition_path(lab.fixture, dataset, day)
        pl.read_parquet(path).with_columns(pl.lit(1e5).alias(f) for f in fields).write_parquet(path)
    anchor = lab.schedule.anchors[0]
    run_full(lab, [d for d in lab.use_days if d <= anchor])
    series = lab.series[0].name
    assert attempts(lab, series)[0]["status"] == BLOCKED
    assert not pins(lab, series)
    receipt = lab.engine().store.receipt(f"l2_{series}", str(anchor), "base")
    assert receipt.status == Status.QUARANTINED and receipt.model_ref is None


def test_12_negative_visible_weight_without_label_blocks_training(lab):
    t = lab.calendar.sessions[1]
    path = partition_path(lab.fixture, "ridge/weight", t)
    weights = pl.read_parquet(path)
    bad = weights.head(1).with_columns(pl.lit(999, dtype=pl.Int64).alias("instrument_id"), pl.lit(-1.).alias("w"))
    pl.concat([bad, weights.slice(1)]).write_parquet(path)
    day = lab.day_input(lab.engine(), t, lab.calendar.cutoff(lab.schedule.anchors[0]), compute=True)
    assert day.state == BLOCK and "negative_weight" in day.reason
    assert not lab.ridge_store.receipts(STATS)


def test_04_replay_refuses_changed_training_revision(lab):
    from ..fixtures import write_partition
    anchor = lab.schedule.anchors[0]
    sample = lab.calendar.sessions[1]
    run_full(lab, [anchor])
    write_partition(lab.fixture, "ridge/label", sample, {"instrument_id": [1], "y": [42.]},
                    lab.calendar.cutoff(anchor).isoformat(), revision="r9", sample_day=True)
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        lab.engine().book.model_for(lab.series[0].name, anchor)
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        run_full(lab, [anchor])


def test_02_retry_keeps_earliest_visible_cutoff_in_shards(lab, tmp_path):
    from quant_engine.eval.access.parity import compare_store

    anchor = lab.schedule.anchors[0]
    retry = lab.calendar.next_td(anchor)
    sample = lab.calendar.sessions[1]
    delay_rows(lab, "ridge/label", sample, retry)
    shard = replace(lab, out=tmp_path / "shard")
    run_full(lab)
    run_sharded(shard, workers=2)
    assert str(retry) in pins(shard, lab.series[0].name)
    assert compare_store(lab.ridge_store.root, shard.ridge_store.root)["bitwise_equal"]
