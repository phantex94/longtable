"""A row-based model runs through the same PIT, pin and inference path as a cached trainer."""
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from quant_engine.api import OutputStore, Refusal, Status
from quant_engine.lifecycle import (Candidate, FeatureGroup, Lifecycle, Series, TrainingConfig, TrainingInputs,
                                    run_full, run_incremental, run_sharded)
from tests import fixtures


class ConstantMean:
    def fit(self, samples, request):
        self.days = [sample.day for sample in samples]
        mean = np.nanmean(np.concatenate([sample.y for sample in samples]))
        return Candidate(pl.DataFrame({"mean": [mean]}))

    def predict(self, features, model):
        return np.full(len(features), model.item())


@pytest.fixture
def config():
    inputs = TrainingInputs(fixtures.ROOT / "configs/families", "ridge/label", "ridge/weight")
    group = FeatureGroup("features", "ridge/raw/pv", ("alpha_000",))
    return TrainingConfig(inputs, (group,), days=8, warmup=4, gap=2, rolling_l=4, refit_every=4)


@pytest.mark.parametrize("run", [run_full, run_incremental, run_sharded])
def test_partial_run_commits_historical_features_before_fit(run, mock_root, tmp_path, config):
    root = mock_root("ridge", "base")
    days = fixtures.sessions(root)
    anchor = days[4]

    class CheckReceipts(ConstantMean):
        def fit(self, samples, request):
            store = OutputStore(tmp_path / "alpha")
            for d in days[1:3]:
                receipt = store.receipt("features", d.isoformat(), request.snapshot)
                assert receipt is not None and receipt.status == Status.FRESH
                assert store.read(receipt).height > 0
            return super().fit(samples, request)

    model = CheckReceipts()
    lab = Lifecycle(root, tmp_path, config, (Series("mean"),), family="dummy", trainer=model, predictor=model)
    run(lab, days=(anchor,))
    assert model.days == days[:2]
    eng = lab.engine()
    for name in ("l2_mean", "l3_combo"):
        assert eng.store.receipt(name, anchor.isoformat(), eng.catalog.snapshot).status == Status.FRESH


@pytest.mark.parametrize("family,field,weight", [
    ("ridge/weight", "w", "ridge/weight"),
    ("ridge/label", "y", "ridge/weight"),
    ("ridge/weight", "w", "ridge/raw/alt"),
    ("ridge/raw/pv", "alpha_000", "ridge/raw/pv"),
])
def test_fit_only_family_cannot_enter_feature_dag(mock_root, tmp_path, config, family, field, weight):
    group = FeatureGroup("features", family, (field,))
    cfg = replace(config, inputs=replace(config.inputs, weight=weight), feature_groups=(group,))
    with pytest.raises(Refusal, match="invalid_input") as exc:
        Lifecycle(mock_root("ridge", "base"), tmp_path, cfg, (Series("mean"),), family="dummy",
                  trainer=ConstantMean(), predictor=ConstantMean())
    assert family in str(exc.value)


def test_extra_l1_cannot_read_training_weight(mock_root, tmp_path, config):
    lab = Lifecycle(mock_root("ridge", "base"), tmp_path, config, (Series("mean"),), family="dummy",
                    trainer=ConstantMean(), predictor=ConstantMean())
    source = lab.registry.spec(config.inputs.weight, ("w",))
    extra = replace(lab.dag()["features"], name="extra", sources=(source,))
    with pytest.raises(Refusal, match="ridge/weight"):
        lab.dag(extra=(extra,))


def test_dummy_model_retries_excludes_fallback_and_serves_only_pins(tmp_path, config):
    root = fixtures.generate(tmp_path / "fixture", "ridge", "base")
    days = fixtures.sessions(root)
    inputs, group = config.inputs, config.feature_groups[0]
    model, series = ConstantMean(), Series("mean")
    fixtures.mark_missing(root, group.family, days[1])
    anchor, retry = days[4:6]
    fixtures.edit_line(root, inputs.label, days[0], available_time=f"{anchor}T12:00:00+08:00")
    lab = Lifecycle(root, tmp_path / "out", config, (series,), family="dummy", trainer=model, predictor=model,
                    stop_before_pin=True)
    eng = lab.engine()
    for d in days[1:6]:
        eng.run(group.name, d)
    assert lab.fit_day(eng, series, days[3]) is None
    assert lab.fit_day(eng, series, anchor)["status"] == "BLOCKED"
    assert lab.fit_day(eng, series, retry)["status"] == "CANDIDATE_ONLY"
    assert model.days == [days[0]]
    with pytest.raises(RuntimeError, match="infer never fits"):
        lab.engine().book.model_for(series.name, retry)

    resumed = replace(lab, stop_before_pin=False)
    result = resumed.fit_day(resumed.engine(), series, retry)
    assert result["excluded"] == [f"{days[1]}:feature_degraded"]
    infer = resumed.engine()
    pin = infer.book.model_for(series.name, retry)
    assert pin.effective_use_day == retry
    expected = pin.artifact.item()
    pin.artifact[0, 0] = -1.0
    assert pin.artifact.item() == expected
    with pytest.raises(Refusal, match="model_not_ready"):
        infer.book.model_for(series.name, anchor)
    receipt = infer.run("l2_mean", retry)
    assert receipt.status == Status.FRESH and receipt.model_ref == pin.model_id
    assert infer.run("l3_combo", retry).status == Status.FRESH
    assert np.all(infer.store.read(receipt)["pred"].to_numpy() == pin.artifact.item())
    assert all(ref.startswith(group.family + ":") and purpose == "integrity"
               for ref, purpose in infer.catalog.read_log)
    assert set(infer.book.reads) == {"dummy_fit_attempt", "dummy_model", "dummy_pin"}
