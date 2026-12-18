"""A row-based model runs through the same PIT, pin and inference path as a cached trainer."""
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from quant_engine.api import Refusal, Status
from quant_engine.lifecycle import Candidate, FeatureGroup, Lifecycle, Series, TrainingConfig, TrainingInputs
from tests import fixtures


class ConstantMean:
    def fit(self, samples, request):
        self.days = [sample.day for sample in samples]
        mean = np.nanmean(np.concatenate([sample.y for sample in samples]))
        return Candidate(pl.DataFrame({"mean": [mean]}))

    def predict(self, features, model):
        return np.full(len(features), model.item())


def test_dummy_model_retries_excludes_fallback_and_serves_only_pins(tmp_path):
    root = fixtures.generate(tmp_path / "fixture", "ridge", "base")
    days = fixtures.sessions(root)
    inputs = TrainingInputs(fixtures.ROOT / "config/families", "ridge/label", "ridge/weight")
    group = FeatureGroup("features", "ridge/raw/pv", ("alpha_000",))
    cfg = TrainingConfig(inputs, (group,), days=8, warmup=4, gap=2, rolling_l=4, refit_every=4)
    model, series = ConstantMean(), Series("mean")
    fixtures.mark_missing(root, group.family, days[1])
    anchor, retry = days[4:6]
    fixtures.edit_line(root, inputs.label, days[0], available_time=f"{anchor}T12:00:00+08:00")
    lab = Lifecycle(root, tmp_path / "out", cfg, (series,), family="dummy", trainer=model, predictor=model,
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
