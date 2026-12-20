"""L2 math uses eligible parent cells while output coverage retains the committed parent rows."""
from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Status, run_use_day
from quant_engine.operators.barra import BarraRunner, Policy, barra_neutralize_spec, precompute_bases
from quant_engine.operators.barra.basis_store import EXPOSURE, WEIGHT
from quant_engine.operators.barra.config import ROOT
from quant_engine.operators.barra.operator import ALPHA, BarraAlpha
from quant_engine.owned import ensure_target
from quant_engine.utils.execution import release_engine
from reference.oracles import raw_wls_residual


class AnchoredSignal(Alpha):
    def compute(self, ctx):
        raw = ctx.read(ALPHA, fields=self.meta.outputs)
        ctx.emit(ctx.align(raw, coverage="anchor", fill_value=ctx.params["fill"]))


@pytest.fixture
def anchored_market(tmp_path):
    root = ensure_target(tmp_path / "data")
    writer = Writer(root)
    risk, signal, di = (date(2020, 1, d) for d in (2, 3, 6))
    writer.calendar([risk, signal, di])
    ids = np.arange(1, 9)
    x = np.column_stack([np.ones(8), ids])
    w = np.arange(1.0, 9.0)
    y = np.array([[1., np.nan], [2., 5.], [0., 2.], [7., 3.], [np.nan, -2.]])
    for family, day, fields in ((EXPOSURE, risk, {"x_00": x[:, 0], "x_01": x[:, 1]}),
                                (WEIGHT, risk, {"w": w}), (ALPHA, signal, {"a": y[:, 0], "b": y[:, 1]})):
        frame = pl.DataFrame({"date": day, "instrument_id": ids[:len(y)] if family == ALPHA else ids,
                              "available_time": stamp(day), **fields})
        writer.partition(family, day, frame, stamp(day))
    registry = FamilyRegistry.load(ROOT / "configs/families")
    catalog, calendar = Catalog(root, registry), Calendar.from_json(root / "calendar.json")
    precompute_bases(catalog, calendar, risk, risk, p=2)
    return catalog, calendar, di, ids, x, w, y


@pytest.mark.parametrize("mode,sample_policy,fill", [
    ("finite", "observed", True), ("nonzero", "observed", True), ("padding", "observed", True),
    ("finite", "observed", False), ("nonzero", "observed", False), ("finite", "include_filled", True),
])
def test_l2_samples_and_parent_domain(anchored_market, tmp_path, mode, sample_policy, fill):
    catalog, calendar, di, ids, x, w, y = anchored_market
    registry = catalog.registry
    anchor = [1, 2, 3, 4, 5, 6, 99999999]
    fields = ("a", "b")
    meta = AlphaMeta("parent", "1", "L1", fields, (ReadDecl(ALPHA, fields),), anchor={"ids": anchor},
                     params={"fill": {"a": 0.0, "b": 42.0} if fill else None})
    parent = AnchoredSignal(meta).spec(registry)
    runner = BarraRunner(policy=Policy(decomp_mode=mode))
    child = barra_neutralize_spec(registry, runner, parent)
    if sample_policy == "include_filled":
        meta = replace(child.operator.context, sample_policy=sample_policy)
        child = BarraAlpha(meta, runner).spec(registry)
    engine = Engine(catalog, calendar, Dag((parent, child)), OutputStore(tmp_path / "store"))
    try:
        receipts = run_use_day(engine, di)
    finally:
        release_engine(engine)
    assert receipts[parent.name].status == receipts[child.name].status == Status.FRESH
    upstream = engine.store.read(receipts[parent.name])
    assert upstream["instrument_id"].to_list() == anchor
    assert upstream["a__absent"].to_list()[-2:] == upstream["b__absent"].to_list()[-2:] == [True, True]
    assert upstream["a__filled"].sum() == upstream["b__filled"].sum() == (3 if fill else 0)
    frame = engine.store.read(receipts[child.name])
    sample = np.full((len(ids), 2), np.nan)
    sample[:len(y)] = y
    if sample_policy == "include_filled":
        sample[:6] = np.where(np.isfinite(sample[:6]), sample[:6], [0.0, 42.0])
    if mode == "padding":
        sample = np.nan_to_num(sample)
    if mode == "nonzero":
        sample[sample == 0] = np.nan
    expected = np.column_stack([raw_wls_residual(x, w, col).residual for col in sample.T])
    if mode == "nonzero":
        expected[2, 0] = 0.0  # Genuine observed zero, unlike the zero fill at id 5.
    if mode == "padding":
        assert frame["instrument_id"].to_list() == ids.tolist()
    else:
        assert frame["instrument_id"].to_list() == anchor
        for field in fields:
            assert frame[f"{field}__absent"].equals(upstream[f"{field}__absent"])
            assert frame[f"{field}__filled"].sum() == (2 if sample_policy == "include_filled" else 0)
        expected = np.vstack([expected[:6], [np.nan, np.nan]])
    np.testing.assert_allclose(frame.select(fields).to_numpy(), expected, rtol=0, atol=1e-12)
    report = runner.reports[str(di)]
    assert (report.alpha_rows, report.alpha_outside_axis) == (len(anchor), 1)
    assert [col["n_valid"] for col in report.columns] == np.isfinite(sample).sum(axis=0).tolist()
    assert report.counts["excluded"] == (~np.isfinite(sample)).sum()
    assert report.counts["padded"] == (8 if mode == "padding" else 0)
