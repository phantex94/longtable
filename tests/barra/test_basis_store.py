"""Daily persistence, full-axis neutralization and the independent L1/L2 clocks."""
import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from quant_engine.access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Reason, Refusal, Status, run_use_day
from quant_engine.eval.barra.pipeline import fixture, run_days
from quant_engine.operators.barra import (BarraRunner, FactorCache, Policy, barra_neutralize_spec, load_basis,
                                          precompute_bases, residualize)
from quant_engine.operators.barra.basis_store import BASIS, EXPOSURE, WEIGHT
from quant_engine.operators.barra.config import ROOT, load_config
from quant_engine.operators.barra.operator import ALPHA
from quant_engine.owned import NotOwned
from reference.oracles import raw_wls_residual

from .helpers import manifest, raw


@pytest.fixture
def market(tmp_path):
    cfg = replace(load_config(ROOT / "configs/barra/tiny.yaml"), work_dir=tmp_path / "inputs")
    root = fixture(cfg, cfg.variants[0])
    registry = FamilyRegistry.load(ROOT / "configs/families")
    return Catalog(root, registry), Calendar.from_json(root / "calendar.json")


class Signal(Alpha):
    def compute(self, ctx):
        series = ctx.read(ALPHA, fields=self.meta.outputs)
        ctx.emit(series)


def specs(registry, runner, width):
    columns = tuple(f"alpha_{j:03d}" for j in reversed(range(width)))
    parent = Signal(AlphaMeta(f"signal_{width}", "1", "L1", columns, (ReadDecl(ALPHA, columns),))).spec(registry)
    child = barra_neutralize_spec(registry, runner, parent)
    assert child.outputs == parent.outputs and child.alpha_offset == 0
    return parent, child


def independent(catalog, risk_day, signal_day, outputs, padding=False):
    risk = raw(catalog.root, EXPOSURE, str(risk_day)).join(
        raw(catalog.root, WEIGHT, str(risk_day)).select("instrument_id", "w"), on="instrument_id")
    signals = raw(catalog.root, ALPHA, str(signal_day)).select("instrument_id", *outputs)
    data = risk.join(signals, on="instrument_id", how="left").sort("instrument_id")
    x = data.select("x_00", "x_01", "x_02").to_numpy()
    w = data["w"].to_numpy()
    y = data.select(outputs).to_numpy()
    if padding:
        y = np.nan_to_num(y)
    expected = np.column_stack([raw_wls_residual(x, w, col).residual for col in y.T])
    return data["instrument_id"].to_numpy(), expected


def test_precompute_repeat_and_l1_bitwise_reuse(market, tmp_path, monkeypatch):
    cat, cal = market
    days = list(cal.sessions[1:4])
    kwargs = dict(path="B3", policy=Policy(), shape={"p": 3, "m": 6}, keep_arrays=True)
    inline = run_days(cat.root, tmp_path / "inline", days, **kwargs)
    assert inline.basis_builds == 3
    assert all((r.region, r.model_id, r.factor_count) == ("DEFAULT", "DEFAULT", 3)
               for r in inline.receipts.values())
    names = precompute_bases(cat, cal, cal.sessions[0], days[1], p=3)
    before = manifest(cat.root)
    assert len(names) == 3
    assert precompute_bases(cat, cal, cal.sessions[0], days[1], p=3) == names
    assert manifest(cat.root) == before
    with pytest.raises(Refusal, match="content_conflict"):
        precompute_bases(cat, cal, cal.sessions[0], days[1], p=2)
    with monkeypatch.context() as guard:
        guard.setattr(np.linalg, "svd", lambda *a, **kw: pytest.fail("unexpected refit"))
        stored = run_days(cat.root, tmp_path / "stored", days, **kwargs)
    assert stored.basis_builds == 0
    for di, name in zip(days, names):
        ref, = cat.entries(BASIS, cal.prev_td(di, 1))
        asset = load_basis(cat, ref, cal.cutoff(di))
        assert asset.basis.identity == name
        wins = inline.receipts[str(di)].source_file_days
        assert [f"{ds}:{wins[ds]['first']}:{wins[ds]['rev']}" for ds in ("barra/exposure", "barra/weight")] == [
            asset.exposure_snapshot, asset.weight_snapshot]
        a, b = (r.reports[str(di)].arrays for r in (inline, stored))
        assert a["basis"].rank == b["basis"].rank == asset.basis.rank
        for key in ("q", "sqrt_w", "g0", "weighted_x", "weighted_x_row_norm", "axis_ids"):
            assert getattr(a["basis"], key).tobytes() == getattr(b["basis"], key).tobytes()
        assert a["residual"].tobytes() == b["residual"].tobytes()
        _, expected = independent(cat, ref.file_day, ref.file_day, tuple(f"alpha_{j:03d}" for j in range(6)))
        np.testing.assert_allclose(b["residual"], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("path", ["B2", "B3"])
def test_loaded_bases_isolate_shared_factor_cache(tmp_path, path):
    cfg = replace(load_config(ROOT / "configs/barra/tiny.yaml"), work_dir=tmp_path / "inputs")
    registry = FamilyRegistry.load(ROOT / "configs/families")
    cache = FactorCache()
    identities, ranks = set(), []
    for name in ("base", "rank_deficient", "independent"):
        root = fixture(cfg, next(v for v in cfg.variants if v.name == name))
        cat, cal = Catalog(root, registry), Calendar.from_json(root / "calendar.json")
        day, di = cal.sessions[:2]
        precompute_bases(cat, cal, day, day, p=3)
        ref, = cat.entries(BASIS, day)
        basis = load_basis(cat, ref, cal.cutoff(di)).basis
        identities.add(basis.identity)
        ranks.append(basis.rank)
        y = np.arange(basis.axis_ids.size, dtype=float)[:, None]
        expected = residualize(basis, y, path=path, policy=cfg.policy)
        result = residualize(basis, y, path=path, policy=cfg.policy, cache=cache)
        assert result.counts["factor_cache_hits"] == 0
        assert result.residual.tobytes() == expected.residual.tobytes()
        again = load_basis(cat, ref, cal.cutoff(di)).basis
        replay = residualize(again, y, path=path, policy=cfg.policy, cache=cache)
        assert replay.counts["factorizations"] == 0 and replay.counts["factor_cache_hits"] == 1
        assert replay.residual.tobytes() == expected.residual.tobytes()
    assert len(identities) == 3 and ranks == [3, 2, 3]


def test_l2_same_day_bundles_share_one_prior_basis(market, tmp_path):
    cat, cal = market
    risk_day, signal_day, di = cal.sessions[1:4]
    precompute_bases(cat, cal, risk_day, signal_day, p=3)
    runner = BarraRunner()
    groups = [specs(cat.registry, runner, n) for n in (1, 3, 5, 6)]
    engine = Engine(cat, cal, Dag(tuple(s for pair in groups for s in pair)), OutputStore(tmp_path / "output"))
    receipts = run_use_day(engine, di)
    for parent, child in groups:
        rec = receipts[child.name]
        assert rec.status == Status.FRESH and rec.parents == [f"{parent.name}:{di}:FRESH"]
        assert receipts[parent.name].source_file_days == {ALPHA: {"first": str(signal_day), "last": str(signal_day), "count": 1, "rev": "r0"}}
        assert rec.source_file_days == {BASIS: {"first": str(risk_day), "last": str(risk_day), "count": 1, "rev": "r0"}}
        ids, expected = independent(cat, risk_day, signal_day, child.outputs)
        frame = engine.store.read(rec)
        np.testing.assert_array_equal(frame["instrument_id"].to_numpy(), ids)
        np.testing.assert_allclose(frame.select(child.outputs).to_numpy(), expected, atol=1e-12, rtol=0)
    assert runner.basis_builds == 0 and runner.basis_loads == 1
    assert runner.cache.hits > 0
    assert len(runner.group_reports) == len(groups)


@pytest.mark.parametrize("fault,reason", [("missing", Reason.MISSING_PARTITION), ("pending", Reason.NOT_COMMITTED),
                                          ("late", Reason.NOT_AVAILABLE_AT_CUTOFF)])
def test_l2_falls_back_without_substituting_raw_risk(market, tmp_path, fault, reason):
    cat, cal = market
    first, second, previous, di = cal.sessions[:4]
    precompute_bases(cat, cal, first, second, p=3)
    lines = manifest(cat.root)
    line = next(row for row in lines if row["dataset"] == BASIS and row["file_day"] == str(second))
    if fault == "late":
        line["available_time"] = cal.cutoff(cal.next_td(di)).isoformat()
    else:
        line["status"] = fault
    (cat.root / "partitions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    cat.refresh()
    runner = BarraRunner()
    parent, child = specs(cat.registry, runner, 3)
    eng = Engine(cat, cal, Dag((parent, child)), OutputStore(tmp_path / "store"))
    assert eng.run(child.name, second).status == Status.UNAVAILABLE
    fresh = run_use_day(eng, previous)[child.name]
    group = run_use_day(eng, di)
    carried = group[child.name]
    assert group[parent.name].status == Status.FRESH
    assert (carried.status, carried.resolved_di, carried.fallback_reason) == (Status.FALLBACK, str(previous), reason)
    assert carried.source_snapshots == fresh.source_snapshots
    assert eng.store.read(carried).drop("use_day").equals(eng.store.read(fresh).drop("use_day"))
    assert str(di) not in runner.reports


def test_padding_includes_instruments_missing_from_l1(market, tmp_path):
    cat, cal = market
    risk_day, signal_day, di = cal.sessions[:3]
    lines = manifest(cat.root)
    line = next(row for row in lines if row["dataset"] == ALPHA and row["file_day"] == str(signal_day))
    path = cat.root / line["path"]
    trimmed = pl.read_parquet(path).slice(2)
    trimmed.write_parquet(path)
    line["row_count"] = trimmed.height
    (cat.root / "partitions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    precompute_bases(cat, cal, risk_day, risk_day, p=3)
    runner = BarraRunner(policy=Policy(decomp_mode="padding"))
    parent, child = specs(cat.registry, runner, 3)
    eng = Engine(cat, cal, Dag((parent, child)), OutputStore(tmp_path / "store"))
    frame = eng.store.read(eng.run(child.name, di))
    ids, expected = independent(cat, risk_day, signal_day, child.outputs, padding=True)
    assert frame.height > trimmed.height
    np.testing.assert_array_equal(frame["instrument_id"].to_numpy(), ids)
    np.testing.assert_allclose(frame.select(child.outputs).to_numpy(), expected, atol=1e-12, rtol=0)


def test_unowned_catalog_refused(market, tmp_path):
    cat, cal = market
    root = tmp_path / "unowned"
    root.mkdir()
    (root / "partitions.jsonl").write_text("")
    with pytest.raises(NotOwned):
        precompute_bases(Catalog(root, cat.registry), cal, cal.sessions[0], cal.sessions[1], p=3)
    assert list(root.iterdir()) == [root / "partitions.jsonl"]


def test_history_replay_keeps_original_l1_contract_separate(market, tmp_path):
    from quant_engine.operators.barra.basis import LegacyPolicy

    cat, cal = market
    replay, modern = LegacyPolicy(), Policy()
    assert replay.label != modern.label
    with pytest.raises(ValueError, match="finite-only"):
        LegacyPolicy(decomp_mode="padding")
    with pytest.raises(ValueError, match="limited to L1"):
        specs(cat.registry, BarraRunner(policy=replay), 3)
    days = [cal.sessions[1]]
    shape = {"p": 3, "m": 6}
    run_days(cat.root, tmp_path / "history", days, path="B3", shape=shape, policy=replay)
    with pytest.raises(Refusal, match="binding_mismatch"):
        run_days(cat.root, tmp_path / "history", days, path="B3", shape=shape, policy=modern)


def _worker_basis(root, day):
    registry = FamilyRegistry.load(ROOT / "configs/families")
    catalog = Catalog(root, registry)
    cal = Calendar.from_json(root / "calendar.json")
    ref, = catalog.entries(BASIS, day)
    basis = load_basis(catalog, ref, cal.cutoff(cal.next_td(day, 2))).basis
    return basis.q.tobytes(), basis.rank


@pytest.mark.slow
def test_basis_is_bitwise_identical_in_separate_workers(market, dask_client):
    cat, cal = market
    first = cal.sessions[0]
    precompute_bases(cat, cal, first, first, p=3)
    expected = _worker_basis(cat.root, first)
    workers = list(dask_client.scheduler_info()["workers"])
    assert len(workers) == 2
    tasks = [dask_client.submit(_worker_basis, cat.root, first, workers=[worker], pure=False) for worker in workers]
    assert dask_client.gather(tasks) == [expected, expected]
