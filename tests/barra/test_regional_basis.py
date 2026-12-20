"""Regional L1 and L2 use the same ordered design and preserve the origin on fallback."""
import json
from dataclasses import replace

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from quant_engine.api import (Calendar, Catalog, Dag, Engine, OutputStore, Refusal, Status, frames_identical,
                              load_region, region_store_root, run_use_day)
from quant_engine.eval.barra.pipeline import run_days
from quant_engine.operators.barra import (BarraRunner, FactorCache, barra_neutralize_spec, barra_spec, load_basis,
                                          precompute_bases)
from quant_engine.operators.barra.operator import ALPHA
from quant_engine.owned import ensure_target
from quant_engine.utils.config import ROOT
from quant_engine.utils.execution import release_engine
from reference.oracles import raw_wls_residual
from tests.access.helpers import DAYS

COLUMNS = ("alpha_000", "alpha_001")
TEMPLATE = AlphaMeta("signal", "1", "L1", COLUMNS, (ReadDecl(ALPHA, COLUMNS),))


class Signal(Alpha):
    def compute(self, ctx):
        ctx.emit(ctx.read(ALPHA, fields=self.meta.outputs))


def market(root, spec, *, columns=None):
    writer = Writer(ensure_target(root))
    writer.calendar(DAYS)
    model = spec.barra
    rng = np.random.default_rng(42)
    n = 96
    x = rng.normal(size=(n, model.factor_count))
    w = rng.uniform(0.5, 1.5, n)
    y = rng.normal(size=(n, 2))
    y[0] = [0, np.nan]
    names = columns or model.factors

    def write(name, day, values):
        frame = pl.DataFrame({"date": [day] * n, "instrument_id": np.arange(n),
                              "available_time": [stamp(day)] * n, **values})
        writer.partition(name, day, frame, stamp(day))

    write(model.exposure_family, DAYS[0], {c: x[:, j % x.shape[1]] for j, c in enumerate(names)})
    write(model.weight_family, DAYS[0], {"w": w})
    for i, day in enumerate(DAYS[:-1]):
        write(ALPHA, day, dict(zip(COLUMNS, (y + i).T)))
    registry = FamilyRegistry.load(ROOT / "configs/families")
    return Catalog(root, registry, snapshot="market"), Calendar.from_json(root / spec.calendar), x, w, y


def run_l1(cat, cal, spec, base):
    runner = BarraRunner(region=spec.region)
    alpha = barra_spec(cat.registry, runner, m=len(COLUMNS))
    assert alpha.sources[0].columns == spec.barra.factors
    store = OutputStore(region_store_root(base, spec.region))
    engine = Engine(cat, cal, Dag((alpha,)), store, region=spec.region)
    try:
        engine.prepare_block([DAYS[1]])
        receipt = run_use_day(engine, DAYS[1])[alpha.name]
        return runner, receipt, store.read(receipt) if receipt.path else None
    finally:
        release_engine(engine)


def check_trace(item, spec):
    for key, value in spec.trace.items():
        assert getattr(item, key) == value


@pytest.mark.parametrize("region", ["JP", "TW", "CN"])
def test_regional_l1_l2_and_carried_bundle(tmp_path, capfd, region):
    spec = load_region(region)
    cat, cal, x, w, y = market(tmp_path / "inputs", spec)
    risk_day, signal_day, di, missing = DAYS
    inline, first, baseline = run_l1(cat, cal, spec, tmp_path / "inline")
    assert first.status == Status.FRESH and inline.basis_builds == 1
    check_trace(first, spec)
    report = inline.reports[str(signal_day)]
    check_trace(report, spec)
    for key, value in spec.trace.items():
        assert f"{key}={value}" in report.basis_identity
    identity, = precompute_bases(cat, cal, risk_day, risk_day, region=region)
    assert precompute_bases(cat, cal, risk_day, risk_day, region_spec=spec) == [identity]
    cached, second, frame = run_l1(cat, cal, spec, tmp_path / "cached")
    assert cached.basis_builds == 0 and cached.basis_loads == 1
    assert cached.reports[str(signal_day)].basis_identity == identity
    assert frames_identical(baseline, frame)
    for name, column in zip(COLUMNS, y.T):
        np.testing.assert_allclose(frame[name], raw_wls_residual(x, w, column).residual, atol=1e-12, rtol=0)

    runner = BarraRunner(region_spec=spec)
    parent = Signal(TEMPLATE.bind_region(region)).spec(cat.registry)
    child = barra_neutralize_spec(cat.registry, runner, parent)
    dag = Dag((parent, child))
    store = OutputStore(region_store_root(tmp_path / "store", region))
    eng = Engine(cat, cal, dag, store, region=region)
    try:
        unavailable = eng.run(child.name, signal_day)
        check_trace(unavailable, spec)
        assert unavailable.status == Status.UNAVAILABLE
        fresh = run_use_day(eng, di)
        check_trace(fresh[parent.name], spec)
        check_trace(fresh[child.name], spec)
        assert fresh[parent.name].source_file_days == {ALPHA: {"first": str(signal_day), "last": str(signal_day), "count": 1, "rev": "r0"}}
        assert fresh[child.name].source_file_days == {spec.barra.basis_family: {"first": str(risk_day), "last": str(risk_day), "count": 1, "rev": "r0"}}
        check_trace(runner.reports[str(di)], spec)
        assert runner.reports[str(di)].basis_identity == identity
        actual = store.read(fresh[child.name])
        for name, column in zip(COLUMNS, (y + 1).T):
            np.testing.assert_allclose(actual[name], raw_wls_residual(x, w, column).residual, atol=1e-12, rtol=0)
        carried = run_use_day(eng, missing)[child.name]
        check_trace(carried, spec)
        assert carried.status == Status.FALLBACK and carried.resolved_di == str(di)
        assert frames_identical(store.read(carried).drop("use_day"), actual.drop("use_day"))
    finally:
        release_engine(eng)
    audit = store.root / "fallback.jsonl"
    event = json.loads(audit.read_text())
    warning = capfd.readouterr().err
    assert event["commit_seq"] == carried.commit_seq
    assert event["source_file_days"] == {spec.barra.basis_family: {"first": str(risk_day), "last": str(risk_day), "count": 1, "rev": "r0"}}
    assert event["trigger"]["sources"][0]["failed_file_day"] == str(signal_day)
    carried_spec = store.spec(carried.output_group, carried.spec_rev)
    for key, value in spec.trace.items():
        assert event[key] == carried_spec[key] == value
        assert f"{key}={value}" in warning and f"{key}={value}" in identity
    replay = Engine(cat, cal, dag, OutputStore(store.root), region=region)
    try:
        assert replay.run(child.name, missing) == carried and not replay.kernel_runs
        assert "FALLBACK reuse count=1" in capfd.readouterr().err
        assert json.loads(audit.read_text()) == event
    finally:
        release_engine(replay)


@pytest.mark.parametrize("fault", ["extra", "removed", "renamed", "reordered"])
def test_exposure_schema_is_strict_before_projection(tmp_path, fault):
    spec = load_region("JP")
    names = list(spec.barra.factors)
    if fault == "extra":
        names.append("foreign")
    elif fault == "removed":
        names.pop()
    elif fault == "renamed":
        names[-1] = "foreign"
    else:
        names.reverse()
    cat, cal, *_ = market(tmp_path / "inputs", spec, columns=names)
    with pytest.raises(Refusal, match="factor_columns"):
        precompute_bases(cat, cal, DAYS[0], DAYS[0], region_spec=spec)
    assert not cat.entries(spec.barra.basis_family, DAYS[0])
    runner, receipt, frame = run_l1(cat, cal, spec, tmp_path / "inline")
    assert receipt.status == Status.QUARANTINED and frame is None and not runner.basis_builds
    check_trace(receipt, spec)


@pytest.mark.parametrize("fault", ["model_id", "region", "factor_count", "factor_names", "column"])
def test_committed_basis_rejects_foreign_contract_or_design(tmp_path, fault):
    spec = load_region("TW")
    cat, cal, *_ = market(tmp_path / "inputs", spec)
    precompute_bases(cat, cal, DAYS[0], DAYS[0], region_spec=spec)
    ref, = cat.entries(spec.barra.basis_family, DAYS[0])
    cutoff = cal.cutoff(DAYS[2])
    with pytest.raises(Refusal, match="basis_family"):
        load_basis(cat, ref, cutoff, region="JP")
    path = cat.path(ref)
    table = pq.ParquetFile(path).read()
    audit = json.loads(table.schema.metadata[b"barra"])
    if fault == "column":
        names = table.column_names
        names[-1] = "weighted_x_foreign"
        table = table.rename_columns(names)
    else:
        audit[fault] = {"model_id": "BARRA_JPE4", "region": "JP", "factor_count": 63,
                        "factor_names": list(reversed(spec.barra.factors))}[fault]
    pq.write_table(table.replace_schema_metadata({"barra": json.dumps(audit)}), path)
    cat.refresh()
    with pytest.raises(Refusal, match="mismatch"):
        load_basis(cat, ref, cutoff, region_spec=spec)


def test_binding_refuses_different_model_with_same_region(tmp_path):
    spec = load_region("CN")
    cat, cal, *_ = market(tmp_path / "inputs", spec)
    runner = BarraRunner(region_spec=spec)
    with pytest.raises(Refusal, match="factor_count"):
        barra_spec(cat.registry, runner, m=1, p=61)
    alpha = barra_spec(cat.registry, runner, m=1)
    other = replace(alpha, barra=replace(spec.barra, model_id="OTHER"))
    store = OutputStore(region_store_root(tmp_path / "store", "CN"))
    with pytest.raises(Refusal, match="model binding"):
        Engine(cat, cal, Dag((other,)), store, region="CN")


def test_batched_runs_keep_routes_and_shared_factor_cache_separate(tmp_path):
    cache = FactorCache()
    identities = set()
    for region in ("JP", "TW", "CN"):
        spec = load_region(region)
        cat, *_ = market(tmp_path / region / "market", spec)
        root = region_store_root(tmp_path / "store", region)
        result = run_days(cat.root, root, DAYS[1:3], path="B3", policy=None, shape={"m": len(COLUMNS)},
                          cache=cache, region=region)
        route, = OutputStore(root).receipts("barra_route")
        check_trace(route, spec)
        assert all(route.diagnostics[k] == v for k, v in spec.trace.items())
        for rec in result.receipts.values():
            check_trace(rec, spec)
        assert result.receipts[str(DAYS[2])].status == Status.FALLBACK
        identities.add(route.diagnostics["basis_identity"])
    assert len(identities) == 3 and cache.builds >= 3 and cache.hits == 0


def test_family_factor_contract_checked_before_stage_zero_or_l1(tmp_path):
    spec = load_region("JP")
    cat, cal, *_ = market(tmp_path / "inputs", spec)
    name = spec.barra.exposure_family
    cat.registry.families[name] = replace(cat.registry[name], fields={"wrong": "float64"})
    with pytest.raises(Refusal, match="family factor columns"):
        precompute_bases(cat, cal, DAYS[0], DAYS[0], region_spec=spec)
    with pytest.raises(Refusal, match="family factor columns"):
        barra_spec(cat.registry, BarraRunner(region="JP"), m=1)
    assert not cat.read_log


@pytest.mark.slow
def test_workers_publish_the_same_alpha_and_snapshot_in_separate_regions(tmp_path, dask_client):
    base = tmp_path / "store"
    workers = list(dask_client.scheduler_info()["workers"])
    tasks = []
    for code, worker in zip(("JP", "TW"), workers, strict=True):
        cat, cal, *_ = market(tmp_path / code / "market", load_region(code))
        precompute_bases(cat, cal, DAYS[0], DAYS[0], region=code)
        tasks.append(dask_client.submit(run_days, cat.root, region_store_root(base, code), DAYS[1:3],
                                        path="B3", policy=None, shape={"m": 2}, region=code,
                                        workers=[worker], pure=False))
    jp, tw = dask_client.gather(tasks)
    assert jp.receipts[str(DAYS[1])].key != tw.receipts[str(DAYS[1])].key
    assert ":JP:" in jp.receipts[str(DAYS[1])].key and ":TW:" in tw.receipts[str(DAYS[1])].key
    assert not (jp.store / ".writer.lock").samefile(tw.store / ".writer.lock")
    for code, result in (("JP", jp), ("TW", tw)):
        assert result.basis_builds == 0
        first, fallback = OutputStore(result.store).receipts("alpha")
        assert (first.commit_seq, fallback.commit_seq) == (1, 2)
        assert first.region == fallback.region == code
        assert json.loads((result.store / "fallback.jsonl").read_text())["region"] == code
