"""Barra route reuse, historical exports and isolated matrix decompositions."""
import json
import shutil
from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest

from quant_engine.api import (Dag, Engine, OutputStore, Refusal, RegionSpec, Status, load_region, project_panel,
                              region_store_root, run_use_day)
from quant_engine.eval.barra import pipeline
from quant_engine.operators.barra import BarraRunner, Policy, barra_neutralize_spec, precompute_bases
from quant_engine.operators.barra.basis import LegacyPolicy
from quant_engine.operators.barra.basis_store import risk_model
from quant_engine.operators.barra.config import ROOT, load_config
from quant_engine.owned import ensure_target
from quant_engine.utils.comparison import compare_stores
from quant_engine.utils.execution import release_engine
from tests.access.helpers import DAYS

from .test_regional_basis import TEMPLATE, Signal, market


@pytest.fixture
def tiny(tmp_path):
    cfg = load_config(ROOT / "configs/barra/tiny.yaml")
    run = replace(cfg.run, store=tmp_path / "out", dump=tmp_path / "dump.parquet")
    cfg = replace(cfg, run=run, days=2, work_dir=tmp_path / "work")
    fx = pipeline.fixture(cfg, cfg.variants[0])
    return cfg, fx, pipeline.use_days(fx)


@pytest.mark.parametrize("first,second", [("B2", "B3"), ("B3", "B2")])
def test_resumed_raw_residuals_keep_the_original_execution_routes(tiny, first, second):
    cfg, fx, days = tiny
    kwargs = dict(policy=cfg.policy, shape=cfg.shape)
    initial = pipeline.run_days(fx, cfg.run.store, days[:1], path=first, **kwargs)
    resumed = pipeline.run_days(fx, cfg.run.store, days, path=second, block_days=1, **kwargs)
    assert resumed.kernel_runs == 1
    assert resumed.receipts[str(days[0])] == initial.receipts[str(days[0])]
    for day, path, run in zip(days, (first, second), (initial, resumed)):
        rec = run.receipts[str(day)]
        assert rec.operator_version == "barra_residual@1"
        assert "path" not in rec.diagnostics["binding"]["params"]
        assert run.reports[str(day)].path == path
        export = pipeline.dump(replace(cfg, run=replace(cfg.run, path=path)))
        assert pl.read_parquet(export["receipts_file"])["use_day"].to_list() == [str(day)]


def test_quarantined_inputs_do_not_claim_an_unexecuted_route(tiny):
    cfg, *_ = tiny
    cfg = replace(cfg, days=6, run=replace(cfg.run, variant="invalid", path="B3"))
    summary = pipeline.residualize(cfg)
    assert summary["status_counts"]["QUARANTINED"] > 0
    assert pipeline.dump(cfg)["receipts"] == cfg.days
    with pytest.raises(ValueError, match="no committed receipts"):
        pipeline.dump(replace(cfg, run=replace(cfg.run, path="B2")))


@pytest.mark.parametrize("policy", [Policy(), LegacyPolicy()])
def test_legacy_route_suffix_replays_without_writing(tiny, tmp_path, policy):
    cfg, fx, days = tiny
    kwargs = dict(policy=policy, shape=cfg.shape)
    original = pipeline.run_days(fx, cfg.run.store, days[:1], path="B3", **kwargs)
    rec = original.receipts[str(days[0])]
    raw = asdict(rec)
    raw.pop("spec_ref")
    raw.pop("decomp_mode")
    raw["operator_version"] = "barra_residual@1-B3"
    legacy = ensure_target(tmp_path / "legacy")
    (legacy / rec.path).parent.mkdir(parents=True)
    shutil.copyfile(cfg.run.store / rec.path, legacy / rec.path)
    line = json.dumps(raw) + "\n"
    (legacy / "receipts.jsonl").write_text(line)

    replay = pipeline.run_days(fx, legacy, days[:1], path="B2", **kwargs)
    assert not replay.kernel_runs
    assert compare_stores(legacy, cfg.run.store)["bitwise_equal"]
    store = OutputStore(legacy)
    retry = store.stage(replace(rec, path=None, commit_seq=0), OutputStore(cfg.run.store).read(rec))
    assert store.commit(retry) == replay.receipts[str(days[0])]
    with pytest.raises(Refusal, match="content_conflict"):
        pipeline.run_days(fx, legacy, days[:1], path="B2", policy=replace(policy, rcond=1e-10), shape=cfg.shape)
    assert (legacy / "receipts.jsonl").read_text() == line
    if not isinstance(policy, LegacyPolicy):
        export = pipeline.dump(replace(cfg, run=replace(cfg.run, store=legacy, path="B3")))
        assert export["operator_version"] == raw["operator_version"] and export["receipts"] == 1


def _bundle(cat, cal, parent, root, path, policy):
    runner = BarraRunner(region=parent.region, path=path, policy=policy)
    child = barra_neutralize_spec(cat.registry, runner, parent)
    engine = Engine(cat, cal, Dag((parent, child)), OutputStore(root), region=parent.region)
    try:
        fresh, carry = [run_use_day(engine, day)[child.name] for day in DAYS[2:]]
        assert (fresh.status, carry.status) == (Status.FRESH, Status.FALLBACK)
        assert fresh.alpha_id == carry.alpha_id == child.alpha_id
        assert fresh.spec_ref == carry.spec_ref
        return fresh, carry, runner
    finally:
        release_engine(engine)


def test_regional_dictionary_keeps_per_column_barra_lineage(tmp_path):
    region = load_region("JP")
    cat, cal, *_ = market(tmp_path / "inputs", region)
    precompute_bases(cat, cal, DAYS[0], DAYS[0], region="JP")
    root = region_store_root(tmp_path / "store", "JP")
    columns = tuple(replace(c, tags={"signal_style": [style]})
                    for c, style in zip(TEMPLATE.columns, ("value", "momentum")))
    parent = Signal(replace(TEMPLATE, columns=columns, region="JP")).spec(cat.registry)
    for mode in ("finite", "padding"):
        child, carried, _ = _bundle(cat, cal, parent, root, "B3", Policy(decomp_mode=mode))
        data = json.loads((root / "alpha_dictionary.json").read_text())
        group = data["groups"][child.alpha_id]
        assert group["region"] == "JP" and group["last_day"] == carried.use_day
        for column in columns:
            field = data["fields"][f"{child.alpha_id}.{column.name}"]
            assert field["parents"] == [f"{parent.alpha_id}.{column.name}"]
            assert field["effective_tags"] == column.tags
            assert group["columns"][column.name]["has_marks"] == (mode == "finite")
    assert len(data["groups"]) == 3 and len(data["field_lineage"]) == 4


def test_decomposition_modes_and_regional_markets_share_one_store(tmp_path):
    identities = set()
    for region in ("DEFAULT", "JP", "TW", "CN"):
        spec = RegionSpec(region, "Asia/Taipei", risk_model(None, 3)) if region == "DEFAULT" else load_region(region)
        cat, cal, *_ = market(tmp_path / "inputs" / region, spec)
        precompute_bases(cat, cal, DAYS[0], DAYS[0], region=region, p=spec.barra.factor_count)
        root = region_store_root(tmp_path / "store", region)
        parent = Signal(TEMPLATE.bind_region(region)).spec(cat.registry)
        outputs = {}
        for mode in ("finite", "nonzero", "padding"):
            fresh, carry, runner = _bundle(cat, cal, parent, root, "B2", Policy(decomp_mode=mode))
            assert fresh.alpha_id == f"{region}/signal_neutral@1:{mode}"
            assert fresh.decomp_mode == mode and runner.reports[fresh.use_day].path == "B2"
            identities.add(fresh.alpha_id)
            outputs[mode] = fresh, carry

        store = OutputStore(root)
        assert len(store.receipts("alpha")) == 8  # one shared parent and three modes over two days
        audit = (root / "fallback.jsonl").read_bytes()
        assert len(audit.splitlines()) == 3
        assert {json.loads(line)["alpha_id"] for line in audit.splitlines()} == {
            carry.alpha_id for _, carry in outputs.values()
        }
        with pytest.raises(Refusal, match="decomp_mode"):
            store.receipt("signal_neutral", str(DAYS[2]), cat.snapshot)
        with pytest.raises(Refusal, match="decomp_mode"):
            project_panel(store, "signal_neutral", [DAYS[2]], [0, 1])
        for mode, expected in outputs.items():
            fresh, carry, runner = _bundle(cat, cal, parent, root, "B3", Policy(decomp_mode=mode))
            assert not runner.reports and (fresh, carry) == expected
            assert store.receipt(fresh.output_group, fresh.use_day, cat.snapshot, decomp_mode=mode) == fresh
            values = project_panel(store, fresh.output_group, [DAYS[2]], [0, 1], decomp_mode=mode)
            np.testing.assert_equal(values[0], store.read(fresh).select(parent.outputs).head(2).to_numpy())
        with pytest.raises(Refusal, match="content_conflict"):
            _bundle(cat, cal, parent, root, "B3", Policy(decomp_mode="nonzero", zero_output="nan"))
        assert (root / "fallback.jsonl").read_bytes() == audit
    assert len(identities) == 12
