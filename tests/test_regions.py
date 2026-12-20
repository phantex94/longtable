"""One declared market per alpha, model, store and decision clock."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from quant_engine import cli
from quant_engine.access import (Alpha, AlphaMeta, DataAccess, FamilyRegistry, FamilySpec, ReadDecl,
                                 load_alpha, parse_family, parse_meta)
from quant_engine.api import (Calendar, Catalog, Dag, DatasetRegistry, Engine, OutputStore, Refusal, Status,
                              load_region, load_regions, open_context, region_store_root)
from quant_engine.eval.alpha_check import load_config
from quant_engine.operators.barra import BarraRunner, barra_neutralize_spec, barra_spec
from quant_engine.utils.config import ROOT, ConfigError, parse_region
from quant_engine.utils.execution import release_engine
from tests.access.helpers import EXAMPLE, S5_DAYS, s5_fixture
from tests.fixtures import edit_line

REGIONS = {"JP": ("BARRA_JPE4", 63, "Asia/Tokyo"), "TW": ("BARRA_TWE", 61, "Asia/Taipei"),
           "CN": ("BARRA_CNE", 47, "Asia/Shanghai")}
CHECK = ROOT / "configs/alpha/check_tiny.yaml"


def test_shipped_registry_and_read_only_guide(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    registry = FamilyRegistry.load(ROOT / "configs/families")
    specs = load_regions()
    assert specs.keys() == REGIONS.keys()
    assert cli.main(["guide", "regions"]) == 0
    index = json.loads(capsys.readouterr().out)
    assert index["topic"] == "regions" and index["count"] == 3 and "run_record" not in index
    rows = {r["region"]: r for r in index["regions"]}
    for code, (model_id, p, zone) in REGIONS.items():
        market = specs[code]
        assert market == load_region(ROOT / rows[code]["config"])
        b = market.barra
        assert (b.model_id, b.factor_count, market.timezone) == (model_id, p, zone)
        assert len(b.factors) == len(set(b.factors)) == p
        assert not any(c.startswith("x_") for c in b.factors)
        assert (b.decomp_mode, b.bundle_mask) == ("finite", "per_column")
        assert all(rows[code][k] == v for k, v in market.trace.items())
        assert all(registry[name].region == code for name in (b.exposure_family, b.weight_family, b.basis_family))
    assert cli.main(["guide", "configs"]) == 0
    configs = json.loads(capsys.readouterr().out)
    assert set(configs["by_command"]["regions"]) == {row["config"] for row in rows.values()}
    assert configs["total_files"] == len(list(ROOT.glob("configs/*/*.yaml")))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("key,bad", [
    ("region", "DEFAULT"), ("region", "../JP"), ("timezone", "Asia/Missing"), ("cutoff_time", "25:00"),
    ("calendar", "/external"), ("symbol_master", "../master"), ("unexpected", 1),
    ("barra.model_id", ""), ("barra.factor_count", True), ("barra.factor_count", 2),
    ("barra.factors", ["a"] * 63), ("barra.factors", [""] + [f"f{i}" for i in range(62)]),
    ("barra.decomp_mode", "padded"), ("barra.bundle_mask", "any"), ("barra.weights", "ignored"),
    ("barra.exposure_family", "barra/JP/basis"), ("barra.basis_family", "../basis"),
])
def test_invalid_region_refused(key, bad):
    raw = yaml.safe_load((ROOT / "configs/regions/JP.yaml").read_text())
    if "." in key:
        raw["barra"][key.split(".")[1]] = bad
    else:
        raw[key] = bad
    with pytest.raises(ConfigError, match="invalid.yaml"):
        parse_region(raw, "invalid.yaml")


def test_one_to_one_registry_and_policy(tmp_path):
    raw = yaml.safe_load((ROOT / "configs/regions/JP.yaml").read_text())
    raw["barra"].update(decomp_mode="nonzero", bundle_mask="common_intersection")
    spec = parse_region(raw)
    runner = BarraRunner(region_spec=spec)
    assert (runner.policy.decomp_mode, runner.policy.bundle_mask) == ("nonzero", "common_intersection")
    with pytest.raises(ConfigError, match="conflicts"):
        BarraRunner(region_spec=spec, region="TW")
    with pytest.raises(ConfigError, match="factor_count"):
        BarraRunner(region_spec=replace(spec, barra=replace(spec.barra, factor_count=1)))
    with pytest.raises(ConfigError, match="region"):
        BarraRunner(region_spec=replace(spec, region=".."))
    (tmp_path / "TW.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="file name"):
        load_regions(tmp_path)
    (tmp_path / "JP.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "TW.yaml").write_text(yaml.safe_dump(dict(raw, region="TW")))
    with pytest.raises(ConfigError, match="model_id"):
        load_regions(tmp_path)


def test_dag_parent_family_and_model_guards():
    families = FamilyRegistry.load(ROOT / "configs/families")
    model = load_region("JP").barra
    meta = AlphaMeta("raw", "1", "L1", ("out",), (ReadDecl(model.weight_family, ("w",)),))
    for region in ("DEFAULT", "TW"):
        with pytest.raises(Refusal, match="family_region"):
            Alpha(meta.bind_region(region)).spec(families)
    parent = Alpha(meta.bind_region("JP")).spec(families)
    assert meta.region == "DEFAULT"
    with pytest.raises(Refusal, match="parent_region"):
        barra_neutralize_spec(families, BarraRunner(region="CN"), parent)
    child = Alpha(AlphaMeta("child", "1", "L2", ("out",), (ReadDecl(parent.name, ("out",), kind="alpha"),),
                            region="TW")).spec()
    with pytest.raises(Refusal, match="parent_region"):
        Dag((parent, child))
    wrong = replace(families[model.exposure_family], region="TW")
    foreign = FamilyRegistry({**families.families, model.exposure_family: wrong})
    with pytest.raises(Refusal, match="family_region"):
        barra_spec(foreign, BarraRunner(region="JP"), m=1)
    assert isinstance(families[model.weight_family], FamilySpec)
    with pytest.raises(ConfigError, match="region"):
        parse_family("x", {"di_index": "d", "ii_index": "i", "di_shift_back_days": 0, "region": None})


def test_one_engine_and_writer_per_market(tmp_path):
    root = s5_fixture(tmp_path / "fixture")
    registry = FamilyRegistry.load(root / "families")
    catalog = Catalog(root, registry)
    cal = Calendar.from_json(root / "calendar.json")
    template = parse_meta(json.loads(EXAMPLE.read_text()))
    specs = [load_alpha(EXAMPLE, region=code).spec(registry) for code in REGIONS]
    base = tmp_path / "store"
    assert region_store_root(base) == base / "alpha"
    assert OutputStore(region_store_root(tmp_path / "B3")).region == "DEFAULT"
    assert template.region == "DEFAULT"
    with pytest.raises(Refusal, match="alpha_region"):
        template.bind_region("JP").bind_region("TW")
    with pytest.raises(ConfigError, match="region"):
        region_store_root(base, "../JP")
    for alpha in specs:
        code = alpha.region
        store = OutputStore(region_store_root(base, code))
        assert store.root == base / code / "alpha"
        eng = Engine(catalog, cal, Dag((alpha,)), store, region=code)
        try:
            rec = eng.run(alpha.name, S5_DAYS[-1])
            assert rec.region == code and rec.commit_seq == 1 and rec.model_id == REGIONS[code][0]
            assert store.read(rec)["alpha_001"].to_list() == [10, 22, 33, 4, 50]
            assert (store.root / ".writer.lock").is_file()
            assert [r.region for r in OutputStore(store.root).receipts()] == [code]
        finally:
            release_engine(eng)
    jp, tw, _ = specs
    writer = OutputStore(region_store_root(base, "JP"))
    foreign = OutputStore(region_store_root(base, "TW")).receipts()[0]
    with pytest.raises(Refusal, match="store_region"):
        writer.read(foreign)
    with pytest.raises(Refusal, match="store_region"):
        writer.stage(foreign, None)
    alias = tmp_path / "other" / "store"
    alias.mkdir(parents=True)
    (alias / "JP").symlink_to(base / "TW", target_is_directory=True)
    with pytest.raises(Refusal, match="physical_region"):
        OutputStore(region_store_root(alias, "JP"))
    with pytest.raises(Refusal, match="engine_region"):
        Engine(catalog, cal, Dag((jp, replace(tw, name="other"))), writer, region="JP")
    with pytest.raises(Refusal, match="engine_region"):
        Engine(catalog, cal, Dag((jp,)), writer)
    with pytest.raises(Refusal, match="expected_region"):
        Engine(catalog, cal, Dag((tw,)), writer, region="TW")
    with pytest.raises(Refusal, match="expected_region"):
        Engine(catalog, cal, Dag((jp,)), OutputStore(base / "alpha"), region="JP")
    with pytest.raises(Refusal, match="store_region"):
        Engine(catalog, cal, Dag((load_alpha(EXAMPLE).spec(registry),)), writer)
    rebound = FamilyRegistry({**registry.families, "example/a": replace(registry["example/a"], region="TW")})
    with pytest.raises(Refusal, match="family_region"):
        Engine(Catalog(root, rebound), cal, Dag((jp,)), writer, region="JP")
    with pytest.raises(Refusal, match="FamilyRegistry"):
        Engine(Catalog(root, DatasetRegistry({})), cal, Dag((jp,)), writer, region="JP")
    other = DataAccess(catalog, cal, region_spec=load_region("TW"))
    with pytest.raises(Refusal, match="market or catalog"):
        Engine(catalog, cal, Dag((jp,)), writer, region="JP", access=other)


def test_decision_clock_gates_the_same_manifest_independently(tmp_path):
    root = s5_fixture(tmp_path / "fixture")
    _, raw, day = S5_DAYS
    edit_line(root, "example/a", raw, available_time=f"{day}T08:00:00+08:00")
    registry = FamilyRegistry.load(root / "families")
    catalog = Catalog(root, registry)
    cal = Calendar.from_json(root / "calendar.json")
    for code, status in (("JP", Status.UNAVAILABLE), ("TW", Status.FRESH)):
        alpha = load_alpha(EXAMPLE, region=code).spec(registry)
        store = OutputStore(region_store_root(tmp_path / "store", code))
        engine = Engine(catalog, cal, Dag((alpha,)), store, region=code)
        try:
            assert engine.run(alpha.name, day).status == status
        finally:
            release_engine(engine)


def test_default_store_can_replay_receipts_without_trace_fields(tmp_path):
    root = s5_fixture(tmp_path / "fixture")
    registry = FamilyRegistry.load(root / "families")
    catalog = Catalog(root, registry)
    cal = Calendar.from_json(root / "calendar.json")
    spec = load_alpha(EXAMPLE).spec(registry)
    dag = Dag((spec,))
    store = OutputStore(region_store_root(tmp_path / "store"))
    engine = Engine(catalog, cal, dag, store)
    try:
        rec = engine.run(spec.name, S5_DAYS[-1])
    finally:
        release_engine(engine)
    raw = json.loads(store.log.read_text())
    for key in ("region", "model_id", "factor_count"):
        raw.pop(key)
    store.log.write_text(json.dumps(raw) + "\n")
    replay = Engine(catalog, cal, dag, OutputStore(store.root))
    try:
        assert replay.run(spec.name, S5_DAYS[-1]) == rec and not replay.kernel_runs
    finally:
        release_engine(replay)


def test_interactive_parent_and_replay_check_the_committed_market(tmp_path):
    root = s5_fixture(tmp_path / "fixture")
    registry = FamilyRegistry.load(root / "families")
    day = S5_DAYS[-1]
    spec = load_region("JP")
    signal = load_alpha(EXAMPLE, region="JP")
    parent = signal.spec(registry)
    child = Alpha(AlphaMeta("child", "1", "L2", parent.outputs, (ReadDecl(parent.name, parent.outputs, kind="alpha"),),
                            region="JP"))
    store = OutputStore(region_store_root(tmp_path / "store", "JP"))
    catalog = Catalog(root, registry)
    cal = Calendar.from_json(root / "calendar.json")
    engine = Engine(catalog, cal, Dag((parent,)), store, region_spec=spec)
    try:
        rec = engine.run(parent.name, day)
    finally:
        release_engine(engine)
    cfg = dict(fixture=root, region="JP", store=store.root)
    for target in (EXAMPLE, child):
        with open_context(cfg, target, day) as ctx:
            assert ctx.cutoff.isoformat() == rec.cutoff and rec.cutoff.endswith("+09:00")
    committed = json.loads(store.log.read_text())
    store.log.write_text(json.dumps(dict(committed, model_id="BARRA_TWE")) + "\n")
    with pytest.raises(Refusal, match="region binding"):
        open_context(cfg, child, day)
    replay = Engine(catalog, cal, Dag((parent,)), OutputStore(store.root), region="JP")
    try:
        with pytest.raises(Refusal, match="region binding"):
            replay.run(parent.name, day)
    finally:
        release_engine(replay)


def test_check_binds_one_template_and_measures_finite_cells(tmp_path, capsys):
    template = yaml.safe_load(CHECK.read_text())
    configs = []
    for code in REGIONS:
        work = tmp_path / code
        path = tmp_path / f"{code}.yaml"
        path.write_text(yaml.safe_dump(dict(template, region=code, work_dir=str(work))))
        args = ["alpha", "check", "-c", str(path)]
        assert cli.main(args + ["--dry-run"]) == 0 and not work.exists()
        assert json.loads(capsys.readouterr().out)["valid"]
        cfg = load_config(path)
        assert cfg.alpha.region == code
        configs.append(cfg)
        assert cli.main(args) == 0
        text = capsys.readouterr().out
        assert f"region={code}" in text and "active%" in text
        summary = json.loads(text)
        report = json.loads((work / "alpha_check.json").read_text())
        assert all(summary[k] == report[k] == v for k, v in cfg.region_spec.trace.items())
        assert all(row["cutoff"].endswith("+09:00" if code == "JP" else "+08:00") for row in report["pit"])
        assert all(check["bitwise_equal"] for check in report["equivalence"].values())
        store = OutputStore(Path(report["stores"]["full"]))
        frames = [store.read(r) for r in store.receipts("alpha")]
        for name, data in report["columns"].items():
            assert all(data[k] == v for k, v in summary["columns"][name].items())
            x = np.concatenate([frame[name].to_numpy() for frame in frames])
            valid = x[np.isfinite(x)]
            assert data["finite"] == len(valid) == data["zero"] + data["active"]
            assert data["active"] == np.count_nonzero(valid)
            for k in ("active", "zero", "finite"):
                assert data[k + "_pct"] == pytest.approx(100 * data[k] / x.size)
        assert report["columns"]["sig_00"]["zero"] > 0
    assert len({type(c.alpha) for c in configs}) == 1
    assert "region" not in template["alpha"]["meta"]


def test_check_dry_run_refuses_model_parent_and_family_mismatches(tmp_path, capsys):
    fixture = s5_fixture(tmp_path / "market")
    work = tmp_path / "work"
    path = tmp_path / "check.yaml"
    args = ["alpha", "check", "-c", str(path), "--dry-run"]
    cfg = dict(case="alpha_check", region="JP", alpha=str(EXAMPLE), fixture=str(fixture),
               work_dir=str(work), start=str(S5_DAYS[-1]), end=str(S5_DAYS[-1]))
    target = yaml.safe_load(CHECK.read_text())["alpha"]
    target["meta"]["region"] = "TW"
    target["meta"].update(level="L2", reads=[{"alpha": "example_union_sum", "fields": ["alpha_001"]}])
    family = fixture / "families/example/a.json"
    family.write_text(json.dumps(dict(json.loads(family.read_text()), region="TW")))
    for raw in (cfg, dict(cfg, region="UNKNOWN"), dict(cfg, alpha=target, upstream=[str(EXAMPLE)])):
        path.write_text(yaml.safe_dump(raw))
        assert cli.main(args) == 2 and not work.exists()
        assert "region" in json.loads(capsys.readouterr().err)["error"]
    with pytest.raises(Refusal, match="family_region"):
        open_context(dict(fixture=fixture, region="JP"), EXAMPLE, S5_DAYS[-1])
