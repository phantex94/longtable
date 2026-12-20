"""Barra YAML configs: shipped examples load; mistakes are refused with the dotted field name."""
from __future__ import annotations

import polars as pl
import pytest
import yaml

from quant_engine import acceptance
from quant_engine.access import FamilyRegistry
from quant_engine.api import Calendar, Catalog, OutputStore, Refusal
from quant_engine.eval.barra import pipeline
from quant_engine.eval.barra.evaluate import evaluate_day
from quant_engine.operators.barra import Policy, precompute_bases
from quant_engine.operators.barra.config import ROOT, ConfigError, load_config, parse_config


@pytest.mark.parametrize("profile", ["tiny", "dev"])
def test_shipped_configs_load(profile):
    cfg = load_config(ROOT / "configs" / "barra" / f"{profile}.yaml")
    assert cfg.profile == profile and cfg.policy.weighted_budget == 1e-8 and cfg.policy.raw_budget == 1e-8
    assert cfg.shape["m"] > 0 and cfg.out_dir == ROOT / "results" / "barra" / profile


def _raw():
    return yaml.safe_load((ROOT / "configs" / "barra" / "tiny.yaml").read_text())


def test_decomposition_options_are_optional_and_typed():
    raw = _raw()
    assert parse_config(raw).policy == Policy()
    options = dict(decomp_mode="nonzero", bundle_mask="common_intersection", zero_output="nan",
                   mask_back_padded=True, collinear_tol=1e-11)
    raw["policy"].update(options)
    assert parse_config(raw).policy == Policy(**options)


def _padding_config(tmp_path):
    raw = _raw()
    raw["work_dir"] = str(tmp_path / "work")
    raw["run"].update(store=str(tmp_path / "store"), dump=str(tmp_path / "output.parquet"))
    raw["policy"]["decomp_mode"] = "padding"
    return raw


def test_padding_evidence_and_dump_policy_match(tmp_path):
    raw = _padding_config(tmp_path)
    cfg = parse_config(raw)
    fx = pipeline.fixture(cfg, cfg.variants[0])
    day = pipeline.use_days(fx)[0]
    result = pipeline.run_days(fx, cfg.run.store, [day], path=cfg.run.path, policy=cfg.policy,
                               shape=cfg.shape, keep_arrays=True)
    report = result.reports[day.isoformat()]
    assert pipeline.evaluate_gates(evaluate_day(report), cfg.policy)["numeric_tolerance_pass"]
    store = OutputStore(cfg.run.store)
    routes = store.read(store.receipts("barra_route")[0])
    assert routes["n_padded"].sum() == report.counts["padded"] > 0
    assert routes["n_excluded"].sum() == 0
    assert routes["r2_explained"].to_list() == [c["r2_explained"] for c in report.columns]
    assert pipeline.dump(cfg)["receipts"] == 1
    raw["policy"]["decomp_mode"] = "finite"
    with pytest.raises(Refusal, match="policy_mismatch"):
        pipeline.dump(parse_config(raw))


@pytest.mark.parametrize("empty_days", [(0,), (1,), (0, 1)])
def test_padding_dump_preserves_empty_sessions(tmp_path, empty_days):
    cfg = parse_config({**_padding_config(tmp_path), "days": 2})
    fx = pipeline.fixture(cfg, cfg.variants[0])
    catalog = Catalog(fx, FamilyRegistry.load(ROOT / "configs/families"))
    calendar = Calendar.from_json(fx / "calendar.json")
    for i in empty_days:
        ref, = catalog.entries("barra/weight", calendar.sessions[i])
        path = catalog.path(ref)
        pl.read_parquet(path).with_columns(pl.lit(0.0).alias("w")).write_parquet(path)
    precompute_bases(catalog, calendar, *calendar.sessions[:2], p=cfg.shape["p"], policy=cfg.policy)
    run = pipeline.residualize(cfg)
    assert run["basis_builds"] == 0 and run["status_counts"] == {"FRESH": 2}

    dump = pipeline.dump(cfg)
    values = pl.read_parquet(dump["dump"])
    receipts = pl.read_parquet(dump["receipts_file"])
    days = [str(day) for day in pipeline.use_days(fx)]
    sizes = [0 if i in empty_days else cfg.shape["n"] for i in range(2)]
    assert receipts["use_day"].to_list() == receipts["resolved_di"].to_list() == days
    assert receipts["status"].to_list() == ["FRESH", "FRESH"]
    assert receipts["rows"].to_list() == sizes
    assert values.height == sum(sizes)
    assert values.schema["use_day"] == pl.String
    store = OutputStore(cfg.run.store)
    for receipt in store.receipts("alpha"):
        frame = store.read(receipt)
        assert frame.schema["use_day"] == pl.String
        assert values.filter(pl.col("use_day") == receipt.use_day).select(frame.columns).equals(frame)


@pytest.mark.parametrize("edit,message", [
    (lambda r: r.pop("seed"), "missing field(s) seed"),
    (lambda r: r.update(extra=1), "unknown field(s) extra"),
    (lambda r: r["timing"].update(repetitions=0), "'timing.repetitions' must be >= 1"),
    (lambda r: r["timing"].update(paths=["B9"]), "'timing.paths[0]' must be one of"),
    (lambda r: r["policy"].update(rcond="1e-12"), "'policy.rcond' must be float"),
    (lambda r: r["policy"].update(decomp_mode="zero"), "policy.decomp_mode"),
    (lambda r: r["policy"].update(bundle_mask="shared"), "policy.bundle_mask"),
    (lambda r: r["policy"].update(zero_output="zero"), "policy.zero_output"),
    (lambda r: r["policy"].update(mask_back_padded=1), "policy.mask_back_padded"),
    (lambda r: r["policy"].update(collinear_tol=float("nan")), "policy.collinear_tol"),
    (lambda r: r.update(profile="huge"), "'profile' must be one of"),
    (lambda r: r["evaluation"]["variants"][0].update(coverage=1.5), "must lie in [0, 1]"),
    (lambda r: r["evaluation"]["variants"].append(dict(r["evaluation"]["variants"][0])), "names must be unique"),
])
def test_invalid_config_names_the_field(edit, message):
    raw = _raw()
    edit(raw)
    with pytest.raises(ConfigError) as err:
        parse_config(raw, "tiny.yaml")
    assert message in str(err.value) and "tiny.yaml" in str(err.value)


def test_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("case: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)


def test_barra_acceptance_refuses_unsupported_profile_and_mismatch(tmp_path):
    assert acceptance.main(["--profile", "full_scale", "--case", "barra"]) == 2
    assert acceptance.main(["--profile", "dev", "--case", "barra",
                            "--config", str(ROOT / "configs" / "barra" / "tiny.yaml")]) == 2
