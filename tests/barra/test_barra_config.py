"""Barra YAML configs: shipped examples load; mistakes are refused with the dotted field name."""
from __future__ import annotations

import pytest
import yaml

from quant_engine import acceptance
from quant_engine.operators.barra.config import ROOT, ConfigError, load_config, parse_config


@pytest.mark.parametrize("profile", ["tiny", "dev"])
def test_shipped_configs_load(profile):
    cfg = load_config(ROOT / "configs" / "barra" / f"{profile}.yaml")
    assert cfg.profile == profile and cfg.policy.weighted_budget == 1e-8 and cfg.policy.raw_budget == 1e-8
    assert cfg.shape["m"] > 0 and cfg.out_dir == ROOT / "results" / "barra" / profile


def _raw():
    return yaml.safe_load((ROOT / "configs" / "barra" / "tiny.yaml").read_text())


@pytest.mark.parametrize("edit,message", [
    (lambda r: r.pop("seed"), "missing field(s) seed"),
    (lambda r: r.update(extra=1), "unknown field(s) extra"),
    (lambda r: r["timing"].update(repetitions=0), "'timing.repetitions' must be >= 1"),
    (lambda r: r["timing"].update(paths=["B9"]), "'timing.paths[0]' must be one of"),
    (lambda r: r["policy"].update(rcond="1e-12"), "'policy.rcond' must be float"),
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
