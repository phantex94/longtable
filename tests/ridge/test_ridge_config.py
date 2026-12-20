"""configs/ridge/*.yaml load and validate; errors name the file and key; profiles agree with configs/lab.json."""
from __future__ import annotations


import pytest
import yaml

import json

from quant_engine.models.ridge import ConfigError, load_config, parse_config

from .conftest import ROOT

CONFIGS = sorted((ROOT / "configs" / "ridge").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_example_configs_load_and_match_lab(path):
    cfg = load_config(path, base=ROOT)
    lab = json.loads((ROOT / "configs" / "lab.json").read_text())["ridge"]["profiles"][cfg.profile.profile]
    p = cfg.profile                                                       # YAML never drifts from the spec
    assert (p.days, p.k, p.rolling_l, p.warmup, p.gap, p.label_horizon, p.lam, p.refit_every, p.refit_rule) == (
        lab["days"], lab["k"], lab["rolling_L"], lab["warmup"], lab["gap"], lab["label_horizon"], lab["lambda"],
        lab.get("refit_every"), lab.get("refit_rule"))
    assert cfg.bench is not None and cfg.series


@pytest.mark.parametrize("edit, message", [
    (lambda r: r.pop("fixture"), "missing field(s) fixture"),
    (lambda r: r.update(extra=1), "unknown field(s) extra"),
    (lambda r: r["series"][0].update(mode="weekly"), "'series[0].mode' must be one of"),
    (lambda r: r["series"][0].update({"lambda": 0}), "lambda > 0"),
    (lambda r: r["profile"].update(refit_rule="calendar_quarter_end"), "exactly one of"),
    (lambda r: r["run"].update(workers="four"), "'run.workers' must be int"),
    (lambda r: r.update(case="barra"), "'case' must be one of ['ridge']"),
    (lambda r: r["inputs"].update(registry="configs/none.json"), "'inputs.registry' (Data Family folder) not found"),
])
def test_invalid_configs_have_clear_errors(edit, message):
    raw = yaml.safe_load((ROOT / "configs" / "ridge" / "tiny.yaml").read_text())
    edit(raw)
    with pytest.raises(ConfigError, match=None) as info:
        parse_config(raw, ROOT / "configs" / "ridge" / "tiny.yaml", ROOT)
    assert message in str(info.value) and "tiny.yaml" in str(info.value)


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="file not found"):
        load_config(tmp_path / "nope.yaml")
