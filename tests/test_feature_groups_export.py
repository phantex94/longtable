"""Tests for deterministic feature_groups.json export from alpha_dictionary.json."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from longtable.utils.dictionary import DICTIONARY_FILE, FEATURE_GROUPS_FILE, export_feature_groups


def _write_dict(root: Path) -> None:
    doc = {
        "groups": {
            "l1_pv": {"level": "L1", "region": "JP", "version": "1", "outputs": ["pv_ret", "pv_vol"]},
            "l1_alt": {"level": "L1", "region": "JP", "version": "1", "outputs": ["alt_sent"]},
            "l2_combo": {"level": "L2", "region": "JP", "version": "1", "outputs": ["pred"]},
        },
        "fields": {
            "l1_pv.pv_ret": {"group": "l1_pv", "name": "pv_ret", "dtype": "float64", "tags": {"source": ["pv"]}},
            "l1_pv.pv_vol": {"group": "l1_pv", "name": "pv_vol", "dtype": "float64", "tags": {"source": ["pv"]}},
            "l1_alt.alt_sent": {"group": "l1_alt", "name": "alt_sent", "dtype": "float64", "tags": {"source": ["alt"]}},
            "l2_combo.pred": {"group": "l2_combo", "name": "pred", "dtype": "float64", "tags": {"source": ["pv", "alt"]}},
        },
        "by_tag": {"source:alt": ["l1_alt.alt_sent", "l2_combo.pred"], "source:pv": ["l1_pv.pv_ret", "l1_pv.pv_vol", "l2_combo.pred"]},
    }
    (root / DICTIONARY_FILE).write_text(json.dumps(doc), encoding="utf8")


def test_export_feature_groups_by_group_tag_and_level(tmp_path: Path) -> None:
    _write_dict(tmp_path)
    out = tmp_path / FEATURE_GROUPS_FILE
    by_grp = export_feature_groups(tmp_path, out, group_by="group", levels=("L1",))
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf8")) == by_grp
    assert by_grp["schema_version"] == 1
    assert by_grp["groups"] == {"l1_alt": ["alt_sent"], "l1_pv": ["pv_ret", "pv_vol"]}

    by_tag = export_feature_groups(tmp_path, group_by="tag:source", levels=("L1",), include_group_prefix=True)
    assert by_tag["groups"] == {"alt": ["l1_alt.alt_sent"], "pv": ["l1_pv.pv_ret", "l1_pv.pv_vol"]}

    with pytest.raises(ValueError, match="group_by"):
        export_feature_groups(tmp_path, group_by="invalid")
