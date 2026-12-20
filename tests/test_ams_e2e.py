"""End-to-end tests for minimal AMS: dataset.json, regional backends, registry_index, alpha submit & prod."""
from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import yaml

from quant_engine import cli
from quant_engine.ams import open_dataset, sync_registry_index
from quant_engine.api import OutputStore, Status

ROOT = Path(__file__).resolve().parents[1]
MOCK_JP = ROOT / "examples" / "mock_backend_JP"


def _cli(capsys, argv: list[str], expect: int = 0) -> dict:
    assert cli.main(argv) == expect, capsys.readouterr().err
    raw = capsys.readouterr()
    return json.loads(raw.out if expect == 0 else raw.err)


def test_ams_dataset_submit_index_and_prod_e2e(tmp_path, capsys, monkeypatch):
    # 1. mock dataset CLI -> dataset.json + daily Parquet + persisted DI-2 barra/basis
    ds_dir = tmp_path / "datasets" / "JP"
    gen = _cli(capsys, ["mock", "dataset", "--region", "JP", "--out", str(ds_dir), "--days", "5", "--tickers", "72"])
    assert gen["ok"] and gen["bases_published"] == 5 and len(gen["use_days"]) == 4
    ds = open_dataset(ds_dir)
    assert (ds.region, ds.region_spec.barra.model_id, ds.region_spec.barra.factor_count) == ("JP", "BARRA_JPE4", 63)
    assert ds.registry["barra/JP/basis"].di_shift_back_days == 1
    d0 = date.fromisoformat(gen["use_days"][0])
    di2_day = ds.calendar.prev_td(ds.calendar.prev_td(d0, 1), 1)
    ref, reason = ds.catalog.resolve("barra/JP/basis", di2_day, ds.calendar.cutoff(d0))
    assert ref is not None and reason is None

    # 2. Shipped mock_backend_JP + empty TW/CN starters -> unified registry_index.json
    assert (ROOT / "examples" / "mock_backend_TW" / ".gitkeep").is_file()
    assert (ROOT / "examples" / "mock_backend_CN" / ".gitkeep").is_file()
    idx_path = tmp_path / "registry_index.json"
    idx = sync_registry_index([MOCK_JP, ROOT / "examples" / "mock_backend_TW", ROOT / "examples" / "mock_backend_CN"], idx_path)
    assert set(idx) == {"backends", "alphas", "fields", "by_tag"}
    assert list(idx["backends"]) == ["JP"]
    assert not idx["backends"]["JP"]["path"].startswith("/")
    assert idx["fields"]["JP:jp_mom_neut.mom_neut"]["declared_tags"] == {"signal_style": ["residual"]}
    assert idx["fields"]["JP:jp_mom_neut.mom_neut"]["inherited_tags"]["economic_driver"] == ["behavioral_momentum"]
    assert "JP:jp_combo.score" in idx["by_tag"]["signal_style:composite"]
    assert "JP:jp_combo.score" in idx["by_tag"]["economic_driver:behavioral_momentum"]

    # 3. alpha submit CLI into regional backend + fail-closed invalid tag & duplicate refusal
    b_copy = tmp_path / "backend_JP"
    shutil.copytree(MOCK_JP, b_copy)
    src_dir = tmp_path / "staging"
    src_dir.mkdir()
    src_json = src_dir / "jp_extra.json"
    src_py = src_dir / "jp_extra.py"
    src_py.write_text("from quant_engine.access import Alpha\nclass Extra(Alpha):\n    def compute(self, ctx):\n        ctx.emit(ctx.read('mkt/pv.ret1d'))\n")
    src_json.write_text(json.dumps({
        "name": "jp_extra", "version": "v1", "level": "L1",
        "outputs": [{"name": "r", "tags": {"horizon": ["daily"]}}],
        "reads": [{"family": "mkt/pv", "fields": ["ret1d"], "lookback": 1}],
    }))
    sub_idx = tmp_path / "sub_index.json"
    res = _cli(capsys, ["alpha", "submit", "--alpha", str(src_json), "--backend", str(b_copy),
                        "--owner", "alice", "--status", "submitted", "--index", str(sub_idx)])
    assert res["alpha_id"] == "JP:alice__jp_extra@v1"
    dest = b_copy / "alphas" / "L1" / "alice__jp_extra" / "v1"
    assert all((dest / f).is_file() for f in ("alpha.py", "alpha.json", "submission.json"))
    assert "JP:alice__jp_extra@v1" in json.loads(sub_idx.read_text())["alphas"]
    # Duplicate version refused
    _cli(capsys, ["alpha", "submit", "--alpha", str(src_json), "--backend", str(b_copy), "--owner", "alice"], expect=2)
    # Invalid taxonomy tag refused
    bad_json = src_dir / "jp_bad.json"
    bad_json.write_text(json.dumps({
        "name": "jp_bad", "version": "v1", "level": "L1",
        "outputs": [{"name": "r", "tags": {"horizon": ["bogus_horizon"]}}],
        "reads": [{"family": "mkt/pv", "fields": ["ret1d"], "lookback": 1}],
    }))
    src_dir.joinpath("jp_bad.py").write_text(src_py.read_text())
    _cli(capsys, ["alpha", "submit", "--alpha", str(bad_json), "--backend", str(b_copy), "--owner", "alice"], expect=2)

    # 4. prod plan + fail-closed manifest checks (unapproved, wrong region, missing field)
    work = tmp_path / "prod_work"
    cfg_path = tmp_path / "prod.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "case": "prod", "region": "JP", "backend": str(b_copy),
        "manifest": str(b_copy / "production" / "prod_manifest.yaml"),
        "dataset": str(ds_dir), "work_dir": str(work), "registry_index": str(sub_idx),
    }))
    plan = _cli(capsys, ["prod", "plan", "-c", str(cfg_path)])
    assert plan["alphas"] == ["JP:quant__jp_pv_multi@v1", "JP:quant__jp_mom_neut@v1", "JP:quant__jp_combo@v1"]
    state = json.loads((work / "prod_state.json").read_text())
    assert state["status"] == "planned" and not state["store"].startswith("/")

    for name, bad_manifest in (
        ("unapproved", {"region": "JP", "alphas": ["JP:alice__jp_extra@v1"]}),
        ("region_mismatch", {"region": "TW", "alphas": ["JP:quant__jp_pv_multi@v1"]}),
        ("missing_field", {"region": "JP", "alphas": [{"alpha_id": "JP:quant__jp_pv_multi@v1", "required_fields": ["JP:jp_pv_multi.nope"]}]}),
    ):
        mp = tmp_path / f"{name}.yaml"
        mp.write_text(yaml.safe_dump(bad_manifest))
        bad_cfg = tmp_path / f"{name}_cfg.yaml"
        bad_cfg.write_text(yaml.safe_dump({
            "case": "prod", "region": "JP", "backend": str(b_copy), "manifest": str(mp),
            "dataset": str(ds_dir), "work_dir": str(work), "registry_index": str(sub_idx),
        }))
        _cli(capsys, ["prod", "plan", "-c", str(bad_cfg)], expect=2)

    # 5. prod daily + backfill executing L1 -> L2 (projected scan_parquet) -> L3
    l2_scans: list[list[str]] = []
    orig_scan = pl.scan_parquet

    def _spy(path, *a, **kw):
        lf = orig_scan(path, *a, **kw)
        if "jp_pv_multi" in str(path):
            orig_sel = lf.select
            lf.select = lambda cols, *sa, **skw: (l2_scans.append(list(cols)), orig_sel(cols, *sa, **skw))[1]
        return lf

    monkeypatch.setattr(pl, "scan_parquet", _spy)
    daily = _cli(capsys, ["prod", "daily", "-c", str(cfg_path), "--date", gen["use_days"][0]])
    assert daily["status_counts"] == {"FRESH": 3}
    assert l2_scans and all("mom" in c and "vol_z" not in c and "rev" not in c for c in l2_scans)
    store = OutputStore(Path(daily["store"]))
    l2_rec = store.receipt("jp_mom_neut", gen["use_days"][0], ds.catalog.snapshot)
    assert l2_rec is not None and l2_rec.status == Status.FRESH
    assert l2_rec.source_file_days["barra/JP/basis"]["first"] == di2_day.isoformat()
    l3_rec = store.receipt("jp_combo", gen["use_days"][0], ds.catalog.snapshot)
    assert l3_rec is not None and l3_rec.status == Status.FRESH and store.read(l3_rec).height == 72

    bf = _cli(capsys, ["prod", "backfill", "-c", str(cfg_path), "--start", gen["use_days"][0], "--end", gen["use_days"][2]])
    assert bf["use_days"] == 3 and bf["status_counts"] == {"FRESH": 9}
    final_state = json.loads((work / "prod_state.json").read_text())
    assert final_state["status"] == "ok" and final_state["last_action"] == "backfill" and len(final_state["last_days"]) == 3
