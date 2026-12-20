"""Lean core: projected scan_parquet, specs.json, compact windows, identity, tags & Pearson parity."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from quant_engine.access import Alpha, AlphaMetaError, FamilyRegistry, parse_meta
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Refusal, Status, run_use_day
from quant_engine.eval.access.workload import _pearson_ic
from quant_engine.operators.barra.basis import Policy
from quant_engine.operators.barra.operator import BarraRunner, barra_spec
from quant_engine.utils.dictionary import read_dictionary
from tests.access.helpers import Writer, stamp


class _MultiL1(Alpha):
    def compute(self, ctx):
        s = ctx.read("mkt/px.v", lookback=5)
        v = np.nanmean(s.values[:, :, 0], axis=0)
        ctx.emit(s.with_values(np.column_stack([v, v * 2.0, v * 3.0]), fields=("a", "b", "c")))


class _SelectL2(Alpha):
    def compute(self, ctx):
        b = ctx.read("l1_multi.b")
        ctx.emit(b.with_values(b.values[-1]))


def test_projected_scan_lean_receipts_specs_tags_and_retag_no_recompute(tmp_path, monkeypatch):
    days = [date(2020, 1, 2) + timedelta(days=i) for i in range(7)]
    w = Writer(tmp_path / "fx")
    w.calendar(days)
    w.family("mkt/px", {"di_index": "d", "ii_index": "id", "di_shift_back_days": 0, "instrument_mapping": "identity"})
    for k, d in enumerate(days):
        w.partition("mkt/px", d, pl.DataFrame({"d": [d] * 3, "id": [1, 2, 3], "v": [1.0 + k, 2.0 + k, 3.0 + k],
                                               "available_time": [stamp(d)] * 3}), stamp(d))
        if d == days[2]:
            w.partition("mkt/px", d, pl.DataFrame({"d": [d] * 3, "id": [1, 2, 3], "v": [9.0, 8.0, 7.0],
                                                   "available_time": [f"{d}T21:00:00+08:00"] * 3}),
                        f"{d}T21:00:00+08:00", revision="r1")
    cat = Catalog(tmp_path / "fx", FamilyRegistry.load(tmp_path / "fx" / "families"))
    cal = Calendar.from_json(tmp_path / "fx" / "calendar.json")

    l1_raw = {"name": "l1_multi", "version": "1", "level": "L1",
              "outputs": ["a", {"name": "b", "dtype": "float64", "semantic": "scaled",
                                "tags": {"economic_driver": ["short_interest"], "horizon": "daily"}}, "c"],
              "reads": [{"family": "mkt/px", "fields": ["v"], "lookback": 5}]}
    l2_raw = {"name": "l2_pick", "version": "1", "level": "L2",
              "outputs": [{"name": "out", "tags": {"signal_style": ["residual"]}}],
              "reads": [{"alpha": "l1_multi", "fields": ["b"]}]}
    for bad in ({"unknown_facet": ["x"]}, {"economic_driver": ["bogus"]}):
        with pytest.raises(AlphaMetaError):
            parse_meta({**l2_raw, "outputs": [{"name": "out", "tags": bad}]})

    l1, l2 = _MultiL1(parse_meta(l1_raw)), _SelectL2(parse_meta(l2_raw))
    store = OutputStore(tmp_path / "store")
    r1 = Engine(cat, cal, Dag((l1.spec(cat.registry),)), store).run("l1_multi", days[5])
    assert r1.status == Status.FRESH
    assert r1.source_file_days["mkt/px"] == {
        "first": days[0].isoformat(), "last": days[4].isoformat(), "count": 5,
        "rev": {"default": "r0", "overrides": {days[2].isoformat(): "r1"}}}
    raw0 = json.loads((store.root / "receipts.jsonl").read_text().splitlines()[0])
    assert "binding" not in raw0["diagnostics"] and "origin_inputs" not in raw0["diagnostics"]
    assert list(json.loads((store.root / "specs.json").read_text())) == ["l1_multi@1"]

    scanned_cols, orig_scan = [], pl.scan_parquet

    def _spy(path, *a, **kw):
        lf = orig_scan(path, *a, **kw)
        orig_sel = lf.select
        lf.select = lambda cols, *sa, **skw: (scanned_cols.append(list(cols)), orig_sel(cols, *sa, **skw))[1]
        return lf

    monkeypatch.setattr(pl, "scan_parquet", _spy)
    eng2 = Engine(cat, cal, Dag((l1.spec(cat.registry), l2.spec(cat.registry))), OutputStore(tmp_path / "store"))
    r2 = eng2.run("l2_pick", days[5])
    assert r2.status == Status.FRESH and ("l1_multi", days[5].isoformat()) not in eng2.kernel_runs
    assert scanned_cols and all("a" not in c and "c" not in c and "b" in c and "b__filled" in c for c in scanned_cols)
    assert "origin_inputs" not in r2.diagnostics

    d = read_dictionary(store.root)
    assert d["fields"]["l2_pick.out"]["declared_tags"] == {"signal_style": ["residual"]}
    assert d["fields"]["l2_pick.out"]["inherited_tags"] == {"economic_driver": ["short_interest"], "horizon": ["daily"]}
    assert d["by_tag"]["economic_driver:short_interest"] == ["l1_multi.b", "l2_pick.out"]

    l1_retag = _MultiL1(parse_meta({
        **l1_raw, "outputs": ["a", {"name": "b", "tags": {"economic_driver": ["trading_flow"]}}, "c"]}))
    eng3 = Engine(cat, cal, Dag((l1_retag.spec(cat.registry), l2.spec(cat.registry))), OutputStore(tmp_path / "store"))
    assert run_use_day(eng3, days[5])["l2_pick"] == r2 and not eng3.kernel_runs
    assert "l2_pick.out" in read_dictionary(store.root)["by_tag"]["economic_driver:trading_flow"]


def test_barra_decomp_modes_coexist_and_b2_b3_share_identity(mock_root, tmp_path):
    src = mock_root("barra", "base")
    reg = FamilyRegistry.load("configs/families")
    cat, cal, day = Catalog(src, reg), Calendar.from_json(src / "calendar.json"), None
    day = cal.sessions[2]
    store = OutputStore(tmp_path / "barra_store")

    r_b2 = Engine(cat, cal, Dag((barra_spec(reg, BarraRunner(path="B2", policy=Policy(decomp_mode="finite")), p=4, m=3),)), store).run("barra_residual", day)
    assert r_b2.operator_version == "barra_residual@1" and ":DEFAULT:" in r_b2.key and r_b2.key.endswith(":finite")

    b3 = Engine(cat, cal, Dag((barra_spec(reg, BarraRunner(path="B3", policy=Policy(decomp_mode="finite")), p=4, m=3),)), store)
    assert b3.run("barra_residual", day) == r_b2 and not b3.kernel_runs

    r_pad = Engine(cat, cal, Dag((barra_spec(reg, BarraRunner(path="B3", policy=Policy(decomp_mode="padding")), p=4, m=3),)), store).run("barra_residual", day)
    assert r_pad.key != r_b2.key and r_pad.key.endswith(":padding")
    assert set(json.loads((store.root / "specs.json").read_text())) == {"barra_residual@1:finite", "barra_residual@1:padding"}
    with pytest.raises(Refusal):
        store.receipt("barra_residual", day.isoformat(), cat.snapshot)


def test_pearson_ic_stable_under_near_tie_jitter():
    base = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, np.nan])
    jittered = base + np.array([3e-13, -2e-13, 1e-13, -4e-13, 2e-13, 0.0, 0.0, 0.0, 0.0])
    ic = _pearson_ic(base, jittered)
    assert ic is not None and ic >= 0.999999
    assert _pearson_ic(np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0])) == 1.0
    assert _pearson_ic(np.array([1.0, np.nan, 2.0]), np.array([1.0, np.nan, 2.0])) is None
