"""B-tests through the core Engine on generated mock Parquet (profile from QE_BARRA_PROFILE, default tiny)."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict

import numpy as np
import polars as pl
import pytest

from quant_engine.access import FamilyRegistry
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Status
from quant_engine.operators.barra import BarraRunner, NoCache, barra_spec
from quant_engine.eval.barra.evaluate import evaluate_day
from quant_engine.eval.barra.pipeline import compare_stores, run_dask, use_days
from quant_engine.storage import InjectedCrash
from quant_engine.utils.execution import local_client

from . import helpers as bh
from .helpers import BUDGET, POLICY, PROFILE, SHAPE, ROOT


@pytest.fixture(scope="session")
def barra_fx(tmp_path_factory):
    base = tmp_path_factory.mktemp("barra_fx")
    cache = {}

    def get(name, **kw):
        if name not in cache:
            cache[name] = bh.generate(base / name, **kw)
        return cache[name]
    return get


def data_days(fx):
    sessions = json.loads((fx / "calendar.json").read_text())["sessions"]
    return {d.isoformat(): sessions[sessions.index(d.isoformat()) - 1] for d in bh.ref_days(fx)}


def assert_published_within_budget(res, *, raw_too=True):
    rows = [r for rep in res.reports.values() for r in evaluate_day(rep)]
    published = [r for r in rows if r["route"] not in ("QUARANTINE", "EMPTY")]
    assert published
    for r in published:
        assert r["within_budget_q_svd"] == "true", r
        if raw_too:
            assert r["within_budget_raw_wls"] == "true", r
    return rows


@pytest.mark.acceptance("B01")
def test_b01_complete_mask_all_paths(barra_fx, tmp_path):
    fx = barra_fx("cov100", coverage=1.0)
    outs = {}
    for path in ("B0", "B1", "B2", "B3"):
        res = bh.run(fx, tmp_path / path, path=path, keep_arrays=path != "B0", days=bh.ref_days(fx))
        assert {r.status for r in res.receipts.values()} == {Status.FRESH}
        if path != "B0":
            assert_published_within_budget(res)
            assert {c["route"] for rep in res.reports.values() for c in rep.columns} == {"DIRECT"}
            assert max(rep.ortho_defect for rep in res.reports.values()) < 1e-12
        outs[path] = res.store
    for path in ("B0", "B1", "B2"):
        par = compare_stores(outs[path], outs["B3"], across_paths=True)
        assert par["semantic_exact"] and par["mask_exact"] and par["max_abs_diff"] < 1e-10


@pytest.mark.acceptance("B02")
def test_b02_one_factor_per_mask_group(barra_fx, tmp_path):
    fx = barra_fx("base")
    for path in ("B2", "B3"):
        res = bh.run(fx, tmp_path / path, path=path, days=bh.ref_days(fx))
        for rep in res.reports.values():
            assert rep.counts["columns"] == SHAPE["m"]
            assert rep.counts["factorizations"] == rep.counts["mask_groups"] == SHAPE["mask_groups"]
    b1 = bh.run(fx, tmp_path / "B1", path="B1", days=bh.ref_days(fx))
    assert all(rep.counts["factorizations"] == SHAPE["m"] for rep in b1.reports.values())


@pytest.mark.acceptance("B03")
def test_b03_independent_masks_keep_own_sample_sets(barra_fx, tmp_path):
    fx = barra_fx("independent", mask_case="independent")
    res = bh.run(fx, tmp_path / "B3", keep_arrays=True, days=bh.ref_days(fx))
    assert_published_within_budget(res)
    for day, data_day in data_days(fx).items():
        ids, vals = bh.committed_values(res, day)
        ref_ids, ref = bh.by_id_reference(fx, data_day)
        assert np.array_equal(ids, ref_ids)
        assert np.array_equal(np.isnan(vals), np.isnan(ref))          # coverage and mask match exactly
        assert bh.rel_err(vals, ref, ref) <= 1e-6                      # loose: matrix-level sanity only
        assert len({np.packbits(np.isfinite(vals[:, j])).tobytes() for j in range(vals.shape[1])}) > 1


@pytest.mark.acceptance("B04")
def test_b04_dense_95_complement_vs_direct(barra_fx, tmp_path):
    fx = barra_fx("cov095", coverage=0.95)
    b3 = bh.run(fx, tmp_path / "B3", path="B3", keep_arrays=True, days=bh.ref_days(fx))
    b2 = bh.run(fx, tmp_path / "B2", path="B2", keep_arrays=True, days=bh.ref_days(fx))
    rows = assert_published_within_budget(b3)
    assert any(r["route"] == "COMPLEMENT" for r in rows)
    par = compare_stores(b3.store, b2.store, across_paths=True)
    assert par["semantic_exact"] and par["mask_exact"] and par["max_abs_diff"] < 1e-10


@pytest.mark.acceptance("B05")
def test_b05_sparse_10_compact(barra_fx, tmp_path):
    fx = barra_fx("cov010", coverage=0.1)
    res = bh.run(fx, tmp_path / "B3", keep_arrays=True, days=bh.ref_days(fx))
    if round(SHAPE["n"] * .1) <= SHAPE["p"]:
        for rep in res.reports.values():
            assert {c["route"] for c in rep.columns} == {"UNDERDETERMINED"}
            assert np.isnan(rep.arrays["residual"]).all()
            assert rep.counts["factorizations"] == 0
        return
    rows = assert_published_within_budget(res)
    assert not any(r["route"] == "COMPLEMENT" for r in rows)         # sparse groups never take the dense route


@pytest.mark.acceptance("B06")
def test_b06_leverage_rank_deficient_near_threshold(barra_fx, tmp_path):
    lev = bh.run(barra_fx("lev", mask_case="high_leverage_missing"), tmp_path / "lev", keep_arrays=True,
                 days=bh.ref_days(barra_fx("lev", mask_case="high_leverage_missing")))
    rows = [r for rep in lev.reports.values() for r in evaluate_day(rep)]
    assert rows and not any(r["route"] in ("DIRECT", "COMPLEMENT") for r in rows)   # Gram refused
    assert all(r["route"] in ("SVD", "HIGH_PRECISION", "QUARANTINE") for r in rows)
    assert all(r["rank_agreement"] == "true" for r in rows if r["route"] != "QUARANTINE")
    assert_published_within_budget(lev)
    rd = bh.run(barra_fx("rankdef", mask_case="rank_deficient"), tmp_path / "rd", keep_arrays=True,
                days=bh.ref_days(barra_fx("rankdef", mask_case="rank_deficient")))
    assert {rep.basis_rank for rep in rd.reports.values()} == {SHAPE["p"] - 1}
    rows = assert_published_within_budget(rd)
    assert all(r["rank_agreement"] == "true" for r in rows)
    near = bh.run(barra_fx("near", mask_case="near_threshold"), tmp_path / "near", keep_arrays=True,
                  days=bh.ref_days(barra_fx("near", mask_case="near_threshold")))
    a_size = SHAPE["n"] * SHAPE["p"]
    if a_size <= POLICY.mp_max_size and SHAPE["p"] <= POLICY.mp_max_cols:
        assert {rep.basis_route for rep in near.reports.values()} == {"HIGH_PRECISION"}
        assert {r.status for r in near.receipts.values()} == {Status.FRESH}
        assert_published_within_budget(near, raw_too=False)   # raw SX_I threshold is a different contract
    else:
        for r in near.receipts.values():
            assert r.status == Status.QUARANTINED
            assert r.diagnostics["evidence"]["numeric"] == "basis_rank_unsettled"


@pytest.mark.acceptance("B07")
def test_b07_empty_and_exact_zero(barra_fx, tmp_path):
    empty = bh.run(barra_fx("empty", mask_case="empty"), tmp_path / "empty", keep_arrays=True,
                   days=bh.ref_days(barra_fx("empty", mask_case="empty")))
    groups = SHAPE["mask_groups"]
    for day, rep in empty.reports.items():
        routes = [c["route"] for c in rep.columns]
        assert all(routes[j] == "EMPTY" for j in range(0, SHAPE["m"], groups))
        ids, vals = bh.committed_values(empty, day)
        assert np.isnan(vals[:, 0]).all() and ids.size == rep.alpha_rows
    fx = barra_fx("zero", mask_case="exact_zero")
    zero = bh.run(fx, tmp_path / "zero", keep_arrays=True, days=bh.ref_days(fx))
    for day, data_day in data_days(fx).items():
        rep = zero.reports[day]
        assert rep.basis_route == "EXACT_ZERO"
        assert {c["route"] for c in rep.columns} <= {"EXACT_ZERO", "EMPTY"}
        ids, vals = bh.committed_values(zero, day)
        alpha = bh.raw(fx, "barra/raw_alpha", data_day).sort("instrument_id")
        y = alpha.select([f"alpha_{j:03d}" for j in range(SHAPE["m"])]).to_numpy()
        assert np.array_equal(ids, alpha["instrument_id"].to_numpy())
        assert np.array_equal(vals, y, equal_nan=True)                  # original alpha kept


@pytest.mark.acceptance("B08")
def test_b08_join_duplicates_and_extra_rows(barra_fx, tmp_path):
    fx = barra_fx("invalid", scenario="invalid")
    res = bh.run(fx, tmp_path / "inv", keep_arrays=True, days=bh.ref_days(fx))
    days = list(res.receipts)
    st = [res.receipts[d].status for d in days]
    assert st[1] == st[2] == st[3] == Status.QUARANTINED                # negative weight, duplicate key, inf
    assert "negative_weight" in json.dumps(res.receipts[days[1]].diagnostics)
    assert "duplicate_ids" in json.dumps(res.receipts[days[2]].diagnostics)
    assert "inf_values" in json.dumps(res.receipts[days[3]].diagnostics)
    ids, vals = bh.committed_values(res, days[4])                       # zero weight + id outside the axis
    assert 99_999_999 in ids and np.isnan(vals[ids == 99_999_999]).all()
    zero_w = bh.raw(fx, "barra/weight", data_days(fx)[days[4]]).filter(pl.col("w") == 0)["instrument_id"][0]
    assert np.isnan(vals[ids == zero_w]).all()
    assert res.reports[days[4]].alpha_outside_axis == 2
    ref_ids, ref = bh.by_id_reference(fx, data_days(fx)[days[4]])
    assert np.array_equal(ids, ref_ids) and bh.rel_err(vals, ref, ref) <= 1e-6
    # missing alpha rows and an exposure-only id: exact join, nothing shifts
    base = shutil.copytree(barra_fx("base"), tmp_path / "base_copy")
    day0 = use_days(base)[0].isoformat()
    dd = data_days(base)[day0]
    line = next(x for x in bh.manifest(base) if x["dataset"] == "barra/raw_alpha" and x["file_day"] == dd)
    frame = pl.read_parquet(base / line["path"])
    dropped = frame["instrument_id"][:2].to_list()
    frame.slice(2).write_parquet(base / line["path"])
    lines = bh.manifest(base)
    for x in lines:
        if x["snapshot_id"] == line["snapshot_id"]:
            x["row_count"] = frame.height - 2
    (base / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    res = bh.run(base, tmp_path / "drop", days=[use_days(base)[0]])
    ids, vals = bh.committed_values(res, day0)
    assert not set(dropped) & set(ids.tolist())
    ref_ids, ref = bh.by_id_reference(base, dd)
    assert np.array_equal(ids, ref_ids) and bh.rel_err(vals, ref, ref) <= 1e-6


@pytest.mark.acceptance("B09")
def test_b09_pit_and_whole_group_fallback(barra_fx, tmp_path):
    fx = barra_fx("timing", scenario="timing")
    res = bh.run(fx, tmp_path / "t")
    days = list(res.receipts)
    rec = [res.receipts[d] for d in days]
    assert [r.status for r in rec[:8]] == [Status.FRESH, Status.FRESH, Status.FALLBACK, Status.FALLBACK,
                                           Status.FRESH, Status.FALLBACK, Status.FRESH, Status.FRESH]
    assert [r.fallback_depth for r in rec[:8]] == [0, 0, 1, 2, 0, 1, 0, 0]
    assert all(r.status == Status.FRESH for r in rec[8:])               # faults are injected on days 2..7 only
    assert rec[2].resolved_di == rec[3].resolved_di == days[1]
    assert rec[2].fallback_reason == "missing_partition" and rec[5].fallback_reason == "not_available_at_cutoff"
    for r in rec:
        assert {k.split(":")[0] for k in r.source_snapshots} == {"barra/exposure", "barra/weight",
                                                                  "barra/raw_alpha"}   # basis version bound
    carried = OutputStore(res.store).read(rec[3]).drop("use_day")
    assert carried.equals(OutputStore(res.store).read(rec[1]).drop("use_day"))
    assert rec[7].status == Status.FRESH and rec[7].row_count == 0        # committed empty snapshot
    assert all("revision=r1" not in s for s in rec[6].source_snapshots) and \
        any(s.endswith(":r0") and "raw_alpha" in s for s in rec[6].source_snapshots)
    # exposure missing on one day: whole basis group falls back, no per-stock fill
    base = shutil.copytree(barra_fx("base"), tmp_path / "base_copy")
    target = data_days(base)[use_days(base)[4].isoformat()]
    lines = bh.manifest(base)
    for x in lines:
        if x["dataset"] == "barra/exposure" and x["file_day"] == target:
            x.update(status="missing", path=None, row_count=None)
    (base / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    res = bh.run(base, tmp_path / "b")
    r4 = res.receipts[use_days(base)[4].isoformat()]
    assert r4.status == Status.FALLBACK and r4.fallback_reason == "missing_partition" and r4.fallback_depth == 1
    assert r4.resolved_di == use_days(base)[3].isoformat()


@pytest.mark.acceptance("B10")
def test_b10_cache_on_off_and_version_change(barra_fx, tmp_path):
    fx = barra_fx("base")
    on = bh.run(fx, tmp_path / "on")
    off = bh.run(fx, tmp_path / "off", cache=NoCache())
    par = compare_stores(on.store, off.store)
    assert par["bitwise_equal"]
    reg = FamilyRegistry.load(ROOT / "configs" / "families")
    runner = BarraRunner(path="B3")
    day = use_days(fx)[0]
    for k in range(2):
        eng = Engine(Catalog(fx, reg), Calendar.from_json(fx / "calendar.json"),
                     Dag((barra_spec(reg, runner, p=SHAPE["p"], m=SHAPE["m"]),)), OutputStore(tmp_path / f"re{k}"))
        eng.run("barra_residual", day)
    rep = runner.reports[day.isoformat()]
    assert rep.counts["factorizations"] == 0 and rep.counts["factor_cache_hits"] == SHAPE["mask_groups"]
    assert runner.basis_builds == 1
    # a weight revision known before the cutoff changes the basis identity: cache miss, new values
    rev = shutil.copytree(fx, tmp_path / "rev")
    dd = data_days(rev)[day.isoformat()]
    w = bh.raw(rev, "barra/weight", dd)
    path = rev / "barra/weight" / f"date={dd}" / "revision=r1" / f"{dd}.parquet"
    path.parent.mkdir(parents=True)
    w.with_columns(pl.col("w") * 2.0 + 0.1, pl.lit("r1").alias("revision_id")).write_parquet(path)
    line = next(x for x in bh.manifest(rev) if x["dataset"] == "barra/weight" and x["file_day"] == dd)
    line = {**line, "revision_id": "r1", "snapshot_id": f"barra/weight:{dd}:r1",
            "path": path.relative_to(rev).as_posix()}
    with (rev / "partitions.jsonl").open("a") as handle:
        handle.write(json.dumps(line) + "\n")
    eng = Engine(Catalog(rev, reg), Calendar.from_json(rev / "calendar.json"),
                 Dag((barra_spec(reg, runner, p=SHAPE["p"], m=SHAPE["m"]),)), OutputStore(tmp_path / "rev_out"))
    receipt = eng.run("barra_residual", day)
    rep2 = runner.reports[day.isoformat()]
    assert "r1" in rep2.basis_identity and rep2.basis_identity != rep.basis_identity
    assert rep2.counts["factorizations"] == SHAPE["mask_groups"] and rep2.counts["factor_cache_hits"] == 0
    assert runner.basis_builds == 2 and receipt.status == Status.FRESH


@pytest.mark.acceptance("B11")
@pytest.mark.slow
def test_b11_dask_full_incremental_restart(barra_fx, tmp_path, evidence, dask_client):
    fx = barra_fx("timing", scenario="timing")
    days = use_days(fx)
    full = bh.run(fx, tmp_path / "full")
    inc = tmp_path / "inc"
    for d in days:
        bh.run(fx, inc, days=[d])
    restart = tmp_path / "restart"
    bh.run(fx, restart, days=days[:3])
    bh.run(fx, restart, days=days[::-1])                               # resumes, shuffled order
    report = {"incremental": compare_stores(inc, full.store), "restart_shuffled": compare_stores(restart, full.store)}

    def check_shards(client, workers):
        for shard in (1, 3):
            store = tmp_path / f"dask_w{workers}_s{shard}"
            _, blocks = run_dask(client, fx, store, shard_days=shard, policy=POLICY, shape=SHAPE)
            assert all(isinstance(b, dict) and "statuses" in b for b in blocks)
            report[f"dask_w{workers}_s{shard}"] = compare_stores(store, full.store)

    with local_client(1, set_as_default=False) as single:
        check_shards(single, 1)
    check_shards(dask_client, 2)
    (evidence / f"barra_parity_{PROFILE}.json").write_text(json.dumps(report, indent=2))
    for name, par in report.items():
        assert par["semantic_exact"] and par["mask_exact"], name
        assert par["max_abs_diff"] <= 1e-12, name


@pytest.mark.acceptance("B12")
def test_b12_round_trip_and_reattempt(barra_fx, tmp_path):
    fx = barra_fx("base")
    day = use_days(fx)[0]
    res = bh.run(fx, tmp_path / "rt", days=[day], keep_arrays=True)
    rep = res.reports[day.isoformat()]
    ids, vals = bh.committed_values(res, day.isoformat())
    axis_ids = rep.arrays["axis_ids"]
    pos = np.searchsorted(axis_ids, ids)
    assert np.array_equal(axis_ids[pos], ids)
    mem = rep.arrays["residual"][pos]
    assert np.array_equal(vals.view(np.int64)[~np.isnan(vals)], mem.view(np.int64)[~np.isnan(mem)])
    assert np.array_equal(np.isnan(vals), np.isnan(mem))
    lines = (res.store / "receipts.jsonl").read_text()
    again = bh.run(fx, res.store, days=[day])
    assert (res.store / "receipts.jsonl").read_text() == lines         # idempotent retry, nothing re-published
    assert asdict(again.receipts[day.isoformat()]) == asdict(res.receipts[day.isoformat()])
    reg = FamilyRegistry.load(ROOT / "configs" / "families")
    for crash in ("after_stage", "after_publish"):
        store_root = tmp_path / crash
        runner = BarraRunner(path="B3")
        spec = barra_spec(reg, runner, p=SHAPE["p"], m=SHAPE["m"])
        eng = Engine(Catalog(fx, reg), Calendar.from_json(fx / "calendar.json"), Dag((spec,)),
                     OutputStore(store_root, crash_at=crash))
        with pytest.raises(InjectedCrash):
            eng.run("barra_residual", day)
        assert OutputStore(store_root).receipts() == [] and OutputStore(store_root).visible_files() == set()
        retry = bh.run(fx, store_root, days=[day])
        assert retry.receipts[day.isoformat()].status == Status.FRESH
        assert compare_stores(store_root, res.store)["bitwise_equal"]


@pytest.mark.acceptance("B10", variant="basis_identity_across_inputs")
def test_b10_one_runner_never_reuses_a_basis_across_inputs(barra_fx, tmp_path):
    from quant_engine.api import Reason, Refusal
    reg = FamilyRegistry.load(ROOT / "configs" / "families")
    base, rankdef = barra_fx("base"), barra_fx("rankdef", mask_case="rank_deficient")
    day = use_days(base)[0]
    shared = BarraRunner(path="B3")

    def run(fx, runner, out):
        eng = Engine(Catalog(fx, reg), Calendar.from_json(fx / "calendar.json"),
                     Dag((barra_spec(reg, runner, p=SHAPE["p"], m=SHAPE["m"]),)), OutputStore(out))
        eng.run("barra_residual", day)
        return out
    run(base, shared, tmp_path / "a")
    shared_out = run(rankdef, shared, tmp_path / "b")
    fresh_out = run(rankdef, BarraRunner(path="B3"), tmp_path / "c")
    assert shared.basis_builds == 2
    assert compare_stores(shared_out, fresh_out)["bitwise_equal"]
    same_label = shutil.copytree(rankdef, tmp_path / "other" / "base")   # same snapshot label, other content
    with pytest.raises(Refusal) as err:
        run(same_label, shared, tmp_path / "d")
    assert err.value.reason == Reason.CONTENT_CONFLICT


@pytest.mark.acceptance("B07", variant="route_artifact")
def test_b07_column_routes_committed_with_the_output(barra_fx, tmp_path):
    res = bh.run(barra_fx("empty", mask_case="empty"), tmp_path / "e")
    store = OutputStore(res.store)
    arts = {r.use_day: r for r in store.receipts("barra_route")}
    assert set(arts) == {d for d, r in res.receipts.items() if r.status in (Status.FRESH, Status.QUARANTINED)}
    for day, rep in res.reports.items():
        frame = store.read(arts[day])
        assert frame["route"].to_list() == [c["route"] for c in rep.columns]
        assert "EMPTY" in frame["route"].to_list()
        assert arts[day].diagnostics["basis_identity"] == rep.basis_identity
    again = bh.run(barra_fx("empty", mask_case="empty"), res.store)        # idempotent retry
    assert len(OutputStore(again.store).receipts("barra_route")) == len(arts)
