"""Unit and parity tests for partition_groups and run_groups_dask (M3.5 alpha-parallel)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

from quant_engine.access.context import DataAccess
from quant_engine.access.family import FamilyRegistry
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore
from quant_engine.eval.access.workload import compare_stores_numeric
from quant_engine.eval.access.workload_alphas import make_heavy_single_alphas
from quant_engine.eval.access.workload_fixture import D1_OHLCV, FixtureSpec, build_workload_fixture
from quant_engine.utils.environment import blas_env
from quant_engine.utils.execution import partition_groups, run_groups, run_groups_dask

from .fixtures import mark_missing, sessions


@dataclass(frozen=True)
class _ChunkEngineFactory:
    """Picklable factory constructing an Engine for the requested alpha chunk."""
    fixture_root: str
    store_root: str
    backdays: int
    total: int
    prefix: str = "t_heavy"

    def __call__(self, chunk: tuple[str, ...]) -> Engine:
        all_alphas = make_heavy_single_alphas(self.total, self.backdays, prefix=self.prefix)
        by_name = {a.meta.name: a for a in all_alphas}
        alphas = [by_name[g] for g in chunk]
        root = Path(self.fixture_root)
        reg = FamilyRegistry.load(root / "families")
        cat = Catalog(root, reg)
        cal = Calendar.from_json(root / "calendar.json")
        return Engine(cat, cal, Dag(tuple(a.spec(reg) for a in alphas)),
                      OutputStore(Path(self.store_root)), access=DataAccess(cat, cal, registry=reg))


@dataclass(frozen=True)
class _ZeroArgEngineFactory:
    """Picklable zero-arg factory constructing an Engine with all groups in its DAG."""
    fixture_root: str
    store_root: str
    backdays: int
    total: int
    prefix: str = "t_heavy"

    def __call__(self) -> Engine:
        alphas = make_heavy_single_alphas(self.total, self.backdays, prefix=self.prefix)
        root = Path(self.fixture_root)
        reg = FamilyRegistry.load(root / "families")
        cat = Catalog(root, reg)
        cal = Calendar.from_json(root / "calendar.json")
        return Engine(cat, cal, Dag(tuple(a.spec(reg) for a in alphas)),
                      OutputStore(Path(self.store_root)), access=DataAccess(cat, cal, registry=reg))


def test_partition_groups_invariants():
    groups = tuple(f"alpha_{i:02d}" for i in range(10))
    for chunks in (1, 2, 3, 4, 7, 10, 15):
        parts = partition_groups(groups, chunks)
        assert parts == partition_groups(groups, chunks)  # deterministic
        assert len(parts) == min(chunks, len(groups))
        assert all(len(p) > 0 for p in parts)
        sizes = [len(p) for p in parts]
        assert max(sizes) - min(sizes) <= 1
        assert tuple(g for p in parts for g in p) == groups

    assert partition_groups([], 4) == ()
    for bad in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError, match="chunks"):
            partition_groups(groups, bad)  # type: ignore[arg-type]


def test_dask_fallback_concurrent_writers_and_reuse(tmp_path, capfd):
    from dask.distributed import Client, LocalCluster

    fixture, store = tmp_path / "fault", tmp_path / "outputs"
    spec = FixtureSpec(tickers=80, days=8, backdays=6, events_per_day_min=10, events_per_day_max=20)
    build_workload_fixture(fixture, spec)
    days = sessions(fixture)[spec.backdays + 1:spec.backdays + 1 + spec.days]
    mark_missing(fixture, D1_OHLCV, days[-3])
    factory = _ChunkEngineFactory(str(fixture), str(store), spec.backdays, 4)
    groups = tuple(a.meta.name for a in make_heavy_single_alphas(4, spec.backdays, prefix=factory.prefix))
    with LocalCluster(n_workers=2, threads_per_worker=1, processes=True, env=blas_env(1),
                      dashboard_address=None) as cluster, Client(cluster) as client:
        result = run_groups_dask(client, factory, groups, days[-3:], chunks=2)
        assert result["tasks"] == 2
        assert result["status_counts"]["FALLBACK"] == 8
        assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 8
        data = (store / "fallback.jsonl").read_bytes()
        events = [json.loads(line) for line in data.splitlines()]
        assert len(events) == 8
        assert {(e["output_group"], e["requested_di"], e["snapshot"]) for e in events} == {
            (g, d.isoformat(), fixture.name) for g in groups for d in days[-2:]}
        replay = run_groups_dask(client, factory, groups, days[-3:], chunks=2)
        assert replay["statuses"] == result["statuses"]
        assert (store / "fallback.jsonl").read_bytes() == data
        stderr = capfd.readouterr().err
        assert "WARNING | FALLBACK" not in stderr
        assert stderr.count("FALLBACK reuse") == 1 and "FALLBACK reuse count=8" in stderr


def test_run_groups_dask_parity_1d_and_multiday(tmp_path):
    from dask.distributed import Client, LocalCluster

    spec = FixtureSpec(tickers=80, days=8, backdays=6, seed=91, events_per_day_min=10,
                       events_per_day_max=20, late_row_rate=0.03, d2_zero_vol_days=1)
    fx_root = tmp_path / "fx"
    build_workload_fixture(fx_root, spec)
    cal = Calendar.from_json(fx_root / "calendar.json")
    use_days = list(cal.sessions[spec.backdays + 1:spec.backdays + 1 + spec.days])
    snap = fx_root.name

    n_alphas = 10
    alphas = make_heavy_single_alphas(n_alphas, spec.backdays, prefix="t_heavy")
    groups = tuple(a.meta.name for a in alphas)

    # Single-process reference on 1 day and 3 days via run_groups
    d1 = use_days[-1]
    d3 = use_days[-3:]
    s_ref_1d = tmp_path / "ref_1d"
    eng_1d = _ZeroArgEngineFactory(str(fx_root), str(s_ref_1d), spec.backdays, n_alphas)()
    res_ref_1d = run_groups(eng_1d, groups, d1, read_mode="shared_day")
    assert all(v == "FRESH" for v in res_ref_1d["statuses"].values())

    s_ref_3d = tmp_path / "ref_3d"
    eng_3d = _ZeroArgEngineFactory(str(fx_root), str(s_ref_3d), spec.backdays, n_alphas)()
    for d in d3:
        r = run_groups(eng_3d, groups, d, read_mode="shared_day")
        assert all(v == "FRESH" for v in r["statuses"].values())

    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None)
    client = Client(cluster)
    try:
        # 1-day: default chunks=None (P=2) vs fine-grained chunks=10 (1 alpha/task)
        s_chunked_1d = tmp_path / "dask_chunked_1d"
        res_chunked_1d = run_groups_dask(
            client, _ChunkEngineFactory(str(fx_root), str(s_chunked_1d), spec.backdays, n_alphas),
            groups, d1, chunks=None, read_mode="shared_day",
        )
        assert res_chunked_1d["tasks"] == 2
        assert res_chunked_1d["chunks"] == partition_groups(groups, 2)
        assert res_chunked_1d["status_counts"]["FRESH"] == n_alphas

        s_fine_1d = tmp_path / "dask_fine_1d"
        res_fine_1d = run_groups_dask(
            client, _ChunkEngineFactory(str(fx_root), str(s_fine_1d), spec.backdays, n_alphas),
            groups, d1, chunks=n_alphas, read_mode="shared_day",
        )
        assert res_fine_1d["tasks"] == n_alphas
        assert res_fine_1d["status_counts"]["FRESH"] == n_alphas
        assert res_chunked_1d["access_stats"]["opens"] < res_fine_1d["access_stats"]["opens"]
        assert res_chunked_1d["access_stats"]["day_read_hits"] > 0

        for store_path in (s_chunked_1d, s_fine_1d):
            parity = compare_stores_numeric(s_ref_1d, groups, store_path, groups, [d1], snap, atol=1e-12)
            assert parity["parity_ok"] is True
            assert parity["max_abs_diff"] <= 1e-12
            assert parity["min_rank_ic"] is not None and parity["min_rank_ic"] >= 0.999999

        # 3-day short window: default chunks=None (P=2) keeps shared_day + RollingDailyPanel warm
        s_chunked_3d = tmp_path / "dask_chunked_3d"
        res_chunked_3d = run_groups_dask(
            client, _ChunkEngineFactory(str(fx_root), str(s_chunked_3d), spec.backdays, n_alphas),
            groups, d3, chunks=None, read_mode="shared_day",
        )
        assert res_chunked_3d["tasks"] == 2
        assert res_chunked_3d["status_counts"]["FRESH"] == n_alphas * len(d3)
        assert res_chunked_3d["access_stats"]["day_read_hits"] > 0
        assert res_chunked_3d["access_stats"]["panel_rows"] > 0
        parity_3d = compare_stores_numeric(s_ref_3d, groups, s_chunked_3d, groups, d3, snap, atol=1e-12)
        assert parity_3d["parity_ok"] is True
        assert parity_3d["max_abs_diff"] <= 1e-12
        assert parity_3d["min_rank_ic"] is not None and parity_3d["min_rank_ic"] >= 0.999999

        # Zero-arg factory also supported cleanly
        s_zero_1d = tmp_path / "dask_zero_1d"
        res_zero_1d = run_groups_dask(
            client, _ZeroArgEngineFactory(str(fx_root), str(s_zero_1d), spec.backdays, n_alphas),
            groups, d1, chunks=2, read_mode="shared_day",
        )
        assert res_zero_1d["status_counts"]["FRESH"] == n_alphas
        parity_zero = compare_stores_numeric(s_ref_1d, groups, s_zero_1d, groups, [d1], snap, atol=1e-12)
        assert parity_zero["parity_ok"] is True
    finally:
        client.close()
        cluster.close()
