"""Researcher checks and post-compute LongTable projection."""
import json
from datetime import date
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from weakref import ref

import numpy as np
import polars as pl
import pytest
import yaml

from quant_engine import cli
from quant_engine.access import Alpha, AlphaContext, AlphaMeta, ReadDecl, load_alpha, xs_demean
from quant_engine.api import (Calendar, OutputStore, Reason, Receipt, Refusal, Status, open_context,
                              output_frame, project_panel)
from quant_engine.eval.access.workload import _run_span, _use_days, compare_stores_numeric
from quant_engine.eval.access.workload_alphas import make_multi_alpha
from quant_engine.eval.access.workload_fixture import FixtureSpec, build_workload_fixture
from quant_engine.utils.comparison import compare_stores
from tests.access.helpers import EXAMPLE, S5_DAYS, engine_for, example_spec, s5_fixture

CHECK = Path(__file__).resolve().parents[1] / "configs" / "alpha" / "check_tiny.yaml"


def _publish(store, day, ids, status=Status.FRESH, snapshot="base"):
    di = day.isoformat()
    draft = Receipt(output_group="pair", use_day=di, requested_di=di, resolved_di=di, origin_data_day=di,
                    status=status, fallback_depth=0, fallback_reason=None, source_file_days={},
                    source_snapshots=[], cutoff="", parents=[], operator_version="1", model_ref=None,
                    path=None, row_count=0, commit_seq=0, snapshot=snapshot, release_gate=[])
    frame = None
    if ids:
        ids = np.array(ids)
        values = np.column_stack([ids + day.day, np.where(ids == 7, np.nan, -ids)])
        marks = {"a__filled": ids == 3, "a__absent": ids == 3,
                 "b__filled": ids == 5, "b__absent": ids == 1}
        frame = output_frame(day, ids, values, ("a", "b"), marks)
    store.commit(store.stage(draft, frame))


def test_project_panel_exact_scatter_and_provenance(tmp_path):
    store = OutputStore(tmp_path)
    days = tuple(date(2024, 1, d) for d in (5, 2, 3, 4, 8))
    _publish(store, days[0], [7, 3, 1])
    _publish(store, days[1], [1, 5, 7, 9])
    _publish(store, days[3], [], Status.QUARANTINED)
    _publish(store, days[4], [7, 3, 1], Status.FALLBACK)
    tickers = [5, 1, 99, 7, 3, 5]
    panel = project_panel(store, "pair", days, tickers, include_masks=True)
    assert panel.days == days and panel.fields == ("a", "b")
    np.testing.assert_array_equal(panel.tickers, tickers)
    assert panel.values.shape == panel.filled.shape == panel.absent.shape == (5, 6, 2)
    assert panel.values.flags.c_contiguous and panel.values.dtype == np.float64
    assert panel.present.shape == (5, 6)
    assert panel.present.dtype == panel.filled.dtype == panel.absent.dtype == bool
    assert np.isnan(panel.values[2:]).all() and not panel.present[2:].any()
    assert np.isnan(panel.values[:, 2]).all() and not panel.present[:, 2].any()
    for t, day in enumerate(days[:2]):
        receipt = store.receipt("pair", str(day), "base")
        frame = pl.read_parquet(store.root / receipt.path)
        rows = {r["instrument_id"]: r for r in frame.iter_rows(named=True)}
        for i, ticker in enumerate(tickers):
            assert panel.present[t, i] == (ticker in rows)
            row = rows.get(ticker, {})
            for j, field in enumerate(panel.fields):
                np.testing.assert_equal(panel.values[t, i, j], row.get(field, np.nan))
                assert panel.filled[t, i, j] == row.get(field + "__filled", False)
                assert panel.absent[t, i, j] == row.get(field + "__absent", True)


def test_project_panel_snapshots_fields_squeeze_and_memmap(tmp_path):
    day = date(2024, 1, 2)
    store = OutputStore(tmp_path)
    _publish(store, day, [1, 3])
    _publish(store, day, [5, 7], snapshot="revision")
    with pytest.raises(ValueError, match="snapshot"):
        project_panel(store, "pair", [day], [3])
    grid = (store, "pair", [str(day)], [3, 5, 1])
    both = project_panel(*grid, snapshot="base", fields=["b", "a"], squeeze=True)
    np.testing.assert_equal(both, [[[-3, 5], [np.nan, np.nan], [-1, 3]]])
    path = tmp_path / "signal.bin"
    panel = project_panel(*grid, snapshot="revision", fields=["b"], squeeze=True,
                          mmap_path=path, dtype=np.float32, include_masks=True)
    assert isinstance(panel.values, np.memmap) and panel.values.dtype == np.float32
    assert panel.values.shape == (1, 3) and panel.filled.shape == panel.absent.shape == (1, 3, 1)
    np.testing.assert_equal(panel.values, [[np.nan, -5, np.nan]])
    np.testing.assert_equal(np.memmap(path, mode="r", dtype=np.float32), panel.values[0])


def test_live_context(tmp_path):
    root = s5_fixture(tmp_path / "example")
    alpha = EXAMPLE.with_name("example_multi_output.json")
    with open_context(root, alpha, S5_DAYS[-1].isoformat(), snapshot="research", raw_budget_mb=8) as ctx:
        assert isinstance(ctx, AlphaContext)
        access = ref(ctx.access)
        assert ctx.access.raw.budget_bytes == 8 * 2**20
        assert ctx.plan.snapshot == "research" and ctx.data_day == S5_DAYS[1]
        a, b = ctx.align(ctx.read("example/a.value"), ctx.read("example/b.value"),
                         coverage=ctx.params["coverage"], fill_value=ctx.params["fill"])
        assert a.values.shape == (1, 5, 1) and not a.values.flags.writeable
        total = a + b
        np.testing.assert_array_equal(total.last()[:, 0], [10, 22, 33, 4, 50])
        assert xs_demean(total).last().mean() == pytest.approx(0)
    assert access() is None

    with pytest.raises(Refusal) as exc:
        open_context(root, load_alpha(alpha), S5_DAYS[1])
    assert exc.value.reason == Reason.MISSING_PARTITION


def test_context_reads_same_day_committed_parent(tmp_path):
    root = s5_fixture(tmp_path / "example")
    engine = engine_for(root, tmp_path / "store", (example_spec(root),))
    cfg = SimpleNamespace(fixture=root, store=engine.store.root)
    parent = ReadDecl("example_union_sum", ("alpha_001",), kind="alpha")
    child = Alpha(AlphaMeta("child", "1", "L2", ("signal",), (parent,)))
    engine.run(parent.source, S5_DAYS[-1])
    ctx = open_context(cfg, child, S5_DAYS[-1])
    assert not ctx.access.catalog.read_log
    series = ctx.read("example_union_sum.alpha_001")
    np.testing.assert_array_equal(series.last()[:, 0], [10, 22, 33, 4, 50])
    assert series.dates == (S5_DAYS[1],)
    ctx.close()

    with pytest.raises(Refusal) as exc:
        open_context(cfg, child, S5_DAYS[-1], snapshot="uncommitted")
    assert exc.value.reason == Reason.PARENT_DEGRADED


def test_symbol_master_matches_identity_at_5000_tickers(tmp_path):
    group = "b3_vec"
    stores = {}
    for mapping in ("identity", "symbol_master"):
        spec = FixtureSpec(tickers=5000, days=5, backdays=5, instrument_mapping=mapping)
        root = tmp_path / mapping / "fixture"
        build_workload_fixture(root, spec)
        assert (root / "symbol_master.json").is_file() == (mapping == "symbol_master")
        days = _use_days(Calendar.from_json(root / "calendar.json"), spec)
        stores[mapping] = tmp_path / mapping / "store"
        alpha = make_multi_alpha(spec.backdays, name=group)
        run = _run_span(root, stores[mapping], [alpha], days, raw_budget_mb=128, map_budget_mb=64,
                        block_budget_mb=64, block_days=None)
        print(f"{mapping} median {median(run['day_walls_ms']):.2f} ms/day, total {run['total_wall_ms']:.2f} ms")

    a, b = stores["identity"], stores["symbol_master"]
    parity = compare_stores_numeric(a, [group], b, [group], days, root.name, atol=0.0)
    print(f"max_abs_diff={parity['max_abs_diff']}, min_rank_ic={parity['min_rank_ic']}")
    assert parity["parity_ok"] and parity["fresh_compared"] == spec.days
    assert parity["max_abs_diff"] == 0.0
    assert parity["min_rank_ic"] >= 1.0 - 1e-12
    assert compare_stores(a, b)["bitwise_equal"]


def _check(tmp_path, **overrides):
    raw = yaml.safe_load(CHECK.read_text())
    raw.update(work_dir=str(tmp_path / "work"), **overrides)
    config = tmp_path / "check.yaml"
    config.write_text(yaml.safe_dump(raw))
    return ["alpha", "check", "-c", str(config)]


def test_alpha_check_tiny(tmp_path, capsys):
    args = _check(tmp_path)
    assert cli.main(args + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    work = tmp_path / "work"
    assert not work.exists()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert all(s in text for s in ("PIT", "Spearman Rank IC", "inf_sanitized", "layout/map", "write/commit"))
    report = json.loads((work / "alpha_check.json").read_text())
    assert report["ok"] and not report["warnings"]
    assert report["statuses"] == {"FRESH": 5}
    assert report["shared_views"] and report["readonly"]
    assert set(report["equivalence"]) == {"full_vs_incremental", "shared_day_vs_independent"}
    for check in report["equivalence"].values():
        assert check["bitwise_equal"] and check["semantic_exact"] and check["max_abs_diff"] == 0
        assert check["min_rank_ic"] == pytest.approx(1.0)
    assert any(r["late_rows_dropped"] > 0 for r in report["pit"])
    assert any(v.endswith(":r1") for row in report["pit"] for v in row["manifest_versions"])
    assert len(report["stages_ms"]) == 5 and report["stages_ms"]["2023-02-13"]["read_ms"] > 0
    assert report["columns"]["sig_09"]["inf_sanitized"] == 3
    assert report["columns"]["sig_00"]["lag1_autocorr"] is not None
    assert json.loads(next((work / "runs").glob("*.json")).read_text())["config_text"] == Path(args[-1]).read_text()


def test_alpha_check_lints_actual_reads_and_marks(tmp_path, capsys):
    root = s5_fixture(tmp_path / "example")
    target = tmp_path / "signal.json"
    target.write_text(EXAMPLE.read_text())
    target.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Rows(Alpha):
    def compute(self, ctx):
        a = ctx.read('example/a.value')
        ctx.emit_rows(ctx.axis.ids, a.last())
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(target), start=S5_DAYS[-1], end=S5_DAYS[-1],
                  raw_budget_mb=0.0001)
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "emit_rows" in text and "__filled/__absent" in text
    assert "Unused ReadDecl" in text and "example/b.value" in text.split("Unused ReadDecl")[-1]
    assert "example/a.value" not in text.split("Unused ReadDecl")[-1]
    assert "working set" in text and "Recommended raw_budget_mb" in text
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["columns"]["alpha_001"]["observed_pct"] is None
    assert report["working_set"]["estimated_mb"] * 2**20 > 2 * 5 * 2 * 8


def test_alpha_check_refuses_bad_dates_and_reports_nonfresh(tmp_path, capsys):
    assert cli.main(_check(tmp_path, start="2024-01-01") + ["--dry-run"]) == 2
    assert "start" in capsys.readouterr().err
    args = _check(tmp_path, fixture=str(s5_fixture(tmp_path / "example")), alpha=str(EXAMPLE),
                  start=S5_DAYS[1], end=S5_DAYS[2])
    assert cli.main(args) == 1
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["statuses"] == {"UNAVAILABLE": 1, "FRESH": 1}
    assert report["pit"][0]["fallback_reason"]


def test_alpha_check_with_same_day_parent(tmp_path):
    root = s5_fixture(tmp_path / "example")
    child = tmp_path / "child.json"
    child.write_text(json.dumps({"name": "child", "level": "L2", "version": "1", "outputs": ["value"],
                                 "reads": [{"alpha": "example_union_sum", "fields": ["alpha_001"]}]}))
    child.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Child(Alpha):
    def compute(self, ctx):
        ctx.emit(value=ctx.read('example_union_sum.alpha_001'))
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(child), upstream=[str(EXAMPLE)],
                  start=S5_DAYS[-1], end=S5_DAYS[-1])
    assert cli.main(args) == 0
    report = json.loads((tmp_path / "work" / "alpha_check.json").read_text())
    assert report["ok"] and report["pit"][0]["manifest_versions"]
    matrix = project_panel(Path(report["store"]) / "full", "child", [S5_DAYS[-1]], range(1, 6), squeeze=True)
    np.testing.assert_equal(matrix, [[10, 22, 33, 4, 50]])


def test_alpha_check_explains_attempted_shared_mutation(tmp_path, capsys):
    root = s5_fixture(tmp_path / "example")
    target = tmp_path / "mutating.json"
    target.write_text(EXAMPLE.read_text())
    target.with_suffix(".py").write_text("""
from quant_engine.access import Alpha

class Mutating(Alpha):
    def compute(self, ctx):
        ctx.read("example/a.value").values[:] = 0
""")
    args = _check(tmp_path, fixture=str(root), alpha=str(target), start=S5_DAYS[-1], end=S5_DAYS[-1])
    assert cli.main(args) == 2
    assert "read-only shared view" in capsys.readouterr().err
