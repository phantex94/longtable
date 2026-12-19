"""TC04 M-04 legal empty vs missing partition; M-05 full == incremental == restart == shuffled == Dask blocks."""
from __future__ import annotations

import random
from dataclasses import replace

import dask
import pytest

from mock.tc04 import apply_fault
from quant_engine.eval.access.parity import compare_store
from quant_engine.api import run_use_day
from quant_engine.operators.multivalue.case import GROUPS, case_engine, run_days
from quant_engine.segmented import SegmentedBlock

from . import oracle
from .helpers import frame_of, run_all, universe

EMPTY_INDEX = 12     # mock: every 13th session publishes nothing (committed partition with 0 rows)


@pytest.mark.acceptance("M-04")
def test_m04_zero_active_forecasts_is_fresh_empty_not_fallback(tc04_root, tc04_copy, tmp_path, mv_evidence, P):
    same_day = replace(P, lookback=1, staleness_days=0)   # active = forecasts issued on the latest file day
    cal = oracle.sessions(tc04_root)
    n = len(universe(tc04_root))
    di = cal[EMPTY_INDEX + 1]
    rows, reason = oracle.partition_rows(tc04_root, cal[EMPTY_INDEX], oracle.cutoff(tc04_root, di))
    assert rows == [] and reason is None
    eng = run_all(tc04_root, tmp_path / "empty", same_day, days=cal[EMPTY_INDEX - 1:EMPTY_INDEX + 2])
    r, frame = frame_of(eng, "mv_active", di)
    assert (r.status.value, r.row_count, frame.height) == ("FRESH", 0, 0)
    rd, direct = frame_of(eng, "mv_direct", di)
    assert rd.status.value == "FRESH" and direct.height == n and direct["n"].to_list() == [0.0] * n
    assert direct["mean"].is_nan().all() and direct["mean__absent"].all() and not direct["n__absent"].any()
    ra, agg = frame_of(eng, "mv_agg", di)
    assert ra.status.value == "FRESH" and agg["n"].to_list() == [0.0] * n
    apply_fault(tc04_copy, "missing", EMPTY_INDEX)
    eng2 = run_all(tc04_copy, tmp_path / "missing", same_day, days=cal[EMPTY_INDEX - 1:EMPTY_INDEX + 2])
    m = frame_of(eng2, "mv_active", di)[0]
    assert (m.status.value, m.fallback_reason, m.fallback_depth) == ("FALLBACK", "missing_partition", 1)
    assert m.row_count == frame_of(eng2, "mv_active", cal[EMPTY_INDEX])[0].row_count > 0
    mv_evidence("m04_empty_vs_missing.json", {
        "di": di, "empty": {"status": r.status.value, "rows": r.row_count, "direct_count": direct["n"].to_list()[:3]},
        "missing": {"status": m.status.value, "reason": m.fallback_reason, "depth": m.fallback_depth,
                    "resolved_di": m.resolved_di, "carried_rows": m.row_count}})


def _faulted(root, w: int) -> tuple[str, str]:
    late, missing = w + 9, 2 * w + 10
    apply_fault(root, "late", late)
    apply_fault(root, "missing", missing)
    return f"late@{late}", f"missing@{missing}"


@pytest.mark.acceptance("M-05")
@pytest.mark.slow
def test_m05_every_run_mode_commits_the_same(tc04_copy, tmp_path, mv_evidence, P):
    fixture, faults = tc04_copy, _faulted(tc04_copy, P.lookback)
    days = oracle.sessions(fixture)
    run_all(fixture, tmp_path / "full", P, snapshot="tc04")
    for d in days:                                                    # incremental: a new process state per day
        run_use_day(case_engine(fixture, tmp_path / "incremental", P, snapshot="tc04"), d)
    half = len(days) // 2                                             # restart: stop, new engine, same store
    first = case_engine(fixture, tmp_path / "restart", P, snapshot="tc04")
    for d in days[:half]:
        run_use_day(first, d)
    second = case_engine(fixture, tmp_path / "restart", P, snapshot="tc04")
    for d in days[half - 3:]:                                         # overlap: committed days are reused
        run_use_day(second, d)
    shuffled = case_engine(fixture, tmp_path / "shuffled", P, snapshot="tc04")
    for d in random.Random(5).sample(days, len(days)):
        run_use_day(shuffled, d)
    run_all(fixture, tmp_path / "cache_off", P, snapshot="tc04", cache=False)
    iso = [d.isoformat() for d in days]
    for name, size in (("dask_1day", 1), ("dask_7day", 7)):
        blocks = [iso[i:i + size] for i in range(0, len(iso), size)]
        random.Random(size).shuffle(blocks)
        dask.compute(*[dask.delayed(run_days)(str(fixture), str(tmp_path / name), b, P, "tc04") for b in blocks],
                     scheduler="processes", num_workers=4)
    modes = ["incremental", "restart", "shuffled", "cache_off", "dask_1day", "dask_7day"]
    report = {m: compare_store(tmp_path / "full", tmp_path / m) for m in modes}
    for m, r in report.items():
        assert r["receipts"] == len(days) * len(GROUPS), m
        assert r["semantic_exact"] and r["mask_exact"] and r["bitwise_equal"], (m, r["differences"])
    full = case_engine(fixture, tmp_path / "full", P, snapshot="tc04")
    blocks_equal = 0
    for m in modes:                                                   # segmented block: ids, offsets, values, columns
        other = case_engine(fixture, tmp_path / m, P, snapshot="tc04")
        for d in days:
            fa, fb = frame_of(full, "mv_active", d)[1], frame_of(other, "mv_active", d)[1]
            if fa is None:
                assert fb is None
                continue
            ids = fa["instrument_id"].unique().sort().to_numpy()
            ba = SegmentedBlock.from_frame(fa, P.fields, ids)
            bb = SegmentedBlock.from_frame(fb, P.fields, ids)
            assert ba.identical(bb), (m, d)
            blocks_equal += 1
    mv_evidence("m05_parity.json", {"modes": report, "segmented_blocks_identical": blocks_equal,
                                    "faults": list(faults),
                                    "levels": "semantic_exact (keys, provenance), mask_exact, max_abs_diff "
                                              "(tolerance), bitwise_equal (strict) reported separately"})
