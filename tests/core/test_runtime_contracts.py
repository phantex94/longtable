"""Alignment, quarantine, operator ordering and dependency reuse."""
from dataclasses import replace

import numpy as np
import pytest

from quant_engine.api import (
    AlphaSpec,
    Dag,
    Operator,
    Reason,
    Refusal,
    Status,
    gather,
    gather_map,
    resolve_training_day,
    run_use_day,
)
from quant_engine.runtime import run_operator

from .. import fixtures as fx
from ..fixtures import copy_fixture, sessions, write_partition
from ..toy_ops import LINCOMB, barra_l1, engine, registry, ridge_dag


def test_absent_ids_never_take_the_last_row():
    gmap = gather_map(np.array([1, 5, 9]), np.array([9, 1]))
    assert gmap.tolist() == [1, -1, 0]
    out = gather(np.array([[90.0], [10.0]]), gmap)
    assert out[0, 0] == 10.0 and np.isnan(out[1, 0]) and out[2, 0] == 90.0


def test_empty_source_and_duplicates():
    assert gather_map(np.array([3, 4]), np.array([], dtype=np.int64)).tolist() == [-1, -1]
    with pytest.raises(Refusal):
        gather_map(np.array([1]), np.array([2, 2]))
def _dag():
    l1 = barra_l1(registry())
    l2 = AlphaSpec("l2", "L2", 0, (), ("barra_l1",), ("s",), LINCOMB,
                   (("parents", ("barra_l1",)), ("coef", (1.0, 1.0))))
    return Dag((l1, l2))


def test_invalid_inputs_quarantine_and_children_fall_back(mock_root, tmp_path):
    src = mock_root("barra", "invalid")
    S = fx.sessions(src)
    eng = engine(src, tmp_path / "out", _dag())
    rec = {i: {n: eng.run(n, S[i]) for n in eng.dag.order} for i in range(2, 6)}
    dup, inf = rec[3]["barra_l1"], rec[4]["barra_l1"]          # raw idx 2 duplicate key, idx 3 inf
    assert dup.status == Status.QUARANTINED and dup.row_count == 0
    assert "duplicate_ids" in dup.diagnostics["evidence"]
    assert inf.status == Status.QUARANTINED and "inf_values" in inf.diagnostics["evidence"]
    assert rec[5]["barra_l1"].status == Status.FRESH
    for i, depth in ((3, 1), (4, 2)):  # runtime degradation keeps the chain going like a planned one
        child = rec[i]["l2"]
        assert (child.status, child.fallback_reason, child.resolved_di, child.fallback_depth) == \
            (Status.FALLBACK, Reason.PARENT_DEGRADED.value, S[2].isoformat(), depth)
    # a quarantined feature day is excluded from training
    need = resolve_training_day(S[2], "barra/raw_alpha", "barra/weight", eng.catalog, eng.calendar,
                                eng.calendar.cutoff(S[8]), feature_plans=(eng.planner.resolve("barra_l1", S[3]),))
    assert (need.status, need.reason) == (Status.EXCLUDED, Reason.FEATURE_DEGRADED)


def test_fallback_to_quarantined_day_is_unavailable(mock_root, tmp_path):
    root = fx.copy_fixture(mock_root("barra", "invalid"), tmp_path / "fx")
    S = fx.sessions(root)
    fx.mark_missing(root, "barra/raw_alpha", S[3])
    eng = engine(root, tmp_path / "out", Dag((barra_l1(registry()),)))
    assert eng.run("barra_l1", S[3]).status == Status.QUARANTINED
    r4 = eng.run("barra_l1", S[4])                              # wants to carry the quarantined S[3]
    assert r4.status == Status.UNAVAILABLE and r4.row_count == 0
    assert r4.diagnostics["note"] == "fallback_target_not_fresh"

def test_unsorted_operator_keeps_values_and_marks_with_their_ids():
    def emit(*_):
        return [20, 10], [[200], [100]], {"marks": {"v__filled": [True, False]}}

    result = run_operator(None, Operator("a", "1", emit), {})
    assert result.ids.tolist() == [10, 20]
    assert result.values.ravel().tolist() == [100, 200]
    assert result.diagnostics["marks"]["v__filled"].tolist() == [False, True]


@pytest.mark.parametrize("change", ["version", "params"])
def test_child_refuses_changed_parent_on_compute_and_replay(mock_root, tmp_path, change):
    src = mock_root("ridge", "base")
    day = sessions(src)[5]
    dag = ridge_dag(registry())
    parent = dag["l2_a"]
    if change == "version":
        changed = replace(parent, operator=replace(parent.operator, version="2"))
    else:
        changed = replace(parent, params=(parent.params[0], ("coef", (1.0, -1.0))))
    other = Dag(tuple(changed if a is parent else a for a in dag.alphas.values()))
    first = engine(src, tmp_path, dag)
    first.run(parent.name, day)
    with pytest.raises(Refusal) as err:
        engine(src, tmp_path, other).run("l3", day)
    assert err.value.reason == Reason.CONTENT_CONFLICT
    prior = run_use_day(first, day)["l3"]
    assert engine(src, tmp_path, dag).run("l3", day) == prior
    with pytest.raises(Refusal) as err:
        engine(src, tmp_path, other).run("l3", day)
    assert err.value.reason == Reason.CONTENT_CONFLICT


def test_replay_refuses_new_visible_parent_revision(mock_root, tmp_path):
    src = copy_fixture(mock_root("ridge", "base"), tmp_path / "fixture")
    days = sessions(src)
    dag = ridge_dag(registry())
    out = tmp_path / "out"
    engine(src, out, dag).run("l3", days[5])  # no separately committed parents
    write_partition(src, "ridge/raw/pv", days[4], {"instrument_id": [1], "alpha_000": [1.]},
                    f"{days[5]}T08:00:00+08:00", revision="r9")
    with pytest.raises(Refusal) as err:
        engine(src, out, dag).run("l3", days[5])
    assert err.value.reason == Reason.CONTENT_CONFLICT
