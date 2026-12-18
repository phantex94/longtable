"""LTQE-7 runtime probes for operator ordering and immutable dependency reuse."""
from dataclasses import replace

import pytest

from quant_engine.api import Dag, Operator, Reason, Refusal, run_use_day
from quant_engine.runtime import run_operator

from .fixtures import copy_fixture, sessions, write_partition
from .toy_ops import engine, registry, ridge_dag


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
