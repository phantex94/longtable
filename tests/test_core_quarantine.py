"""Invalid input is quarantined, never treated as missing; quarantined values are never carried."""
from quant_engine.api import AlphaSpec, Dag, Reason, Status, resolve_training_day

from . import fixtures as fx
from .toy_ops import LINCOMB, barra_l1, engine, registry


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
