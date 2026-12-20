"""L2 reference families use their own PIT clock alongside same-day parents."""
from dataclasses import replace

import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import Alpha, AlphaMeta, AlphaMetaError, FamilyRegistry, ReadDecl, parse_meta
from quant_engine.api import Dag, Reason, Refusal, Status, open_context, run_use_day
from quant_engine.records import TRAINING_ONLY

from .helpers import DAYS, engine_for


class Signal(Alpha):
    def compute(self, ctx):
        ctx.emit(x=ctx.read("market.x"))


class Combined(Alpha):
    def compute(self, ctx):
        x, risk = ctx.align(ctx.read("signal.x"), ctx.read("risk.r"))
        ctx.emit(y=x + risk)


PARENT = {"alpha": "signal", "fields": ["x"]}
RISK = {"family": "risk", "fields": ["r"], "purpose": "reference_risk"}


def _meta(level="L2", reads=(PARENT, RISK)):
    return parse_meta(dict(name="combined", version="1", level=level, outputs=["y"], reads=reads))


@pytest.mark.parametrize("level,reads", [
    ("L2", [PARENT, dict(RISK, purpose="read")]), ("L2", [RISK]), ("L2", [PARENT, dict(RISK, family="signal")]),
    ("L2", [dict(PARENT, purpose="reference_risk")]), ("L3", [PARENT, RISK]), ("L1", [RISK]),
])
def test_only_l2_may_add_reference_families(level, reads):
    with pytest.raises(AlphaMetaError):
        _meta(level, reads)


def _fixture(root, fault=None):
    writer = Writer(root)
    writer.calendar(DAYS)
    for family, field, lag in (("market", "x", 0), ("risk", "r", 1)):
        writer.family(family, {"di_index": "day", "ii_index": "id", "di_shift_back_days": lag,
                               "instrument_mapping": "identity"})
        for i, d in enumerate(DAYS[:-1]):
            issue = fault if family == "risk" and i == 1 else None
            if issue == "missing" or (family == "market" and i == 2 and fault == "parent"):
                continue
            at = stamp(DAYS[-1]) if issue == "late" else stamp(d)
            frame = pl.DataFrame({"day": [d], "id": [1], field: [(i + 1.0) * (10 if lag else 1)],
                                  "available_time": [at]})
            writer.partition(family, d, frame, at, status="pending" if issue == "pending" else "committed")
    reg = FamilyRegistry.load(root / "families")
    parent = Signal(AlphaMeta("signal", "1", "L1", ("x",), (ReadDecl("market", ("x",)),)))
    return parent.spec(reg), Combined(_meta()).spec(reg)


def test_l2_pit_replay_and_validation(tmp_path):
    root, store = tmp_path / "fixture", tmp_path / "store"
    parent, child = _fixture(root)
    assert child.alpha_offset == 0
    source, = child.sources
    for invalid in (replace(source, purpose="read"), replace(source, grain=TRAINING_ONLY)):
        with pytest.raises(Refusal):
            Dag((parent, replace(child, sources=(invalid,))))
    engine = engine_for(root, store, (parent, child))
    assert engine.run("combined", DAYS[1]).status == Status.UNAVAILABLE
    di = DAYS[2]  # Monday, so both raw shifts cross a weekend.
    receipts = run_use_day(engine, di)
    signal, mixed = receipts["signal"], receipts["combined"]
    assert mixed.status == Status.FRESH
    assert mixed.parents == [f"signal:{di}:FRESH"]
    assert signal.source_file_days == {"market": {"first": str(DAYS[1]), "last": str(DAYS[1]), "count": 1, "rev": "r0"}}
    assert mixed.source_file_days == {"risk": {"first": str(DAYS[0]), "last": str(DAYS[0]), "count": 1, "rev": "r0"}}
    assert "binding" not in mixed.diagnostics and "origin_inputs" not in mixed.diagnostics
    assert (f"risk:{DAYS[0]}:r0", "reference_risk") in engine.catalog.read_log
    assert engine.store.read(mixed)["y"].to_list() == [12.0]
    with open_context(dict(fixture=root, store=store), Combined(_meta()), di) as ctx:
        assert ctx.read("signal.x").last().item() == 2.0
        assert ctx.read("risk.r").file_days == (DAYS[0],)
        assert ctx.read("risk.r").last().item() == 10.0
    replay = engine_for(root, store, (parent, child))
    assert run_use_day(replay, di) == receipts
    assert not replay.kernel_runs


@pytest.mark.parametrize("fault,reason", [
    ("missing", Reason.MISSING_PARTITION), ("late", Reason.NOT_AVAILABLE_AT_CUTOFF),
    ("pending", Reason.NOT_COMMITTED), ("parent", Reason.PARENT_DEGRADED),
])
def test_mixed_l2_carries_whole_output(tmp_path, fault, reason):
    root, store = tmp_path / "fixture", tmp_path / "store"
    specs = _fixture(root, fault)
    engine = engine_for(root, store, specs)
    fresh = run_use_day(engine, DAYS[2])["combined"]
    carried = run_use_day(engine, DAYS[3])["combined"]
    assert (carried.status, carried.fallback_reason, carried.resolved_di) == (Status.FALLBACK, reason, str(DAYS[2]))
    assert carried.source_snapshots == fresh.source_snapshots
    assert carried.source_file_days == fresh.source_file_days
    assert engine.store.read(carried).drop("use_day").equals(engine.store.read(fresh).drop("use_day"))
    assert ("combined", str(DAYS[3])) not in engine.kernel_runs
    assert engine_for(root, store, specs).run("combined", DAYS[3]) == carried
    with pytest.raises(Refusal) as exc:
        open_context(dict(fixture=root, store=store), Combined(_meta()), DAYS[3])
    assert exc.value.reason == reason
