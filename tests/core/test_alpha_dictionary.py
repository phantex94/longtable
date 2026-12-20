"""The live dictionary follows committed partitions and supports metadata-only replay."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from quant_engine import cli
from quant_engine.access import Alpha, FamilyRegistry, parse_meta
from quant_engine.api import OutputStore, Refusal, Status, run_use_day
from quant_engine.storage import InjectedCrash
from quant_engine.utils.execution import release_engine
from tests.access.helpers import DAYS, _multi_day_fixture, engine_for


class Copy(Alpha):
    def compute(self, ctx):
        read, = self.meta.reads
        ctx.emit(ctx.read(read.source, fields=read.fields))


@pytest.fixture
def source(tmp_path):
    root = _multi_day_fixture(tmp_path / "input")
    path = root / "families/m/a.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "data_source_type": "price_volume"}))
    return root


def _dag(root, *, driver="trading_flow", horizon="daily", dtype="float32"):
    columns = [
        dict(name="x", dtype=dtype, unit="shares", semantic="volume", description="Daily volume",
             tags={"economic_driver": driver}),
        dict(name="y", nullable=False),
    ]
    first = parse_meta(dict(name="pair", version="1", level="L1", outputs=columns, owner="research",
                            tags={"economic_driver": "short_interest", "horizon": horizon},
                            reads=[{"family": "m/a", "fields": ["x", "y"]}]))
    second = parse_meta(dict(name="single", version="2", level="L2", outputs=["raw"],
                             tags={"signal_style": "momentum"}, reads=[{"alpha": "pair", "fields": ["x"]}]))
    third = parse_meta(dict(name="final", version="1", level="L3", outputs=["score"],
                            reads=[{"alpha": "single", "fields": ["raw"]}]))
    return Copy(first).spec(FamilyRegistry.load(root / "families")), Copy(second).spec(), Copy(third).spec()


def _read(store):
    return json.loads((store / "alpha_dictionary.json").read_text())


def _publish(source, store, *days):
    engine = engine_for(source, store, _dag(source))
    try:
        for day in days:
            receipts = run_use_day(engine, day)
        return receipts
    finally:
        release_engine(engine)


def test_spans_field_edges_and_selected_tags_across_three_levels(source, tmp_path):
    store = tmp_path / "store"
    receipts = _publish(source, store, DAYS[3], DAYS[1], DAYS[0])
    assert all(r.status == Status.UNAVAILABLE for r in receipts.values())
    first, second, third = (receipts[name].alpha_id for name in ("pair", "single", "final"))
    data = _read(store)
    assert data["commit_seq"] == 9
    assert set(data["groups"]) == {first, second, third}
    assert set(data["fields"]) == {first + ".x", first + ".y", second + ".raw", third + ".score"}
    parent = data["groups"][first]
    assert (parent["region"], parent["level"], parent["owner"], parent["spec_rev"]) == ("DEFAULT", "L1", "research", 1)
    assert parent["parquet_layout"].startswith("alpha/pair/use_day=")
    x = parent["columns"]["x"]
    assert (x["dtype"], x["unit"], x["semantic"], x["description"]) == ("float32", "shares", "volume", "Daily volume")
    assert x["has_marks"] and x["nullable"]
    assert not parent["columns"]["y"]["nullable"]
    assert parent["first_day"] == x["first_day"] == str(DAYS[1])
    assert parent["last_day"] == x["last_day"] == str(DAYS[3])
    assert parent["inherited_tags"] == {"data_source_type": ["price_volume"]}
    expected = {"economic_driver": ["trading_flow"], "horizon": ["daily"], "data_source_type": ["price_volume"]}
    assert x["effective_tags"] == expected
    assert data["fields"][first + ".y"]["effective_tags"]["economic_driver"] == ["short_interest"]
    child = data["groups"][second]
    assert child["declared_tags"] == {"signal_style": ["momentum"]}
    assert child["inherited_tags"] == expected
    assert child["effective_tags"] == {**expected, "signal_style": ["momentum"]}
    assert data["groups"][third]["inherited_tags"] == child["effective_tags"]
    field = data["fields"][third + ".score"]
    assert (field["group"], field["column"], field["level"], field["dtype"]) == (third, "score", "L3", "float64")
    assert field["effective_tags"] == child["effective_tags"]
    assert data["by_tag"]["economic_driver:short_interest"] == sorted([first, first + ".y"])
    assert data["by_tag"]["economic_driver:trading_flow"] == sorted(
        [first + ".x", second, second + ".raw", third, third + ".score"])
    edges = [{"from": first + ".x", "to": second + ".raw"}, {"from": second + ".raw", "to": third + ".score"}]
    specs = [json.loads(line) for line in (store / "specs.jsonl").read_text().splitlines()]
    assert data["field_lineage"] == edges == [edge for row in specs for edge in row["field_lineage"]]
    assert "tags" not in json.dumps(specs) and "price_volume" not in json.dumps(specs)


def test_parent_retag_refreshes_descendants_without_rewriting_history(source, tmp_path):
    store = tmp_path / "store"
    receipts = _publish(source, store, DAYS[1])
    history = [store / name for name in ("receipts.jsonl", "specs.jsonl")] + list(store.rglob("*.parquet"))
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in history}
    engine = engine_for(source, store, _dag(source, driver="labor_market", horizon="weekly")[:1])
    try:
        assert engine.run("pair", DAYS[1]) == receipts["pair"]
        assert not engine.kernel_runs
    finally:
        release_engine(engine)
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in history}
    data = _read(store)
    assert "economic_driver:trading_flow" not in data["by_tag"]
    assert "horizon:daily" not in data["by_tag"]
    assert receipts["final"].alpha_id + ".score" in data["by_tag"]["economic_driver:labor_market"]
    assert data["groups"][receipts["single"].alpha_id]["inherited_tags"]["horizon"] == ["weekly"]
    changed = engine_for(source, store, _dag(source, dtype="float64"))
    try:
        with pytest.raises(Refusal, match="binding_mismatch"):
            changed.run("pair", DAYS[1])
        assert not changed.kernel_runs and data == _read(store)
    finally:
        release_engine(changed)


def test_reclassifying_family_updates_only_the_dictionary(source, tmp_path):
    store = tmp_path / "store"
    prior = _publish(source, store, DAYS[1])
    path = source / "families/m/a.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "data_source_type": "orderbook_flow"}))
    engine = engine_for(source, store, _dag(source))
    try:
        assert engine.run("final", DAYS[1]) == prior["final"]
        assert not engine.kernel_runs
        data = _read(store)
        assert "data_source_type:price_volume" not in data["by_tag"]
        assert data["by_tag"]["data_source_type:orderbook_flow"] == sorted([*data["groups"], *data["fields"]])
    finally:
        release_engine(engine)


@pytest.mark.parametrize("fault", ["checkpoint", "dtype"])
def test_invalid_dictionary_cannot_advance_either_ledger(source, tmp_path, fault):
    store = tmp_path / "store"
    prior = _publish(source, store, DAYS[1])
    data = _read(store)
    if fault == "checkpoint":
        data["commit_seq"] += 1
    else:
        data["groups"][prior["pair"].alpha_id]["columns"]["x"]["dtype"] = "bool"
    (store / "alpha_dictionary.json").write_text(json.dumps(data))
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    with pytest.raises(Refusal, match="dictionary"):
        _publish(source, store, DAYS[2])
    assert before == {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}


def test_standalone_result_keeps_in_memory_lineage_without_claiming_partitions(source, tmp_path):
    store = tmp_path / "store"
    engine = engine_for(source, store, _dag(source))
    try:
        last = engine.run("final", DAYS[2])
        assert engine.store.receipts() == [last]
        data = _read(store)
        assert data["groups"][engine.dag["pair"].alpha_id]["first_day"] is None
        assert data["groups"][last.alpha_id]["first_day"] == str(DAYS[2])
        assert last.alpha_id in data["by_tag"]["data_source_type:price_volume"]
    finally:
        release_engine(engine)


def test_guide_reads_only_matching_fields_and_groups(source, tmp_path, capsys):
    store = tmp_path / "store"
    args = ["guide", "dictionary", "--store", str(store)]
    assert cli.main(args) == 2 and not store.exists()
    assert "alpha_dictionary.json" in capsys.readouterr().err
    _publish(source, store, DAYS[1])
    before = {p: p.stat().st_mtime_ns for p in store.rglob("*")}
    data = _read(store)
    assert cli.main(args) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["groups"] == data["groups"] and full["by_tag"] == data["by_tag"]
    assert "run_record" not in full
    assert cli.main([*args, "--tag", "economic_driver=trading_flow"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matches"] == data["by_tag"]["economic_driver:trading_flow"]
    assert set(result["groups"]) | set(result["fields"]) == set(result["matches"])
    assert cli.main([*args, "--tag", "horizon=annual"]) == 0
    assert json.loads(capsys.readouterr().out)["matches"] == []
    for bad in ("typo", "horizon=forever", "sector=unknown"):
        assert cli.main([*args, "--tag", bad]) == 2
        assert "--tag" in capsys.readouterr().err
    assert before == {p: p.stat().st_mtime_ns for p in store.rglob("*")}


def test_index_recovery_after_interrupted_atomic_replace(source, tmp_path, monkeypatch):
    store = tmp_path / "store"
    _publish(source, store, DAYS[1])
    previous = _read(store)
    replace = os.replace

    def interrupt(src, dst):
        if Path(dst).name == "alpha_dictionary.json":
            assert _read(store) == previous
            assert json.loads(Path(src).read_text())["commit_seq"] == 6
            raise InjectedCrash("before dictionary replace")
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(InjectedCrash):
            _publish(source, store, DAYS[2])
    assert _read(store) == previous and len(OutputStore(store).receipts()) == 6
    replay = engine_for(source, store, _dag(source))
    try:
        rec = replay.run("final", DAYS[2])
        assert not replay.kernel_runs
        assert _read(store)["commit_seq"] == 6
        assert _read(store)["groups"][rec.alpha_id]["last_day"] == str(DAYS[2])
    finally:
        release_engine(replay)


def test_competing_writers_keep_both_spans(source, tmp_path):
    store = tmp_path / "store"
    ready = Barrier(2)

    def commit(day):
        engine = engine_for(source, store, _dag(source))
        try:
            _, staged = engine.stage_group("pair", day)
            ready.wait(timeout=10)
            return engine.store.commit(staged)
        finally:
            release_engine(engine)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, last = pool.map(commit, (DAYS[1], DAYS[3]))
    data = _read(store)
    group = data["groups"][first.alpha_id]
    assert data["commit_seq"] == 2
    assert group["first_day"] == first.use_day and group["last_day"] == last.use_day
