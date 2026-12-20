"""Alpha contracts, linked provenance, and recovery across competing writers and restarts."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier

import pytest

from quant_engine import cli
from quant_engine.access import FamilyRegistry, load_alpha
from quant_engine.api import Dag, OutputStore, Refusal, Status, run_use_day
from quant_engine.storage import InjectedCrash
from quant_engine.utils.execution import release_engine
from tests import fixtures as fx
from tests.access.helpers import EXAMPLE, S5_DAYS, engine_for, s5_fixture
from tests.toy_ops import barra_l1, engine, registry, ridge_dag


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_guide_specs_reads_only_complete_specs(tmp_path, capsys):
    assert cli.main(["guide", "specs"]) == 0
    assert json.loads(capsys.readouterr().out)["topic"] == "specs"
    root = tmp_path / "store"
    args = ["guide", "specs", "--store", str(root)]
    assert cli.main(args) == 2 and not root.exists()
    assert "missing receipts.jsonl" in capsys.readouterr().err
    src = s5_fixture(tmp_path / "input")
    spec = load_alpha(EXAMPLE).spec(FamilyRegistry.load(src / "families"))
    writer = engine_for(src, root, (spec,))
    receipt = writer.run(spec.name, S5_DAYS[-1])
    release_engine(writer)
    ledger = root / "specs.jsonl"
    contract, = rows(ledger)
    with ledger.open("ab") as stream:
        stream.write(b'{"alpha_id":"unfinished')
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["specs"] == [contract] and result["count"] == 1
    assert contract["spec_ref"] == receipt.spec_ref and "run_record" not in result
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*")}


def test_specs_ignore_execution_controls_and_refuse_semantic_edits(tmp_path):
    src = s5_fixture(tmp_path / "fixture")
    store = tmp_path / "store"
    controls = dict(workers=2, topology="contiguous", block_days=1, read_mode="shared_day", raw_budget_mb=8)

    def run(day, options, **changes):
        alpha = load_alpha(EXAMPLE)
        alpha.meta = replace(alpha.meta, params={**alpha.meta.params, **options, **changes})
        spec = alpha.spec(FamilyRegistry.load(src / "families"), options.items())
        eng = engine_for(src, store, (spec,))
        try:
            return eng.run(spec.name, day), eng.kernel_runs
        finally:
            release_engine(eng)

    rec, runs = run(S5_DAYS[-1], controls)
    assert runs and rec.status == Status.FRESH
    spec, = rows(store / "specs.jsonl")
    assert spec["spec_ref"] == rec.spec_ref == rec.alpha_id + ":rev1"
    assert spec["spec_rev"] == 1 and rec.output_group == "example_union_sum"
    assert rec.key == f"alpha:{rec.output_group}:{rec.use_day}:{rec.snapshot}"
    assert not controls.keys() & spec["binding"]["params"].keys()
    assert not controls.keys() & spec["binding"]["context"]["params"].keys()
    assert run(S5_DAYS[-1], {}) == (rec, [])
    for day in S5_DAYS[-1], S5_DAYS[1]:
        with pytest.raises(Refusal, match="binding_mismatch"):
            run(day, {}, fill=9)
    assert len(rows(store / "receipts.jsonl")) == len(rows(store / "specs.jsonl")) == 1


def test_three_levels_reference_only_committed_origins(mock_root, tmp_path):
    src = mock_root("ridge", "timing")
    fresh, carried = fx.sessions(src)[2:4]
    dag = ridge_dag(registry())
    eng = engine(src, tmp_path, dag)
    try:
        first = run_use_day(eng, fresh)
        second = run_use_day(eng, carried)
    finally:
        release_engine(eng)
    specs = rows(tmp_path / "specs.jsonl")
    assert len(specs) == len(dag.order)
    assert specs[-1]["binding"]["dependencies"] == {p: first[p].spec_ref for p in dag["l3"].parents}
    assert all("origin_inputs" not in row["binding"] for row in specs)
    daily = rows(tmp_path / "receipts.jsonl")
    for run in first, second:
        for name in ("l2_a", "l2_b", "l3"):
            row = daily[run[name].commit_seq - 1]
            assert row["parent_refs"] == [
                dict(output_group=p, use_day=str(fresh), status="FRESH", commit_seq=first[p].commit_seq)
                for p in dag[name].parents
            ]
            assert "binding" not in row["diagnostics"]
    assert second["l3"].status == Status.FALLBACK
    assert second["l3"].parents == [f"{p}:{carried}:FALLBACK" for p in dag["l3"].parents]
    reader = OutputStore(tmp_path)
    assert reader.receipt("l3", str(carried), eng.catalog.snapshot) == second["l3"]
    assert reader.receipts() == [*first.values(), *second.values()]


def test_standalone_child_preserves_uncommitted_inputs(mock_root, tmp_path):
    src = mock_root("ridge", "base")
    day = fx.sessions(src)[6]
    dag = ridge_dag(registry())
    first = engine(src, tmp_path, dag)
    try:
        receipt = first.run("l3", day)
    finally:
        release_engine(first)
    line, = rows(tmp_path / "receipts.jsonl")
    assert len(rows(tmp_path / "specs.jsonl")) == 5
    assert all(ref["commit_seq"] is None and ref["windows"] for ref in line["parent_refs"])
    assert "binding" not in line["diagnostics"]
    replay = engine(src, tmp_path, dag)
    try:
        assert replay.run("l3", day) == receipt
        assert not replay.kernel_runs
    finally:
        release_engine(replay)


def test_legacy_and_compact_rows_mix_without_migration(mock_root, tmp_path):
    src = mock_root("barra", "base")
    days = fx.sessions(src)[5:7]
    spec = barra_l1(registry(), lookback=4)
    dag = Dag((spec,))
    prior = engine(src, tmp_path / "previous", dag)
    try:
        original = prior.run(spec.name, days[0])
    finally:
        release_engine(prior)
    legacy = asdict(original)
    for field in ("spec_ref", "decomp_mode", "region", "model_id", "factor_count"):
        legacy.pop(field)
    prefix = (json.dumps(legacy) + "\n").encode()
    store = OutputStore(tmp_path / "mixed")
    store.log.write_bytes(prefix)
    frame = store.root / original.path
    frame.parent.mkdir(parents=True)
    frame.write_bytes((prior.store.root / original.path).read_bytes())
    changed = engine(src, store.root, Dag((replace(spec, outputs=("renamed",)),)))
    try:
        with pytest.raises(Refusal, match="binding_mismatch"):
            changed.run(spec.name, days[1])
        assert store.log.read_bytes() == prefix
    finally:
        release_engine(changed)
    replay = engine(src, store.root, dag)
    try:
        old = replay.run(spec.name, days[0])
        assert old == replace(original, spec_ref=None) and not replay.kernel_runs
        assert not (store.root / "specs.jsonl").exists()
        new = replay.run(spec.name, days[1])
    finally:
        release_engine(replay)
    assert store.log.read_bytes().startswith(prefix)
    assert "windows" in rows(store.log)[1]
    assert store.receipts() == [old, new]
    assert len(rows(store.root / "specs.jsonl")) == 1


def test_durable_spec_before_receipt_and_torn_tails_recover(mock_root, tmp_path):
    src = mock_root("barra", "base")
    days = fx.sessions(src)[5:7]
    spec = barra_l1(registry(), lookback=4)
    dag = Dag((spec,))
    first = engine(src, tmp_path, dag, crash_at="after_specs")
    with pytest.raises(InjectedCrash):
        first.run(spec.name, days[0])
    release_engine(first)
    path = tmp_path / "specs.jsonl"
    saved = path.read_bytes()
    assert saved.endswith(b"\n") and len(saved.splitlines()) == 1
    assert not OutputStore(tmp_path).receipts()
    with path.open("ab") as stream:
        stream.write(b'{"spec_ref":"' + b"x" * 8192)
    log = tmp_path / "receipts.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"output_group":')
    extra = replace(spec, name="another_signal")
    recovered = engine(src, tmp_path, Dag((spec, extra)))
    try:
        committed = run_use_day(recovered, days[0])
        run_use_day(recovered, days[1])
    finally:
        release_engine(recovered)
    assert path.read_bytes().startswith(saved)
    assert len(rows(path)) == 2 and len(rows(log)) == 4
    assert OutputStore(tmp_path).receipts()[:2] == list(committed.values())


@pytest.mark.parametrize("damage", ["missing", "torn", "duplicate", "params", "wrong_ref", "window", "dual_binding"])
def test_refuse_incomplete_or_inconsistent_ledgers(mock_root, tmp_path, damage):
    src = mock_root("barra", "base")
    day = fx.sessions(src)[5]
    spec = barra_l1(registry(), lookback=4)
    dag = Dag((spec,))
    writer = engine(src, tmp_path, dag)
    writer.run(spec.name, day)
    release_engine(writer)
    path = tmp_path / "specs.jsonl"
    line = path.read_bytes()
    if damage in ("missing", "torn", "duplicate"):
        path.write_bytes({"missing": b"", "torn": line[:-1], "duplicate": line * 2}[damage])
    elif damage == "params":
        raw = json.loads(line)
        raw["binding"]["params"]["source"] = "other"
        path.write_text(json.dumps(raw) + "\n")
    else:
        raw = json.loads(writer.store.log.read_text())
        if damage == "wrong_ref":
            raw["spec_ref"] = "DEFAULT/other@1:rev1"
        elif damage == "dual_binding":
            raw["diagnostics"]["binding"] = json.loads(line)["binding"]
        else:
            raw["windows"]["barra/raw_alpha"]["default_rev"] = "r2"
        writer.store.log.write_text(json.dumps(raw) + "\n")
    reader = engine(src, tmp_path, dag)
    try:
        with pytest.raises(Refusal, match="content_conflict"):
            reader.run(spec.name, day)
        assert not reader.kernel_runs
    finally:
        release_engine(reader)


def test_parent_spec_must_match_the_declared_group_even_for_identical_bindings(mock_root, tmp_path):
    src = mock_root("ridge", "base")
    dag = ridge_dag(registry())
    twin = replace(dag["l1_pv"], name="twin")
    eng = engine(src, tmp_path, Dag((twin, *dag.alphas.values())))
    try:
        run_use_day(eng, fx.sessions(src)[6])
    finally:
        release_engine(eng)
    path = tmp_path / "specs.jsonl"
    entries = rows(path)
    child = next(e for e in entries if "/l2_a@" in e["alpha_id"])
    child["binding"]["dependencies"]["l1_pv"] = next(e["spec_ref"] for e in entries if "/twin@" in e["alpha_id"])
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    with pytest.raises(Refusal, match="wrong dependency"):
        OutputStore(tmp_path).receipts()


def test_competing_writers_append_one_contract(mock_root, tmp_path):
    src = mock_root("barra", "base")
    days = fx.sessions(src)[5:7]
    spec = barra_l1(registry(), lookback=4)
    ready = Barrier(2)

    def publish(day):
        worker = engine(src, tmp_path, Dag((spec,)))
        try:
            _, staged = worker.stage_group(spec.name, day)
            ready.wait(timeout=10)
            return worker.store.commit(staged)
        finally:
            release_engine(worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(publish, days))
    assert len(rows(tmp_path / "specs.jsonl")) == 1
    assert OutputStore(tmp_path).receipts() == sorted(receipts, key=lambda rec: rec.commit_seq)


@pytest.mark.parametrize("seq", [0, 1, 5, 99, None])
def test_parent_reference_must_identify_the_exact_prior_commit(mock_root, tmp_path, seq):
    src = mock_root("ridge", "base")
    day = fx.sessions(src)[6]
    dag = ridge_dag(registry())
    eng = engine(src, tmp_path, dag)
    run_use_day(eng, day)
    release_engine(eng)
    log = eng.store.log
    lines = rows(log)
    lines[-1]["parent_refs"][0]["commit_seq"] = seq
    log.write_text("".join(json.dumps(row) + "\n" for row in lines))
    reader = OutputStore(tmp_path)
    with pytest.raises(Refusal, match="content_conflict"):
        reader.receipt("l3", str(day), eng.catalog.snapshot)


def test_missing_spec_cannot_be_recreated_under_visible_receipts(mock_root, tmp_path):
    src = mock_root("barra", "base")
    days = fx.sessions(src)
    spec = barra_l1(registry())
    writer = engine(src, tmp_path, Dag((spec,)))
    writer.run(spec.name, days[1])
    release_engine(writer)
    log = writer.store.log.read_bytes()
    path = tmp_path / "specs.jsonl"
    path.write_bytes(b"")
    changed = replace(spec, outputs=("renamed", "a1"))
    retry = engine(src, tmp_path, Dag((changed,)))
    try:
        with pytest.raises(Refusal, match="content_conflict"):
            retry.run(spec.name, days[2])
        assert not path.read_bytes() and writer.store.log.read_bytes() == log
    finally:
        release_engine(retry)


def test_disposable_index_cannot_invent_a_missing_spec(mock_root, tmp_path):
    src = mock_root("barra", "base")
    spec = barra_l1(registry())
    eng = engine(src, tmp_path, Dag((spec,)))
    try:
        committed = [eng.run(spec.name, day) for day in fx.sessions(src)[1:4]]
    finally:
        release_engine(eng)
    index = tmp_path / ".receipts.idx"
    lines = index.read_text().splitlines(keepends=True)
    lines[1] = lines[1].replace(committed[1].spec_ref, "missing")
    index.write_text("".join(lines))
    assert OutputStore(tmp_path).receipts() == committed


def test_invalid_staged_contract_does_not_publish_any_of_the_batch(mock_root, tmp_path):
    src = mock_root("barra", "base")
    day = fx.sessions(src)[2]
    specs = [barra_l1(registry(), name=name) for name in ("first", "second")]
    eng = engine(src, tmp_path, Dag(specs))
    try:
        first, second = [eng.stage_group(spec.name, day)[1] for spec in specs]
        invalid = replace(second, receipt=replace(second.receipt, diagnostics={}))
        with pytest.raises(Refusal, match="content_conflict"):
            eng.store.commit_batch([first, invalid])
        assert not eng.store.log.read_bytes()
        assert not (tmp_path / "specs.jsonl").exists()
        assert not list(tmp_path.rglob("*.parquet"))
    finally:
        release_engine(eng)


def test_cached_spec_cannot_be_changed_in_place(mock_root, tmp_path):
    src = mock_root("barra", "base")
    day = fx.sessions(src)[1]
    spec = barra_l1(registry())
    eng = engine(src, tmp_path, Dag((spec,)))
    try:
        first = eng.run(spec.name, day)
        assert eng.run(spec.name, day) == first
        path = tmp_path / "specs.jsonl"
        before = path.read_bytes()
        path.write_bytes(before.replace(b'"a0"', b'"a2"'))
        with pytest.raises(Refusal, match="content_conflict"):
            eng.run(spec.name, day)
    finally:
        release_engine(eng)
