"""Prove physical pruning with unreadable sibling chunks and an intact Parquet footer."""
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from quant_engine.access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl, load_alpha
from quant_engine.api import Dag, Refusal, Status, open_context
from quant_engine.lifecycle.execution import _preload_alpha_frames
from quant_engine.utils.execution import release_engine

from .helpers import EXAMPLE, S5_DAYS, engine_for, s5_fixture

DAY = S5_DAYS[-1]


class Pair(Alpha):
    def compute(self, ctx):
        raw = ctx.read("example_multi_output.sum_raw")
        ctx.emit(copy=raw, sibling=raw * 2)


class Final(Alpha):
    def compute(self, ctx):
        ctx.emit(result=ctx.read("pair.copy"))


def _alphas(root):
    parent = load_alpha(EXAMPLE.with_name("example_multi_output.json"))
    read = ReadDecl(parent.meta.name, ("sum_raw",), kind="alpha")
    pair = Pair(AlphaMeta("pair", "1", "L2", ("copy", "sibling"), (read, read)))
    final = Final(AlphaMeta("final", "1", "L3", ("result",), (ReadDecl("pair", ("copy",), kind="alpha"),)))
    specs = (parent.spec(FamilyRegistry.load(root / "families")), pair.spec(), final.spec())
    return specs, pair


def _damage_chunks(path, names):
    group = pq.read_metadata(path).row_group(0)
    chunks = {group.column(i).path_in_schema: group.column(i) for i in range(group.num_columns)}
    with path.open("r+b") as stream:
        for name in names:
            chunk = chunks[name]
            stream.seek(chunk.dictionary_page_offset or chunk.data_page_offset)
            stream.write(bytes(chunk.total_compressed_size))
    for name in names:
        with pytest.raises(pl.exceptions.PolarsError):
            pl.scan_parquet(path).select(name).collect()


def test_l2_l3_and_interactive_scan_skip_unreadable_siblings(tmp_path, monkeypatch):
    root = s5_fixture(tmp_path / "input")
    specs, pair = _alphas(root)
    engine = engine_for(root, tmp_path / "out", specs)
    store = engine.store
    scans = []
    scan = pl.scan_parquet

    def trace(path, *args, **kwargs):
        scans.append(Path(path))
        return scan(path, *args, **kwargs)

    try:
        parent = engine.run(specs[0].name, DAY)
        path = store.root / parent.path
        expected = store.read(parent, columns=["sum_raw"])
        assert expected.columns == ["use_day", "instrument_id", "sum_raw", "sum_raw__filled", "sum_raw__absent"]
        _damage_chunks(path, ["sum_z", "sum_z__filled", "sum_z__absent"])
        with monkeypatch.context() as patch:
            patch.setattr(pl, "scan_parquet", trace)
            _preload_alpha_frames(engine, (parent.output_group,), [DAY])
            child = engine.run("pair", DAY)
            assert child.status == Status.FRESH and scans == [path]
            with open_context(dict(fixture=root, store=store), pair, DAY) as ctx:
                assert ctx.read("example_multi_output.sum_raw").last().shape[1] == 1
            assert scans == [path, path]

        path = store.root / child.path
        _damage_chunks(path, ["sibling", "sibling__filled", "sibling__absent"])
        with monkeypatch.context() as patch:
            patch.setattr(pl, "scan_parquet", trace)
            last = engine.run("final", DAY)
            assert last.status == Status.FRESH and scans[-1] == path
        result = store.read(last)
        for suffix in ("", "__filled", "__absent"):
            assert result["result" + suffix].equals(expected["sum_raw" + suffix])
        _damage_chunks(path, ["copy__filled", "copy__absent"])
        assert store.read(child, ["copy"], include_marks=False).columns == ["use_day", "instrument_id", "copy"]
        assert store.read(child, []).columns == ["use_day", "instrument_id"]
        for column in ("not_a_field", "instrument_id", "copy__absent"):
            with pytest.raises(Refusal, match=column):
                store.read(child, [column])
    finally:
        release_engine(engine)


def test_staged_parent_projects_without_copy_or_disk_io(tmp_path, monkeypatch):
    root = s5_fixture(tmp_path / "input")
    specs, _ = _alphas(root)
    engine = engine_for(root, tmp_path / "out", specs)
    try:
        _, staged = engine.stage_group(specs[0].name, DAY)
        monkeypatch.setattr(engine.store, "read", lambda *a, **kw: pytest.fail("read a staged parent from disk"))
        original = engine.data_access().context

        def check_projection(plan, alpha, parents):
            frame = parents[specs[0].name]
            assert frame.columns == ["use_day", "instrument_id", "sum_raw", "sum_raw__filled", "sum_raw__absent"]
            assert np.shares_memory(frame["sum_raw"].to_numpy(), staged.frame["sum_raw"].to_numpy())
            return original(plan, alpha, parents)

        monkeypatch.setattr(engine.access, "context", check_projection)
        _, child = engine.stage_group("pair", DAY)
        assert child.receipt.status == Status.FRESH
        assert "sum_z" in engine._day_frames[specs[0].name, DAY].columns
        engine.store.commit_batch([staged, child])
    finally:
        release_engine(engine)


def test_parent_fields_are_literal_names_in_cache_and_on_disk(tmp_path):
    class Literal(Alpha):
        def compute(self, ctx):
            value = ctx.read("example/a.value")
            ctx.emit(**{name: value for name in self.meta.outputs})

    root = s5_fixture(tmp_path / "input")
    meta = AlphaMeta("literal", "1", "L1", ("*", "^x.*$", "x"), (ReadDecl("example/a", ("value",)),))
    spec = Literal(meta).spec(FamilyRegistry.load(root / "families"))
    engine = engine_for(root, tmp_path / "store", (spec,))
    try:
        _, staged = engine.stage_group(spec.name, DAY)
        cached = engine._load_parent_frame(spec.name, DAY, ("^x.*$", "*"))
        receipt = engine.store.commit(staged)
        projected = engine.store.read(receipt, ["^x.*$", "*"])
        assert cached.equals(projected)
        assert projected.columns == ["use_day", "instrument_id", "^x.*$", "*", "^x.*$__filled",
                                     "^x.*$__absent", "*__filled", "*__absent"]
    finally:
        release_engine(engine)


def test_unknown_parent_field_fails_before_a_scan(tmp_path):
    specs, _ = _alphas(s5_fixture(tmp_path / "input"))
    invalid = Final(AlphaMeta("bad", "1", "L3", ("result",), (ReadDecl("pair", ("missing",), kind="alpha"),)))
    with pytest.raises(Refusal, match="missing_columns"):
        Dag((*specs[:2], invalid.spec()))
