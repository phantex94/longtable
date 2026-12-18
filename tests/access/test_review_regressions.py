"""LTQE-7 probes #8, #9 and #22."""
from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import AlphaContext, AlphaMetaError, DataAccess, FrameInput, parse_meta
from quant_engine.api import OutputStore, Refusal, Status, output_frame, read_partition, run_use_day
from quant_engine.segmented import SegmentedBlock

from .helpers import engine_for, probe_meta, tc03
from .tc03_alphas import WindowSum


def test_frame_map_checks_order_even_for_same_lineage(tc03_root):
    _, catalog, calendar = tc03(tc03_root)
    access = DataAccess(catalog, calendar)
    day = calendar.sessions[1]
    for ids in ([1, 2], [2, 1], [2, 1]):
        frame = pl.DataFrame({"instrument_id": ids, "v": np.array(ids) * 10, "v__filled": np.array(ids) == 1})
        inp = FrameInput("f", frame, "same")
        series = AlphaContext(access, [], [inp], calendar.cutoff(day), day).read("f.v")
        np.testing.assert_array_equal(series.vector(), [10, 20])
        np.testing.assert_array_equal(series.filled[0, :, 0], [True, False])
    assert access.maps.stats.builds == 2 and access.maps.stats.hits == 1


@pytest.mark.parametrize("key", ["use_day", "instrument_id", "segment_pos"])
def test_reserved_output_cannot_replace_keys(key):
    day = date(2020, 1, 7)
    with pytest.raises(AlphaMetaError, match="reserved"):
        parse_meta(dict(name="x", version="1", level="L1", outputs=[key], reads=[dict(family="f", fields=["v"])]))
    with pytest.raises(Refusal, match="reserved"):
        output_frame(day, np.array([1, 2]), np.array([[22.], [11.]]), (key,))
    with pytest.raises(Refusal, match="reserved"):
        output_frame(day, np.array([1]), np.array([[22.]]), ("v",), {key: [True]})
    block = SegmentedBlock.build([1], [1], [[22.]], (key,), ("analyst",),
                                 dict(analyst=[1], revision=[1], sequence=[1], event_ns=[0], known_ns=[0], file_day=[0]))
    with pytest.raises(Refusal, match="reserved"):
        block.to_frame(day)


def test_fractional_cutoff_and_bad_time_are_isolated(tmp_path):
    day, di = date(2020, 1, 6), date(2020, 1, 7)
    writer = Writer(tmp_path / "fixture")
    writer.calendar([day, di])
    times = {"ok": ["2020-01-07T08:29:59.999999999+08:00", "2020-01-07T00:30:00Z",
                    "2020-01-07T08:30:00.000000001+08:00", "2020-01-07T08:30:00.001+08:00"],
             "bad": ["bad-time"], "naive": ["2020-01-07T08:30:00"],
             "precision": ["2020-01-07T08:30:00.0000000001+08:00"], "overflow": ["2299-01-07T08:30:00Z"]}
    for name, stamps in times.items():
        writer.family(name, dict(di_index="day", ii_index="instrument_id", di_shift_back_days=0,
                                 instrument_mapping="identity"))
        ids = list(range(1, len(stamps) + 1))
        frame = pl.DataFrame(dict(day=[day] * len(ids), instrument_id=ids, v=ids, available_time=stamps))
        writer.partition(name, day, frame, stamp(day))
    registry, catalog, calendar = tc03(writer.root)
    specs = tuple(WindowSum(probe_meta((name, ("v",), 1), name=name)).spec(registry) for name in times)
    engine = engine_for(writer.root, tmp_path / "store", specs)
    receipts = run_use_day(engine, di)
    assert receipts["ok"].status == Status.FRESH
    assert engine.store.read(receipts["ok"])["instrument_id"].to_list() == [1, 2]
    frame, late = read_partition(catalog, catalog.entries("ok", day)[0], ("v",), calendar.cutoff(di))
    assert frame["instrument_id"].to_list() == [1, 2] and late == 2
    for name in times.keys() - {"ok"}:
        assert receipts[name].status == Status.QUARANTINED
        with pytest.raises(Refusal):
            read_partition(catalog, catalog.entries(name, day)[0], ("v",), calendar.cutoff(di))


def test_workers_cannot_replace_another_preparation_before_commit(tmp_path):
    first, second = OutputStore(tmp_path), OutputStore(tmp_path)
    frame = pl.DataFrame({"gram": [1.0]})
    draft = OutputStore(tmp_path / "seed").put_artifact("daily", "x", "2020-01-07", frame, snapshot="sample",
                                                         diagnostics={"features": ("x",)})
    staged = first.stage(draft, frame)
    other = second.stage(draft, pl.DataFrame({"gram": [2.0]}))
    published = first.commit(staged)
    assert first.read(published).equals(frame)
    with pytest.raises(Refusal, match="content_conflict"):
        second.commit(other)
    assert second.commit(second.stage(draft, frame)).key == published.key
    with pytest.raises(Refusal, match="content_conflict"):
        second.commit(second.stage(replace(draft, diagnostics={"features": ("y",)}), frame))
