"""Alpha declarations, taxonomy errors and the Parquet commit boundary."""
import json
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
import yaml

from quant_engine import cli
from quant_engine.access import Alpha, AlphaMetaError, FamilyError, FamilyRegistry, parse_family, parse_meta
from quant_engine.api import Refusal, Status
from quant_engine.utils.columns import physical_frame
from quant_engine.utils.execution import release_engine

from .helpers import DAYS, _multi_day_fixture, engine_for


def _meta(outputs, **kwargs):
    return parse_meta(dict(name="values", version="1", level="L1", outputs=outputs,
                           reads=[{"family": "m/a", "fields": ["x", "y"]}], **kwargs))


class Values(Alpha):
    def compute(self, ctx):
        ctx.emit(ctx.read("m/a", fields=["x", "y"]))


def _engine(tmp_path, outputs):
    root = _multi_day_fixture(tmp_path / "fixture")
    spec = Values(_meta(outputs)).spec(FamilyRegistry.load(root / "families"))
    return engine_for(root, tmp_path / "store", (spec,))


def test_structured_outputs_preserve_names_and_types_on_region_binding(tmp_path):
    simple = _meta(["x", "y"])
    assert simple.outputs == ("x", "y")
    assert all(c.dtype == "float64" and c.nullable for c in simple.columns)
    outputs = [dict(name="x", dtype="float32", unit="shares", semantic="volume", description="Daily volume",
                    tags={"signal_style": "momentum"}), dict(name="y", dtype="int64", nullable=False)]
    meta = _meta(outputs, owner="research", notes="Example", tags={"horizon": ["weekly", "daily", "daily"]})
    assert meta.outputs == simple.outputs
    assert meta.bind_region("JP").columns == meta.columns
    assert meta.tags == {"horizon": ["daily", "weekly"]}
    assert meta.columns[0].tags == {"signal_style": ["momentum"]}
    engine = _engine(tmp_path, outputs)
    try:
        rec = engine.run("values", DAYS[1])
        assert rec.status == Status.FRESH
        frame = engine.store.read(rec)
        assert frame.schema["x"] == pl.Float32 and frame.schema["y"] == pl.Int64
        assert frame["y"].to_list() == [1, 2, 3, 5]
        assert frame["x"].is_nan().sum() == 1
    finally:
        release_engine(engine)


@pytest.mark.parametrize("outputs", [
    [], [1], [""], ["x", {"name": "y"}], [{"name": "x"}, {"name": "x"}],
    [{"name": "instrument_id"}], [{"name": "x__absent"}], [{"dtype": "float64"}],
    [{"name": "x", "dtype": "money"}], [{"name": "x", "nullable": 0}],
    [{"name": "x", "semanti": "typo"}], [{"name": "x", "unit": 5}],
])
def test_refuse_invalid_output_declarations(outputs):
    with pytest.raises(AlphaMetaError, match="outputs"):
        _meta(outputs)


@pytest.mark.parametrize("tags,allowed", [
    ({"mood": "fast"}, "economic_driver"), ({"signal_style": "unknown"}, "momentum"),
    ({"horizon": []}, "daily"), ({"economic_driver": ["trading_flow", "invalid"]}, "earnings_revision"),
    ({"data_source_type": None}, "orderbook_flow"), (["free-form"], "horizon"),
])
def test_group_column_and_cli_validation(tmp_path, capsys, tags, allowed):
    with pytest.raises(AlphaMetaError, match=allowed):
        _meta(["x"], tags=tags)
    with pytest.raises(AlphaMetaError, match=allowed):
        _meta([dict(name="x", tags=tags)])
    raw = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/alpha/check_tiny.yaml").read_text())
    raw["alpha"]["meta"]["outputs"] = [dict(name="x", tags=tags)]
    raw["work_dir"] = str(tmp_path / "work")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert cli.main(["alpha", "check", "-c", str(path), "--dry-run"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert "outputs[0].tags" in error and allowed in error
    assert not (tmp_path / "work").exists()


def test_family_uses_same_source_vocabulary():
    with pytest.raises(FamilyError, match="price_volume"):
        parse_family("market", dict(di_index="day", ii_index="ticker", di_shift_back_days=0,
                                    data_source_type="free-form"))


@pytest.mark.parametrize("dtype,value", [("int64", 2.5), ("int32", 2.0**32), ("bool", 2.0), ("float32", 1e40)])
def test_typed_outputs_refuse_lossy_integers_invalid_booleans_and_overflow(dtype, value):
    binding = {"output_schema": {"x": {"dtype": dtype, "nullable": True}}}
    with pytest.raises(Refusal, match="cannot_represent"):
        physical_frame(pl.DataFrame({"x": [value]}), binding)


@pytest.mark.parametrize("dtype,values", [("bool", [False, True, None]), ("int32", [0, 1, None])])
def test_nullable_integer_and_boolean_encodings(dtype, values):
    binding = {"output_schema": {"x": {"dtype": dtype, "nullable": True}}}
    encoded = physical_frame(pl.DataFrame({"x": [0.0, 1.0, float("nan")]}), binding)
    assert encoded["x"].to_list() == values


@pytest.mark.parametrize("fault", ["wrong_dtype", "missing", "extra", "order", "mark", "key", "footer", "null"])
def test_commit_refuses_entire_batch_on_schema_mismatch(tmp_path, fault):
    engine = _engine(tmp_path, [dict(name="x"), dict(name="y", nullable=False)])
    try:
        _, good = engine.stage_group("values", DAYS[1])
        _, bad = engine.stage_group("values", DAYS[2])
        frame = bad.frame
        changed = {
            "wrong_dtype": frame.with_columns(pl.col("x").cast(pl.Int64, strict=False)),
            "missing": frame.drop("y"),
            "extra": frame.with_columns(pl.lit(2.0).alias("extra")),
            "order": frame.select("use_day", "instrument_id", "y", "x", pl.exclude("use_day", "instrument_id", "x", "y")),
            "mark": frame.with_columns(pl.col("x__filled").cast(pl.Int8)),
            "key": frame.with_columns(pl.col("instrument_id").cast(pl.Int32)),
            "footer": frame.with_columns(pl.col("x").cast(pl.Float32)),
            "null": frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("y")),
        }[fault]
        changed.write_parquet(bad.staging_path)
        if fault != "footer":
            bad = replace(bad, frame=changed)
        with pytest.raises(Refusal, match="schema|non_nullable"):
            engine.store.commit_batch([good, bad])
        assert not engine.store.receipts()
        assert not list(engine.store.root.rglob("*.parquet"))
        assert not (engine.store.root / "specs.jsonl").exists()
        assert not (engine.store.root / "alpha_dictionary.json").exists()
    finally:
        release_engine(engine)


def test_projection_validates_even_unrequested_footer_types(tmp_path):
    engine = _engine(tmp_path, ["x", "y"])
    try:
        receipt = engine.run("values", DAYS[1])
        frame = engine.store.read(receipt)
        frame.with_columns(pl.col("y").cast(pl.Float32)).write_parquet(engine.store.root / receipt.path)
        with pytest.raises(Refusal, match="expected_schema"):
            engine.store.read(receipt, ["x"])
    finally:
        release_engine(engine)
