"""Physical columns shared by alpha writers, projected Parquet scans and in-memory parents."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl

from ..records import Reason, Receipt, Refusal
from ..segmented import KEY_PREFIX, SEGMENT_POS

DTYPES = {"float64": pl.Float64, "float32": pl.Float32, "int64": pl.Int64, "int32": pl.Int32, "bool": pl.Boolean}
FILLED_SUFFIX = "__filled"
ABSENT_SUFFIX = "__absent"
MARK_SUFFIXES = (FILLED_SUFFIX, ABSENT_SUFFIX)
KEYS = {"use_day": pl.String, "instrument_id": pl.Int64}
SEGMENT_KEYS = {
    "revision": pl.Int64, "sequence": pl.Int64, "event_time": pl.Datetime("ns", "UTC"),
    "known_at": pl.Datetime("ns", "UTC"), "file_day": pl.Date,
}


def key_schema(schema: Mapping) -> dict:
    """Segmented parents also need the record identity and PIT columns for read_multi."""
    if SEGMENT_POS not in schema:
        return KEYS
    record_keys = {c: pl.Int64 for c in schema if c.startswith(KEY_PREFIX)}
    return {**KEYS, SEGMENT_POS: pl.Int64, **record_keys, **SEGMENT_KEYS}


def physical_frame(frame: pl.DataFrame, binding: dict) -> pl.DataFrame:
    """Encode explicitly typed outputs from the float64 kernel without truncating integers."""
    changes = []
    for name, column in binding.get("output_schema", {}).items():
        dtype = DTYPES[column["dtype"]]
        if dtype == pl.Float64:
            continue
        values = frame[name]
        if dtype == pl.Float32:
            encoded = values.cast(dtype)
            valid = not encoded.is_infinite().any()
        else:
            values = values.fill_nan(None)
            encoded = values.cast(dtype, strict=False)
            valid = encoded.cast(pl.Float64).equals(values)
        if not valid:
            raise Refusal(Reason.INVALID_INPUT, {"column": name, "cannot_represent": column["dtype"]})
        changes.append(encoded)
    return frame.with_columns(changes) if changes else frame


def validate_schema(receipt: Receipt, schema: Mapping, *, reading: bool = False) -> None:
    """Check the complete ordered value schema and admit only matching boolean provenance columns."""
    binding = receipt.diagnostics.get("binding", {})
    outputs = binding.get("outputs")
    if receipt.kind != "alpha" or (not receipt.spec_ref and outputs is None):
        return
    if not outputs:
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "missing": "outputs"})
    columns = binding.get("output_schema", {})
    expected = dict(key_schema(schema))
    if reading and not receipt.row_count and schema.get("use_day") == pl.Null:
        expected["use_day"] = pl.Null  # Historical empty snapshots.
    for name in outputs:
        dtype = columns.get(name, {}).get("dtype", "float64")
        if dtype not in DTYPES or name in expected or name.endswith(MARK_SUFFIXES):
            raise Refusal(Reason.INVALID_INPUT, {"receipt": receipt.key, "column": name, "dtype": dtype})
        expected[name] = DTYPES[dtype]
    for name in outputs:
        for suffix in MARK_SUFFIXES:
            if name + suffix in schema:
                expected[name + suffix] = pl.Boolean
    names = set(outputs)
    if dict(schema) != expected or [c for c in schema if c in names] != list(outputs):
        raise Refusal(Reason.CORRUPT_PARTITION if reading else Reason.INVALID_INPUT,
                      {"receipt": receipt.key, "expected_schema": str(expected), "actual_schema": str(dict(schema))})


def validate_nulls(receipt: Receipt, frame: pl.DataFrame) -> None:
    for name, column in receipt.diagnostics["binding"].get("output_schema", {}).items():
        if not column["nullable"]:
            values = frame[name]
            if values.null_count() or (values.dtype.is_float() and values.is_nan().any()):
                raise Refusal(Reason.INVALID_INPUT, {"receipt": receipt.key, "non_nullable": name})


def projected_columns(schema: Mapping, columns: Sequence[str] | None, include_marks: bool = True) -> list[str]:
    """Select keys, values in requested order and only the corresponding optional marks."""
    if columns is None:
        return [c for c in schema if include_marks or not c.endswith(MARK_SUFFIXES)]
    keys = key_schema(schema)
    if isinstance(columns, str):
        columns = [columns]
    if not isinstance(columns, Sequence) or not all(isinstance(c, str) for c in columns):
        raise Refusal(Reason.INVALID_INPUT, {"columns": "expected a sequence of field names"})
    fields = list(dict.fromkeys(columns))
    missing = [c for c in keys if c not in schema]
    invalid = [c for c in fields if c not in schema or c in keys or c.endswith(MARK_SUFFIXES)]
    if missing or invalid:
        raise Refusal(Reason.INVALID_INPUT, {"missing_columns": missing + invalid})
    marks = [c + suffix for c in fields for suffix in MARK_SUFFIXES if c + suffix in schema] if include_marks else []
    return [*keys, *fields, *marks]
