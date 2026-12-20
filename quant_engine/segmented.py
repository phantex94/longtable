"""Segmented Array (LT-001 §6.1): 0..N values per instrument as values + offsets (CSR).

Rows of axis instrument i are values[offsets[i]:offsets[i + 1]] in canonical
record order (record key, then revision, then sequence); the record columns
(key, revision, times, file day) travel with the values, so nothing is lost.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Callable

import numpy as np
import polars as pl

from .records import RESERVED_OUTPUT_COLUMNS, Reason, Refusal

SEGMENT_POS = "segment_pos"          # committed column: position of a row inside its instrument's segment
KEY_PREFIX = "key."                  # committed record-key columns are named key.<column>
META = ("revision", "sequence", "event_ns", "known_ns", "file_day")   # int64 record columns besides the key
AGGREGATORS = ("count", "mean", "median", "dispersion", "latest")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _day(d: date) -> int:
    return int(np.datetime64(d, "D").astype(np.int64))


@dataclass(frozen=True)
class SegmentedBlock:
    """Multi-value block on one sorted axis: values [M, C], offsets [N + 1], record columns [M]."""
    ids: np.ndarray                  # int64 [N] sorted unique axis ids
    offsets: np.ndarray              # int64 [N + 1], offsets[0] = 0, offsets[-1] = M
    values: np.ndarray               # float64 [M, C], NaN = observed invalid (null field)
    fields: tuple[str, ...]
    key: tuple[str, ...]             # record key columns beyond the instrument (e.g. analyst_id, fiscal_period)
    columns: dict                    # name -> int64 [M]: every key column and every META column

    @classmethod
    def build(cls, axis_ids: np.ndarray, row_ids: np.ndarray, values: np.ndarray, fields: tuple[str, ...],
              key: tuple[str, ...], columns: dict, *, source: str = "segmented") -> SegmentedBlock:
        """Canonical block from loose rows; a row outside the axis or a repeated full record is refused."""
        axis_ids = np.asarray(axis_ids, dtype=np.int64)
        row_ids = np.asarray(row_ids, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64).reshape(row_ids.size, len(fields))
        cols = {k: np.asarray(columns[k], dtype=np.int64) for k in (*key, *META)}
        pos = np.searchsorted(axis_ids, row_ids)
        inside = (pos < axis_ids.size) & (axis_ids[np.minimum(pos, max(axis_ids.size - 1, 0))] == row_ids) \
            if axis_ids.size else np.zeros(row_ids.size, bool)
        if not inside.all():
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "ids_outside_axis":
                                                 np.unique(row_ids[~inside]).tolist()[:10]})
        order = np.lexsort((cols["sequence"], cols["revision"]) + tuple(cols[k] for k in reversed(key)) + (pos,))
        pos = pos[order]
        cols = {k: v[order] for k, v in cols.items()}
        full = np.column_stack([pos] + [cols[k] for k in (*key, "revision")])
        if full.shape[0] > 1 and (np.diff(full, axis=0) == 0).all(axis=1).any():
            dup = (np.diff(full, axis=0) == 0).all(axis=1)
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "duplicate_record_key":
                                                 np.unique(axis_ids[pos[1:][dup]]).tolist()[:10]})
        offsets = np.zeros(axis_ids.size + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(pos, minlength=axis_ids.size))
        return cls(axis_ids, offsets, np.ascontiguousarray(values[order]), tuple(fields), tuple(key), cols)

    # ------------------------------------------------------------------ shape
    @property
    def size(self) -> int:
        return int(self.values.shape[0])

    def counts(self) -> np.ndarray:
        """int64 [N] number of rows per axis instrument (0 = no active value: a legal empty)."""
        return np.diff(self.offsets)

    def row_owner(self) -> np.ndarray:
        """int64 [M] axis position of every row."""
        return np.repeat(np.arange(self.ids.size, dtype=np.int64), self.counts())

    def segment(self, instrument_id: int) -> dict:
        """Rows of one instrument as a dict of arrays (values per field + record columns)."""
        i = int(np.searchsorted(self.ids, instrument_id))
        if i >= self.ids.size or self.ids[i] != instrument_id:
            return {**{f: np.zeros(0) for f in self.fields}, **{k: np.zeros(0, np.int64) for k in self.columns}}
        s = slice(int(self.offsets[i]), int(self.offsets[i + 1]))
        return {**{f: self.values[s, j] for j, f in enumerate(self.fields)},
                **{k: v[s] for k, v in self.columns.items()}}

    def where(self, mask: np.ndarray) -> SegmentedBlock:
        """Keep the rows where mask [M] is True; offsets are rebuilt, order unchanged."""
        mask = np.asarray(mask, dtype=bool)
        offsets = np.zeros_like(self.offsets)
        offsets[1:] = np.cumsum(np.bincount(self.row_owner()[mask], minlength=self.ids.size))
        return SegmentedBlock(self.ids, offsets, self.values[mask], self.fields, self.key,
                              {k: v[mask] for k, v in self.columns.items()})

    def latest_revision(self) -> SegmentedBlock:
        """One row per (instrument, record key): the highest revision (older revisions leave the view only)."""
        owner = self.row_owner()
        same = np.ones(self.size, dtype=bool)
        if self.size:
            nxt = np.column_stack([owner] + [self.columns[k] for k in self.key])
            same[:-1] = ~(np.diff(nxt, axis=0) == 0).all(axis=1)
        return self.where(same)

    def field(self, name: str) -> np.ndarray:
        if name not in self.fields:
            raise Refusal(Reason.INVALID_INPUT, {"segmented": "unknown field", "field": name,
                                                 "fields": list(self.fields)})
        return self.values[:, self.fields.index(name)]

    # ------------------------------------------------------------------ frames
    def to_frame(self, use_day: date) -> pl.DataFrame:
        """LongTable rows: one per value, unique on (instrument_id, segment_pos); 0 rows is a legal empty."""
        reserved = sorted(set(self.fields) & RESERVED_OUTPUT_COLUMNS)
        if reserved:
            raise Refusal(Reason.INVALID_INPUT, {"outputs": list(self.fields), "reserved": reserved})
        owner = self.row_owner()
        start = self.offsets[:-1][owner] if self.size else np.zeros(0, np.int64)
        utc = "UTC"
        return pl.DataFrame({
            "use_day": pl.Series([use_day.isoformat()] * self.size, dtype=pl.String),
            "instrument_id": pl.Series(self.ids[owner], dtype=pl.Int64),
            SEGMENT_POS: pl.Series(np.arange(self.size, dtype=np.int64) - start, dtype=pl.Int64),
            **{KEY_PREFIX + k: pl.Series(self.columns[k], dtype=pl.Int64) for k in self.key},
            "revision": pl.Series(self.columns["revision"], dtype=pl.Int64),
            "sequence": pl.Series(self.columns["sequence"], dtype=pl.Int64),
            "event_time": pl.Series(self.columns["event_ns"], dtype=pl.Int64).cast(pl.Datetime("ns", utc)),
            "known_at": pl.Series(self.columns["known_ns"], dtype=pl.Int64).cast(pl.Datetime("ns", utc)),
            "file_day": pl.Series(self.columns["file_day"].astype("datetime64[D]"), dtype=pl.Date),
            **{f: pl.Series(self.values[:, j], dtype=pl.Float64) for j, f in enumerate(self.fields)}})

    @classmethod
    def from_frame(cls, frame: pl.DataFrame, fields: tuple[str, ...], axis_ids: np.ndarray,
                   *, source: str = "frame") -> SegmentedBlock:
        """Rebuild a committed block (exact inverse of to_frame on the rows' own axis subset)."""
        if not is_segmented(frame):
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "rule": "not a segmented output frame"})
        missing = [f for f in fields if f not in frame.columns]
        if missing:
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "missing_columns": missing})
        key = tuple(c[len(KEY_PREFIX):] for c in frame.columns if c.startswith(KEY_PREFIX))
        cols = {k: frame[KEY_PREFIX + k].to_numpy().astype(np.int64) for k in key}
        cols.update(revision=frame["revision"].to_numpy().astype(np.int64),
                    sequence=frame["sequence"].to_numpy().astype(np.int64),
                    event_ns=frame["event_time"].dt.epoch("ns").to_numpy().astype(np.int64),
                    known_ns=frame["known_at"].dt.epoch("ns").to_numpy().astype(np.int64),
                    file_day=frame["file_day"].to_numpy().astype("datetime64[D]").astype(np.int64))
        values = frame.select(pl.selectors.by_name(fields).cast(pl.Float64)).to_numpy() if fields else \
            np.zeros((frame.height, 0))
        return cls.build(axis_ids, frame["instrument_id"].to_numpy(), values, fields, key, cols, source=source)

    def identical(self, other: SegmentedBlock) -> bool:
        """Bitwise equality of ids, offsets, record columns and values (one canonical NaN)."""
        def bits(a):
            a = np.ascontiguousarray(a, dtype=np.float64).copy()
            a[np.isnan(a)] = np.nan
            return a.view(np.int64)
        return (self.fields == other.fields and self.key == other.key and np.array_equal(self.ids, other.ids)
                and np.array_equal(self.offsets, other.offsets) and np.array_equal(bits(self.values), bits(other.values))
                and all(np.array_equal(self.columns[k], other.columns[k]) for k in self.columns))


def is_segmented(frame: pl.DataFrame) -> bool:
    return SEGMENT_POS in frame.columns


def aggregate(block: SegmentedBlock, how: str | Callable, field: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(values [N], has_rows [N]) of one aggregator over each segment's finite values of `field`.

    count = rows per instrument (0 is a value); mean, median; dispersion = sample std (ddof 1, NaN below 2
    values); latest = value of the most recently known finite row (known_at, then sequence); a callable gets
    the finite values of one segment (ndarray) and returns a float. NaN where no finite value qualifies.
    """
    n = block.ids.size
    counts = block.counts()
    has = counts > 0
    if how == "count":
        return counts.astype(np.float64), np.ones(n, dtype=bool)
    v = block.field(field if field is not None else block.fields[0])
    owner = block.row_owner()
    fin = np.isfinite(v)
    k = np.bincount(owner[fin], minlength=n)
    out = np.full(n, np.nan)
    if how in ("mean", "dispersion"):
        total = np.bincount(owner[fin], weights=v[fin], minlength=n)
        mean = np.divide(total, k, out=np.full(n, np.nan), where=k > 0)
        if how == "mean":
            return mean, has
        dev = (v[fin] - mean[owner[fin]]) ** 2
        ss = np.bincount(owner[fin], weights=dev, minlength=n)
        return np.sqrt(np.divide(ss, k - 1, out=out, where=k > 1)), has
    if how == "median":
        o, x = owner[fin], v[fin]
        srt = np.lexsort((x, o))
        x = x[srt]
        start = np.concatenate([[0], np.cumsum(k)[:-1]])
        ok = k > 0
        lo = start[ok] + (k[ok] - 1) // 2
        hi = start[ok] + k[ok] // 2
        out[ok] = (x[lo] + x[hi]) / 2.0
        return out, has
    if how == "latest":
        o = owner[fin]
        srt = np.lexsort((block.columns["sequence"][fin], block.columns["known_ns"][fin], o))
        last = np.ones(srt.size, dtype=bool)
        last[:-1] = o[srt][1:] != o[srt][:-1]
        out[o[srt][last]] = v[fin][srt][last]
        return out, has
    if callable(how):
        for i in np.flatnonzero(k > 0):
            s = slice(int(block.offsets[i]), int(block.offsets[i + 1]))
            seg = v[s]
            out[i] = float(how(seg[np.isfinite(seg)]))
        return out, has
    raise Refusal(Reason.INVALID_INPUT, {"aggregator": str(how), "allowed": [*AGGREGATORS, "<callable>"]})
