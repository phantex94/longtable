"""Pure partition key/column decoding, layout deduplication and sparse as-of indexing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
import polars as pl

from ..records import MULTI_VALUE, SPARSE_EVENT, PartitionRef, Reason, Refusal
from ..segmented import SEGMENT_POS, is_segmented
from ..temporal import known_ns as _known_ns
from .family import DataFamily


def day_number(d: date) -> int:
    return int(np.datetime64(d, "D").astype(np.int64))


@dataclass(frozen=True)
class PartitionKeys:
    """Cutoff-independent decoded keys of one partition (Raw ring entry)."""
    ids: np.ndarray          # int64 instrument ids per row, -1 = ticker not listed that day
    econ: np.ndarray         # int64 day numbers of di_index (economic time)
    known: np.ndarray        # int64 ns UTC of known_at per row
    extra: np.ndarray        # int64 [rows, k] dense ranks of the extra key columns (tie-breaker first)
    record: dict | None = None   # multi_value: raw int64 record columns (key, revision, sequence, event ns)


@dataclass(frozen=True)
class Column:
    values: np.ndarray       # float64 per row, null -> NaN
    dtype: str


@dataclass(frozen=True)
class Layout:
    """Legal rows of one partition at one cutoff: known, mapped, de-duplicated on the declared key."""
    token: str               # "all" or "known<=<cutoff>"
    rows: np.ndarray         # int64 row positions in the partition
    ids: np.ndarray          # int64 instrument ids of those rows
    econ: np.ndarray         # int64 day numbers of those rows
    late: int
    sorted_ids: np.ndarray | None = None
    sorted_order: np.ndarray | None = None
    max_known_ns: int | None = None


@dataclass(frozen=True)
class _SortedAsof:
    """Sorted sparse event snapshot reusable across as-of days and axes."""
    ids: np.ndarray
    econ: np.ndarray
    pos: np.ndarray


def _days(series: pl.Series, source: str) -> np.ndarray:
    if series.null_count():
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "null_di": int(series.null_count())})
    dt = series.dtype
    if dt == pl.Date:
        s = series
    elif dt == pl.String:
        if series.len() >= 1 and (series.len() == 1 or (series == series[0]).all()):
            val = day_number(date.fromisoformat(series[0]))
            return np.full(series.len(), val, dtype=np.int64)
        s = series.str.to_date("%Y-%m-%d")
    elif isinstance(dt, pl.Datetime):
        s = series.dt.date()
    elif dt.is_integer():
        if series.len() >= 1 and (series.len() == 1 or (series == series[0]).all()):
            v = int(series[0])
            val = day_number(date(v // 10000, (v // 100) % 100, v % 100))
            return np.full(series.len(), val, dtype=np.int64)
        s = series.cast(pl.String).str.to_date("%Y%m%d")
    else:
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "di_dtype": str(dt)})
    return s.to_numpy().astype("datetime64[D]").astype(np.int64)


def _column(series: pl.Series, source: str, name: str) -> Column:
    dt = series.dtype
    if not (dt.is_numeric() or dt == pl.Boolean):
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "field": name, "non_numeric_dtype": str(dt)})
    try:
        if dt == pl.Float64:
            values = np.ascontiguousarray(series.to_numpy(), dtype=np.float64)
        elif dt.is_integer() and series.null_count() == 0:
            values = np.ascontiguousarray(series.to_numpy(), dtype=np.float64)
        else:
            values = np.ascontiguousarray(series.cast(pl.Float64).fill_null(np.nan).to_numpy(), dtype=np.float64)
    except (pl.exceptions.PolarsError, ValueError) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "field": name, "decode_error": str(exc)}) from exc
    return Column(values, str(dt).lower())


def _key_columns(family: DataFamily) -> tuple[str, ...]:
    """Columns decoded for every partition: di, ii, known_at, extra key columns (+ multi-value record times)."""
    record = (family.event_time, family.sequence) if family.grain == MULTI_VALUE else ()
    return tuple(dict.fromkeys((family.di_index, family.ii_index, family.known_at, *family.key[2:], *record)))


def _record_columns(family: DataFamily, frame: pl.DataFrame) -> dict:
    """Raw int64 record columns of a multi_value partition (exact values, comparable across file days)."""
    out = {}
    for name, col in [(k, k) for k in family.record_key] + [("revision", family.revision), ("sequence", family.sequence)]:
        s = frame[col]
        if s.null_count() or not s.dtype.is_integer():
            raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "record_column": col, "dtype": str(s.dtype),
                                                 "nulls": int(s.null_count()), "rule": "non-null integers"})
        out[name] = s.cast(pl.Int64).to_numpy()
    out["event_ns"] = _known_ns(frame[family.event_time], family.name)
    return out


def _extra_ranks(family: DataFamily, frame: pl.DataFrame) -> np.ndarray:
    """Exact order of the extra key columns as dense int64 ranks (tie-breaker first, then declared order)."""
    names = ([family.tie_breaker] if family.tie_breaker else []) + [c for c in family.key[2:] if c != family.tie_breaker]
    cols = []
    for c in names:
        col = frame[c]
        if col.null_count():
            raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "null_key_column": c})
        cols.append(col.rank("dense").cast(pl.Int64).to_numpy() if col.len() else np.zeros(0, np.int64))
    return np.column_stack(cols).astype(np.int64) if cols else np.zeros((frame.height, 0), np.int64)


def _sanitize_inf(values: np.ndarray, columns: Sequence[str]) -> tuple[np.ndarray, dict[str, int], np.ndarray | None]:
    """Sanitize +/-inf cells to NaN and return per-column counts (zero-copy fast path when finite)."""
    if not values.size:
        return values, {}, None
    inf_mask = np.isinf(values)
    if not inf_mask.any():
        return values, {}, None
    clean = np.array(values, dtype=np.float64, copy=True)
    clean[inf_mask] = np.nan
    counts = inf_mask.sum(axis=0)
    per_col = {col: int(cnt) for col, cnt in zip(columns, counts) if cnt}
    return clean, per_col, inf_mask


def _frame_ids(frame: pl.DataFrame, source: str) -> np.ndarray:
    if is_segmented(frame):                   # multi-value output: unique on (instrument_id, segment_pos)
        if frame.select("instrument_id", SEGMENT_POS).is_duplicated().any():
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "duplicate_segment_rows": True})
        return np.unique(frame["instrument_id"].to_numpy().astype(np.int64))
    ids = frame["instrument_id"].to_numpy().astype(np.int64)
    srt = np.sort(ids)
    if srt.size and (np.diff(srt) == 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": source,
                                             "duplicate_ids": np.unique(srt[1:][np.diff(srt) == 0]).tolist()[:10]})
    return ids


def _match(axis_ids: np.ndarray, ids: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Exact key match: axis position -> rows[j] where ids[j] == axis id, else -1."""
    order = np.argsort(ids, kind="stable")
    return _match_sorted(axis_ids, ids[order], rows, order)


def _match_sorted(axis_ids: np.ndarray, sorted_ids: np.ndarray, rows: np.ndarray,
                  sorted_order: np.ndarray | None = None) -> np.ndarray:
    """Exact key match using a pre-sorted id index (no per-call argsort on daily drift)."""
    if not sorted_ids.size:
        return np.full(axis_ids.size, -1, dtype=np.int64)
    if sorted_ids.size == axis_ids.size and np.array_equal(sorted_ids, axis_ids):
        return rows[sorted_order] if sorted_order is not None else rows.copy()
    pos = np.searchsorted(sorted_ids, axis_ids)
    clipped = np.minimum(pos, sorted_ids.size - 1)
    hit = (pos < sorted_ids.size) & (sorted_ids[clipped] == axis_ids)
    out = np.full(axis_ids.size, -1, dtype=np.int64)
    matched = clipped[hit]
    out[hit] = rows[sorted_order[matched]] if sorted_order is not None else rows[matched]
    return out


def _match_layout(axis_ids: np.ndarray, layout: Layout) -> np.ndarray:
    if layout.sorted_ids is not None:
        return _match_sorted(axis_ids, layout.sorted_ids, layout.rows, layout.sorted_order)
    return _match(axis_ids, layout.ids, layout.rows)


def _legal_rows(family: DataFamily, ref: PartitionRef, keys: PartitionKeys, visible: np.ndarray, token: str,
                late: int) -> Layout:
    rows = np.flatnonzero(visible)
    ids, econ = keys.ids[rows], keys.econ[rows]
    max_known_ns = (int(keys.known.max()) if keys.known.size else -(1 << 62)) if late == 0 else None
    if (ids < 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "unknown_instruments": int((ids < 0).sum()),
                                             "file_day": ref.file_day.isoformat()})
    if family.grain != SPARSE_EVENT and (econ != day_number(ref.file_day)).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "di_mismatch_rows": int((econ != day_number(
            ref.file_day)).sum()), "file_day": ref.file_day.isoformat(), "di_index": family.di_index})
    extra = keys.extra[rows]
    if extra.shape[1] == 0 and family.grain != SPARSE_EVENT:
        if ids.size > 1 and not (ids[1:] > ids[:-1]).all():
            order = np.argsort(ids, kind="stable")
            srt = ids[order]
            if (np.diff(srt) == 0).any():
                dup = np.unique(srt[1:][np.diff(srt) == 0]).tolist()[:10]
                raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "duplicate_ids": dup})
            return Layout(token, rows, ids, econ, late, sorted_ids=srt, sorted_order=order, max_known_ns=max_known_ns)
        return Layout(token, rows, ids, econ, late, sorted_ids=ids, sorted_order=None, max_known_ns=max_known_ns)
    order = np.lexsort(tuple(extra[:, j] for j in reversed(range(extra.shape[1]))) + (ids, econ))
    rows, ids, econ, extra = rows[order], ids[order], econ[order], extra[order]
    same_key = (np.diff(econ) == 0) & (np.diff(ids) == 0)
    same_full = same_key & (np.diff(extra, axis=0) == 0).all(axis=1)
    if same_full.any():                       # refusal only on the full declared key
        dup = np.unique(ids[1:][same_full]).tolist()[:10]
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "duplicate_full_key": dup} if family.event_key
                      else {"source": family.name, "duplicate_ids": dup})
    if family.event_key and family.grain != MULTI_VALUE:   # one event per (di, ii): the highest extra key wins
        keep = np.ones(rows.size, dtype=bool)
        keep[:-1] = ~same_key
        rows, ids, econ = rows[keep], ids[keep], econ[keep]
    if family.grain != SPARSE_EVENT:
        back = np.argsort(rows, kind="stable")      # daily layout keeps file row order
        rows, ids, econ = rows[back], ids[back], econ[back]
        if ids.size > 1 and not (ids[1:] > ids[:-1]).all():
            s_order = np.argsort(ids, kind="stable")
            return Layout(token, rows, ids, econ, late, sorted_ids=ids[s_order], sorted_order=s_order,
                          max_known_ns=max_known_ns)
        return Layout(token, rows, ids, econ, late, sorted_ids=ids, sorted_order=None, max_known_ns=max_known_ns)
    return Layout(token, rows, ids, econ, late, max_known_ns=max_known_ns)


def _build_sorted_asof(refs, layouts) -> _SortedAsof:
    """Sort sparse event rows once by (id, econ, version priority) ascending."""
    if not layouts:
        empty = np.zeros(0, dtype=np.int64)
        return _SortedAsof(empty, empty, empty)
    order = sorted(range(len(refs)), key=lambda k: (refs[k].available_time, refs[k].revision_id))
    priority = {k: r for r, k in enumerate(order)}
    ids = np.concatenate([lay.ids for lay in layouts])
    if not ids.size:
        empty = np.zeros(0, dtype=np.int64)
        return _SortedAsof(empty, empty, empty)
    econ = np.concatenate([lay.econ for lay in layouts])
    rank = np.concatenate([np.full(lay.ids.size, priority[k], dtype=np.int64) for k, lay in enumerate(layouts)])
    srt = np.lexsort((rank, econ, ids))
    return _SortedAsof(ids[srt], econ[srt], srt.astype(np.int64, copy=False))


def _asof_query(axis_ids: np.ndarray, idx: _SortedAsof, asof_days: tuple[date, ...],
                tolerance: int | None, calendar) -> np.ndarray:
    """Resolve backward as-of positions for every as-of day via searchsorted on the sorted index."""
    w, n = len(asof_days), axis_ids.size
    out = np.full((w, n), -1, dtype=np.int64)
    if w == 0 or n == 0 or idx.ids.size == 0:
        return out
    d_nums = [day_number(d) for d in asof_days]
    lo_nums = [
        day_number(calendar.prev_td(d, tolerance))
        if (tolerance is not None and calendar.index(d) >= tolerance)
        else None
        for d in asof_days
    ]
    s_ids, s_econ, s_pos = idx.ids, idx.econ, idx.pos
    a_pos = np.searchsorted(axis_ids, s_ids)
    in_axis = (a_pos < n) & (axis_ids[np.minimum(a_pos, n - 1)] == s_ids)
    if not in_axis.any():
        return out
    f_aidx = a_pos[in_axis]
    f_econ = s_econ[in_axis]
    f_pos = s_pos[in_axis]
    econ_min = min(int(f_econ.min()), min(d_nums))
    econ_max = max(int(f_econ.max()), max(d_nums))
    econ_base = econ_min - 1
    span = np.int64(econ_max - econ_base + 2)
    ckey = f_aidx * span + (f_econ - econ_base)
    axis_base = np.arange(n, dtype=np.int64) * span
    for t, (d_num, lo_num) in enumerate(zip(d_nums, lo_nums)):
        pos = np.searchsorted(ckey, axis_base + (d_num - econ_base), side="right") - 1
        ok = pos >= 0
        if not ok.any():
            continue
        ok_idx = np.flatnonzero(ok)
        p_ok = pos[ok_idx]
        hit = f_aidx[p_ok] == ok_idx
        if lo_num is not None:
            hit &= f_econ[p_ok] >= lo_num
        if hit.any():
            out[t, ok_idx[hit]] = f_pos[p_ok[hit]]
    return out


def _asof(axis_ids, refs, layouts, asof_days, tolerance, calendar) -> np.ndarray:
    """Backward as-of on economic time; on the same economic day the later version (known, revision) wins."""
    if not layouts:
        return np.full((len(asof_days), axis_ids.size), -1, dtype=np.int64)
    return _asof_query(axis_ids, _build_sorted_asof(refs, layouts), asof_days, tolerance, calendar)
