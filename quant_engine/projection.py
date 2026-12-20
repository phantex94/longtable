"""Direct projection of committed scalar alpha partitions onto a research grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq

from .access.context import ABSENT_SUFFIX, FILLED_SUFFIX
from .records import DECOMP_MODES, RESERVED_OUTPUT_COLUMNS, Reason, Refusal, Status
from .segmented import SEGMENT_POS
from .storage import OutputStore


@dataclass(frozen=True)
class ProjectedPanel:
    """Values on the requested grid, with row presence and per-field provenance."""
    values: np.ndarray
    days: tuple[date | str, ...]
    tickers: np.ndarray
    fields: tuple[str, ...]
    present: np.ndarray
    filled: np.ndarray
    absent: np.ndarray


def _fresh_paths(store, group, days, snapshot, infer_fields, decomp_mode):
    def select(receipts):
        if len({r.decomp_mode for r in receipts}) > 1:
            raise Refusal(Reason.CONTENT_CONFLICT, {"group": group, "select": "decomp_mode"})
        return {r.use_day: store.root / r.path for r in receipts if r.status == Status.FRESH and r.path}

    if decomp_mode is not None and decomp_mode not in DECOMP_MODES:
        raise Refusal(Reason.INVALID_INPUT, {"decomp_mode": decomp_mode})
    if snapshot is not None:
        receipts = (store.receipt(group, str(d), snapshot, decomp_mode=decomp_mode) for d in days)
        paths = select([r for r in receipts if r])
        if paths or not infer_fields:
            return paths
    # Recover the schema even if the entire requested range is missing.
    receipts = [r for r in store.receipts("alpha") if r.output_group == group
                and (decomp_mode is None or r.decomp_mode == decomp_mode)
                and (snapshot is None or r.snapshot == snapshot)]
    if len({r.snapshot for r in receipts}) > 1:
        raise ValueError(f"{group} has multiple snapshots, specify snapshot explicitly")
    return select(receipts)


def _matches(ids, tickers):
    """Return matching grid columns and partition rows, preserving repeated tickers."""
    order = None
    if np.any(ids[1:] < ids[:-1]):
        order = np.argsort(ids)
        ids = ids[order]
    pos = np.searchsorted(ids, tickers)
    cols = np.flatnonzero(pos < ids.size)
    cols = cols[ids[pos[cols]] == tickers[cols]]
    rows = pos[cols]
    return cols, rows if order is None else order[rows]


def project_panel(store: OutputStore | Path | str, group: str, days: Sequence[date | str],
                  tickers: Sequence[int], *, fields=None, snapshot=None, dtype=np.float64,
                  mmap_path=None, include_masks=False, squeeze=False, decomp_mode=None) -> np.ndarray | ProjectedPanel:
    """Scatter fresh values in caller order, leaving missing rows and non-fresh days NaN."""
    if not isinstance(store, OutputStore):
        store = OutputStore(store)
    days = tuple(days)
    tickers = np.asarray(tickers, dtype=np.int64)
    paths = _fresh_paths(store, group, days, snapshot, fields is None, decomp_mode)
    if fields is None:
        names = pq.read_schema(next(iter(paths.values()))).names if paths else ()
        fields = tuple(f for f in names if f not in RESERVED_OUTPUT_COLUMNS
                       and not f.endswith((FILLED_SUFFIX, ABSENT_SUFFIX)))
    else:
        fields = (fields,) if isinstance(fields, str) else tuple(fields)

    shape = (len(days), len(tickers), len(fields))
    if mmap_path is None:
        out = np.empty(shape, dtype=dtype)
    else:
        with Path(mmap_path).open("x+b") as handle:
            out = np.memmap(handle, mode="w+", dtype=dtype, shape=shape)
    out.fill(np.nan)
    if include_masks:
        present = np.zeros(shape[:2], dtype=bool)
        filled = np.zeros(shape, dtype=bool)
        absent = np.ones(shape, dtype=bool)
        marks = [(f + suffix, target, j) for j, f in enumerate(fields)
                 for suffix, target in ((FILLED_SUFFIX, filled), (ABSENT_SUFFIX, absent))]

    for t, day in enumerate(days):
        path = paths.get(str(day))
        if path is None:
            continue
        with pq.ParquetFile(path) as partition:
            names = partition.schema_arrow.names
            if SEGMENT_POS in names:
                raise ValueError(f"{group} needs a scalar reduction before projection")
            columns = ["instrument_id", *fields]
            if include_masks:
                columns.extend(name for name, _, _ in marks if name in names)
            table = partition.read(columns=columns)
        cols, rows = _matches(table["instrument_id"].to_numpy(), tickers)
        values = np.column_stack([table[f].to_numpy() for f in fields])
        out[t, cols, :] = values[rows]
        if include_masks:
            present[t, cols] = True
            absent[t, cols, :] = False
            for name, target, j in marks:
                if name in names:
                    target[t, cols, j] = table[name].to_numpy()[rows]

    values = out[..., 0] if squeeze and len(fields) == 1 else out
    if include_masks:
        return ProjectedPanel(values, days, tickers, fields, present, filled, absent)
    return values
