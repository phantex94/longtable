"""Projected Parquet reads with row-group pruning and measured bytes (LT-003 §6, A07).

Single-file reads count raw disk bytes through a counting file object; block
scans account exact footer plus projected compressed column-chunk bytes and
row-group counts from each file's Parquet metadata.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from ..records import Reason, Refusal


class CountingFile(io.RawIOBase):
    """Read-only file wrapper counting the bytes handed to the Parquet reader."""

    def __init__(self, handle):
        self.handle = handle
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.handle.seek(offset, whence)

    def tell(self) -> int:
        return self.handle.tell()

    def readinto(self, buffer) -> int:
        got = self.handle.readinto(buffer)
        self.bytes_read += got
        return got


@dataclass
class ScanStats:
    """Measured I/O of one access layer: per open, purpose, columns and bytes."""
    opens: int = 0
    bytes_read: int = 0
    file_bytes: int = 0             # on-disk size of the opened files (what a full read would cost)
    column_chunks: int = 0          # projected columns x row groups read
    row_groups_skipped: int = 0
    rows_decoded: int = 0
    by_purpose: dict = field(default_factory=dict)
    log: list = field(default_factory=list)   # (snapshot_id, purpose, columns, bytes)

    def add(self, snapshot_id: str, purpose: str, columns: tuple[str, ...], nbytes: int, size: int,
            chunks: int, skipped: int, rows: int) -> None:
        self.opens += 1
        self.bytes_read += nbytes
        self.file_bytes += size
        self.column_chunks += chunks
        self.row_groups_skipped += skipped
        self.rows_decoded += rows
        self.by_purpose[purpose] = self.by_purpose.get(purpose, 0) + 1
        self.log.append((snapshot_id, purpose, columns, nbytes))


def _keep_group(meta, index: int, column: str, values: frozenset) -> bool:
    """False only if the row group's min/max statistics prove no requested value is inside."""
    rg = meta.row_group(index)
    for j in range(rg.num_columns):
        col = rg.column(j)
        if col.path_in_schema == column:
            stats = col.statistics
            if stats is None or not stats.has_min_max:
                return True
            return any(stats.min <= v <= stats.max for v in values)
    return True


def read_projected(path: Path, columns: tuple[str, ...], *, snapshot_id: str, purpose: str, stats: ScanStats,
                   key_filter: tuple[str, frozenset] | None = None) -> pl.DataFrame:
    """Read only `columns`; with key_filter (column, values) prune row groups by statistics, then filter rows."""
    size = Path(path).stat().st_size
    with open(path, "rb") as handle:
        counted = CountingFile(handle)
        pf = pq.ParquetFile(counted)
        names = set(pf.schema_arrow.names)
        missing = [c for c in columns if c not in names]
        if missing:
            raise Refusal(Reason.INVALID_INPUT, {"partition": snapshot_id, "missing_columns": missing})
        groups = list(range(pf.metadata.num_row_groups))
        if key_filter is not None:
            groups = [g for g in groups if _keep_group(pf.metadata, g, key_filter[0], key_filter[1])]
        table = pf.read_row_groups(groups, columns=list(columns)) if groups else \
            pf.schema_arrow.empty_table().select(list(columns))
        nbytes = counted.bytes_read
    frame = pl.from_arrow(table)
    if isinstance(frame, pl.Series):
        frame = frame.to_frame()
    if key_filter is not None:
        frame = frame.filter(pl.col(key_filter[0]).is_in(sorted(key_filter[1])))
    stats.add(snapshot_id, purpose, tuple(columns), nbytes, size, len(columns) * len(groups),
              pf.metadata.num_row_groups - len(groups), table.num_rows)
    return frame


@dataclass(frozen=True)
class BlockFileStats:
    """Measured per-file I/O of a projected block scan from Parquet metadata."""
    size: int
    bytes_read: int
    column_chunks: int
    row_groups_skipped: int


def block_file_stats(path: Path, columns: tuple[str, ...],
                     key_filter: tuple[str, frozenset] | None = None) -> BlockFileStats:
    """Measure exact footer + projected compressed column-chunk bytes and row-group counts."""
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as handle:
        meta = pq.read_metadata(handle)
    num_rg = meta.num_row_groups
    groups = list(range(num_rg))
    if key_filter is not None:
        groups = [g for g in groups if _keep_group(meta, g, key_filter[0], key_filter[1])]
    skipped = num_rg - len(groups)
    col_set = set(columns)
    col_bytes = 0
    for g in groups:
        rg = meta.row_group(g)
        for j in range(rg.num_columns):
            col = rg.column(j)
            if col.path_in_schema in col_set:
                col_bytes += col.total_compressed_size
    nbytes = min(size, meta.serialized_size + 12 + col_bytes)
    return BlockFileStats(size=size, bytes_read=nbytes, column_chunks=len(columns) * len(groups),
                          row_groups_skipped=skipped)


def scan_block_parquet(
    paths: list[Path],
    columns: tuple[str, ...],
    *,
    key_filter: tuple[str, frozenset] | None = None,
) -> dict[str, pl.DataFrame]:
    """Batch-read partitions of one Data Family via Polars scan_parquet with column projection and predicate pushdown."""
    unique_paths = list(dict.fromkeys(str(p) for p in paths))
    if not unique_paths:
        return {}
    lf = pl.scan_parquet(unique_paths, include_file_paths="__qe_path")
    if key_filter is not None:
        lf = lf.filter(pl.col(key_filter[0]).is_in(sorted(key_filter[1])))
    lf = lf.select("__qe_path", *columns)
    combined = lf.collect()
    schema = {c: combined.schema[c] for c in columns}
    empty = pl.DataFrame(schema=schema)
    if combined.height == 0:
        return {p: empty for p in unique_paths}
    parts = combined.partition_by("__qe_path", as_dict=True, maintain_order=True, include_key=False)
    return {p: parts.get((p,), empty) for p in unique_paths}
