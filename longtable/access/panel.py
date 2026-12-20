"""Append-only daily windows over PIT-selected rows."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .ring import Ring

COLUMN_CHUNK = 256


class RollingDailyPanel:
    """One source and field order, with stable columns and two windows of row space."""

    def __init__(self, window: int, fields: int):
        self.window = window
        self.fields = fields
        self.signature = ()
        self.ids = np.empty(0, dtype=np.int64)
        self.head = 0
        self.nbytes = 0

    def _overlap(self, signature: tuple) -> int:
        """Reuse only an unchanged suffix of the previous PIT window."""
        if not self.signature:
            return 0
        try:
            start = self.signature.index(signature[0])
        except ValueError:
            return 0
        overlap = self.window - start
        return overlap if self.signature[start:] == signature[:overlap] else 0

    def _columns(self, ids: np.ndarray) -> tuple[np.ndarray, slice | np.ndarray]:
        n = min(ids.size, self.ids.size)
        if np.array_equal(ids[:n], self.ids[:n]):
            return (ids if ids.size > n else self.ids), slice(0, ids.size)
        positions = {i: j for j, i in enumerate(self.ids.tolist())}
        columns = np.fromiter((positions.setdefault(i, len(positions)) for i in ids.tolist()),
                              dtype=np.intp, count=ids.size)
        return np.fromiter(positions, dtype=np.int64), columns

    def _allocate(self, capacity: int, keep: int) -> None:
        """Compact into fresh storage so previously returned views remain immutable."""
        shape = (2 * self.window, capacity, self.fields)
        values = np.full(shape, np.nan)
        coverage = np.zeros(shape[:2], dtype=bool)
        valid = np.zeros(shape, dtype=bool)
        if keep:
            rows = slice(self.head - keep, self.head)
            cols = slice(0, self.ids.size)
            values[:keep, cols] = self.values[rows, cols]
            coverage[:keep, cols] = self.key_coverage[rows, cols]
            valid[:keep, cols] = self.observed_valid[rows, cols]
        self.values, self.key_coverage, self.observed_valid = values, coverage, valid
        self.head = keep

    def read(self, ids: np.ndarray, signature: tuple, raw: Ring, gather: Callable):
        """Append entering rows, or return None before allocating beyond the raw budget."""
        keep = self._overlap(signature)
        if keep:
            all_ids, columns = self._columns(ids)
        else:
            all_ids, columns = ids, slice(0, ids.size)
        capacity = ((all_ids.size + COLUMN_CHUNK - 1) // COLUMN_CHUNK) * COLUMN_CHUNK
        cell_bytes = self.fields * (np.dtype(np.float64).itemsize + 1) + 1
        size = 2 * self.window * capacity * cell_bytes + all_ids.nbytes
        entering = self.window - keep
        allocate = not keep or self.head + entering > 2 * self.window or capacity > self.values.shape[1]
        needed = size if allocate else size - self.nbytes
        if needed > raw.remaining_bytes:
            return None

        if entering:
            values, coverage, valid = gather(entering)
            if needed > raw.remaining_bytes:
                return None
        if allocate:
            self._allocate(capacity, self.window if keep else 0)
        if entering:
            rows = slice(self.head, self.head + entering)
            self.values[rows, columns] = values
            self.key_coverage[rows, columns] = coverage
            self.observed_valid[rows, columns] = valid
            self.head += entering
        self.signature, self.ids, self.nbytes = signature, all_ids, size
        rows = slice(self.head - self.window, self.head)
        arrays = (self.values, self.key_coverage, self.observed_valid)
        if isinstance(columns, slice):
            return tuple(a[rows, columns] for a in arrays)
        return tuple(a[rows].take(columns, axis=1) for a in arrays)
