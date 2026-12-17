"""Exact gather maps from a sorted anchor id axis to source rows.

-1 marks an absent id and is never used as an index (NumPy would take the last row).
"""
from __future__ import annotations

import numpy as np

from .records import Reason, Refusal


def sorted_unique_ids(ids: np.ndarray, *, label: str = "ids") -> np.ndarray:
    """Sorted int64 ids; duplicates are refused, not deduplicated."""
    arr = np.asarray(ids, dtype=np.int64)
    out = np.sort(arr)
    if out.size and (np.diff(out) == 0).any():
        dup = np.unique(out[1:][np.diff(out) == 0]).tolist()
        raise Refusal(Reason.INVALID_INPUT, {"source": label, "duplicate_ids": dup[:10]})
    return out


def gather_map(anchor_ids: np.ndarray, source_ids: np.ndarray, *, label: str = "source") -> np.ndarray:
    """int64 [N_anchor]: row of each anchor id in source_ids, or -1 if absent."""
    anchor = np.asarray(anchor_ids, dtype=np.int64)
    src = np.asarray(source_ids, dtype=np.int64)
    sorted_unique_ids(src, label=label)
    order = np.argsort(src, kind="stable")
    pos = np.searchsorted(src[order], anchor)
    pos_clipped = np.minimum(pos, max(src.size - 1, 0))
    hit = (pos < src.size) & (src[order][pos_clipped] == anchor) if src.size else np.zeros(anchor.size, bool)
    out = np.full(anchor.size, -1, dtype=np.int64)
    out[hit] = order[pos_clipped[hit]]
    return out


def gather(values: np.ndarray, gmap: np.ndarray) -> np.ndarray:
    """values [M, C] -> float64 [N, C] on the anchor axis; absent rows are NaN."""
    vals = np.asarray(values, dtype=np.float64)
    out = np.full((gmap.size, vals.shape[1]), np.nan, dtype=np.float64)
    hit = gmap >= 0
    out[hit] = vals[gmap[hit]]
    return out
