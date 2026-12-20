"""Compare two committed alpha stores by logical key."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..api import OutputStore, frames_identical
from ..records import Receipt, semantic_version


def semantic_row(receipt: Receipt, *, across_paths: bool = False) -> dict:
    """Compare hydrated contracts across inline and referenced storage formats."""
    row = asdict(receipt)
    for field in ("commit_seq", "path", "spec_ref"):
        del row[field]
    if across_paths:
        del row["operator_version"]
    elif receipt.kind == "alpha":
        row["operator_version"] = semantic_version(receipt.operator_version)
    return row


def compare_stores(a: Path, b: Path, *, across_paths: bool = False) -> dict:
    """Compare provenance, masks and values, optionally ignoring the operator version."""
    left, right = OutputStore(a), OutputStore(b)
    sa = {r.key: r for r in left.receipts("alpha")}
    sb = {r.key: r for r in right.receipts("alpha")}
    semantic = sa.keys() == sb.keys()
    mask = bitwise = True
    max_abs = 0.0
    for key in sorted(set(sa) & set(sb)):
        if semantic_row(sa[key], across_paths=across_paths) != semantic_row(sb[key], across_paths=across_paths):
            semantic = False
        if sa[key].path and sb[key].path:
            fa, fb = left.read(sa[key]), right.read(sb[key])
            if fa.columns != fb.columns or not fa["instrument_id"].equals(fb["instrument_id"]):
                semantic = False
                continue
            va, vb = fa.drop("use_day", "instrument_id").to_numpy(), fb.drop("use_day", "instrument_id").to_numpy()
            if not np.array_equal(np.isnan(va), np.isnan(vb)):
                mask = bitwise = False
                continue
            ok = ~np.isnan(va)
            if ok.any():
                max_abs = max(max_abs, float(np.abs(va[ok] - vb[ok]).max()))
            bitwise &= frames_identical(fa, fb)
        elif bool(sa[key].path) != bool(sb[key].path):
            semantic = False
    return {"receipts": len(sa), "semantic_exact": semantic, "mask_exact": mask, "max_abs_diff": max_abs,
            "bitwise_equal": bool(bitwise and semantic and mask)}
