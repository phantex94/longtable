"""Compare two committed alpha stores by logical key."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..api import OutputStore, frames_identical

VOLATILE = ("commit_seq", "path")


def compare_stores(a: Path, b: Path, *, across_paths: bool = False) -> dict:
    """Compare provenance, masks and values, optionally ignoring the operator version."""
    volatile = VOLATILE + (("operator_version", "spec_rev") if across_paths else ())
    store_a, store_b = OutputStore(a), OutputStore(b)
    sa = {r.key: r for r in store_a.receipts("alpha")}
    sb = {r.key: r for r in store_b.receipts("alpha")}
    semantic = sa.keys() == sb.keys()
    mask = bitwise = True
    max_abs = 0.0
    for key in sorted(set(sa) & set(sb)):
        ra, rb = asdict(sa[key]), asdict(sb[key])
        if {k: v for k, v in ra.items() if k not in volatile} != {k: v for k, v in rb.items() if k not in volatile}:
            semantic = False
        if not across_paths and store_a.spec(sa[key].output_group, sa[key].spec_rev) != store_b.spec(
                sb[key].output_group, sb[key].spec_rev):
            semantic = False
        if sa[key].path and sb[key].path:
            fa, fb = store_a.read(sa[key]), store_b.read(sb[key])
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
