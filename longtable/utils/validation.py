"""Input validation shared by the runtime and data access layer."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..records import Reason, Refusal


def check_finite(values: np.ndarray, source: str, columns: Sequence[str] | None = None) -> None:
    mask = np.isinf(values)
    if not mask.any():
        return
    evidence: dict[str, Any] = {"source": source, "inf_values": int(mask.sum())}
    if columns is not None:
        if values.ndim >= 2 and values.shape[-1] == len(columns):
            counts = mask.reshape(-1, len(columns)).sum(axis=0)
            bad = {col: int(cnt) for col, cnt in zip(columns, counts) if cnt}
        elif len(columns) == 1:
            bad = {columns[0]: int(mask.sum())}
        else:
            bad = {}
        if bad:
            evidence["inf_columns"] = list(bad)
            evidence["inf_by_column"] = bad
    raise Refusal(Reason.INVALID_INPUT, evidence)
