"""CSV output for benchmark and evaluation tables."""
from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path


def write_csv(path: Path, rows: list[dict], fields: Iterable[str] | None = None, *, extrasaction: str = "raise") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = rows[0].keys() if rows else ["empty"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)
