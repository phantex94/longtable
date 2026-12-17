"""Dated symbol master: ticker string -> stable instrument_id, valid on a given day.

Matching is exact on (ticker, day); there is no positional or nearest match.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from ..records import Reason, Refusal


@dataclass(frozen=True)
class SymbolEntry:
    ticker: str
    instrument_id: int
    valid_from: date
    valid_to: date | None   # inclusive last day; None = still listed


class SymbolMaster:
    """Entries never overlap for one ticker or one instrument on the same day (checked at load)."""

    def __init__(self, entries: list[SymbolEntry]):
        self.entries = tuple(sorted(entries, key=lambda e: (e.ticker, e.valid_from)))
        for key in ("ticker", "instrument_id"):
            groups: dict = {}
            for e in self.entries:
                groups.setdefault(getattr(e, key), []).append(e)
            for k, items in groups.items():
                items.sort(key=lambda e: e.valid_from)
                for a, b in zip(items, items[1:]):
                    if a.valid_to is None or a.valid_to >= b.valid_from:
                        raise Refusal(Reason.INVALID_INPUT, {"symbol_master_overlap": f"{key}={k}"})
        self._by_day: dict[date, dict[str, int]] = {}

    @classmethod
    def load(cls, path: Path | str) -> SymbolMaster:
        raw = json.loads(Path(path).read_text())
        return cls([SymbolEntry(e["ticker"], int(e["instrument_id"]), date.fromisoformat(e["valid_from"]),
                                date.fromisoformat(e["valid_to"]) if e.get("valid_to") else None)
                    for e in raw["entries"]])

    def on(self, day: date) -> dict[str, int]:
        """ticker -> instrument_id of every listing valid on day."""
        if day not in self._by_day:
            self._by_day[day] = {e.ticker: e.instrument_id for e in self.entries
                                 if e.valid_from <= day and (e.valid_to is None or day <= e.valid_to)}
        return self._by_day[day]

    def resolve(self, tickers, day: date) -> np.ndarray:
        """int64 ids of tickers on day; -1 where the ticker is not listed that day."""
        table = self.on(day)
        return np.fromiter((table.get(t, -1) for t in tickers), dtype=np.int64, count=len(tickers))

    def universe(self, day: date) -> np.ndarray:
        """Sorted instrument ids listed on day."""
        return np.sort(np.fromiter(self.on(day).values(), dtype=np.int64))
