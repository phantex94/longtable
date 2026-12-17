"""Declared trading calendar, DI cutoff and tz-aware time parsing.

Dates move only along declared sessions, never by natural-day arithmetic.
"""
from __future__ import annotations

import json
from bisect import bisect_left
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from .records import Reason, Refusal


def parse_time(text: str) -> datetime:
    """Parse an ISO-8601 timestamp; naive timestamps are refused."""
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise Refusal(Reason.INVALID_INPUT, {"naive_time": text})
    return value


def parse_offset(text: str) -> timezone:
    """'+08:00' -> fixed-offset timezone."""
    sign = -1 if text.startswith("-") else 1
    hours, minutes = text.lstrip("+-").split(":")
    return timezone(sign * timedelta(hours=int(hours), minutes=int(minutes)))


class Calendar:
    """Ordered market sessions plus the decision timezone and cutoff."""

    def __init__(self, sessions: list[date], tz: timezone, cutoff_local: time):
        if sorted(set(sessions)) != list(sessions):
            raise Refusal(Reason.INVALID_INPUT, {"calendar": "sessions not strictly increasing"})
        self.sessions = tuple(sessions)
        self.tz = tz
        self.cutoff_local = cutoff_local
        self._index = {d: i for i, d in enumerate(self.sessions)}

    @classmethod
    def from_json(cls, path: Path) -> Calendar:
        raw = json.loads(Path(path).read_text())
        return cls([date.fromisoformat(s) for s in raw["sessions"]],
                   parse_offset(raw["timezone"]), time.fromisoformat(raw["cutoff_local"]))

    def index(self, d: date) -> int:
        if d not in self._index:
            raise Refusal(Reason.OUTSIDE_CALENDAR, {"date": d.isoformat()})
        return self._index[d]

    def is_session(self, d: date) -> bool:
        return d in self._index

    def prev_td(self, d: date, k: int) -> date:
        """k-th previous session of session d; k=0 returns d."""
        if k < 0:
            raise ValueError("k must be non-negative")
        i = self.index(d) - k
        if i < 0:
            raise Refusal(Reason.OUTSIDE_CALENDAR, {"date": d.isoformat(), "back": k})
        return self.sessions[i]

    def next_td(self, d: date, k: int = 1) -> date:
        i = self.index(d) + k
        if i >= len(self.sessions):
            raise Refusal(Reason.OUTSIDE_CALENDAR, {"date": d.isoformat(), "forward": k})
        return self.sessions[i]

    def sessions_between(self, start: date, end: date) -> tuple[date, ...]:
        """Sessions s with start <= s <= end (inclusive)."""
        lo = bisect_left(self.sessions, start)
        hi = bisect_left(self.sessions, end + timedelta(days=1))
        return self.sessions[lo:hi]

    def cutoff(self, di: date) -> datetime:
        """Decision cutoff of use_day DI: DI at cutoff_local in the calendar timezone."""
        self.index(di)
        return datetime.combine(di, self.cutoff_local, self.tz)
