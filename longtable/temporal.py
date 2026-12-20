"""Declared trading calendar, DI cutoff and tz-aware time parsing.

Dates move only along declared sessions, never by natural-day arithmetic.
"""
from __future__ import annotations

import functools
import json
import re
from bisect import bisect_left
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from .records import Reason, Refusal, RegionSpec

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S%.f%#z"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_SUB_NS_RE = re.compile(r"\.[0-9]{10}")
_FRAC_RE = re.compile(r"\.([0-9]+)")


def to_ns(moment: datetime) -> int:
    return (moment - EPOCH) // timedelta(microseconds=1) * 1000


@functools.lru_cache(maxsize=4096)
def _parse_single_iso_ns(text: str) -> int:
    """Parse one offset-aware ISO-8601 string to int64 UTC nanoseconds without truncating or overflowing."""
    if "T" not in text or "," in text:
        raise ValueError("expected ISO-8601 T separator with dot fraction")
    if _SUB_NS_RE.search(text):
        raise ValueError("precision exceeds nanoseconds")
    m = _FRAC_RE.search(text)
    extra_ns = 0
    clean = text
    if m is not None:
        frac = m.group(1)
        padded = frac.ljust(9, "0")
        extra_ns = int(padded[6:9])
        clean = text[:m.start(1)] + padded[:6] + text[m.end(1):]
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        raise ValueError("naive timestamp")
    ns = (dt - EPOCH) // timedelta(microseconds=1) * 1000 + extra_ns
    if ns < _INT64_MIN or ns > _INT64_MAX:
        raise ValueError("int64 nanosecond overflow")
    return ns


def known_ns(series: pl.Series, source: str) -> np.ndarray:
    """Decode offset-aware row timestamps without truncating late rows onto the cutoff."""
    if series.null_count():
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "null_known_at": int(series.null_count())})
    if series.len() == 0:
        if series.dtype == pl.String or (isinstance(series.dtype, pl.Datetime) and series.dtype.time_zone is not None):
            return np.zeros(0, dtype=np.int64)
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "known_at_dtype": str(series.dtype),
                                             "rule": "tz-aware time or ISO-8601 text with offset"})
    try:
        if series.dtype == pl.String:
            first = series[0]
            if series.len() == 1 or (series == first).all():
                val = _parse_single_iso_ns(first)
                return np.full(series.len(), val, dtype=np.int64)
            if series.str.contains(r"\.[0-9]{10}").any():
                raise Refusal(Reason.INVALID_INPUT, {"source": source, "known_at_precision": "exceeds nanoseconds"})
            s = series.str.to_datetime(TIME_FORMAT, time_unit="ns", time_zone="UTC")
            # Offsets can cross a year boundary. Int64 nanosecond overflow wraps by centuries.
            overflow = (s.dt.year() - series.str.slice(0, 4).cast(pl.Int32)).abs() > 1
        elif isinstance(series.dtype, pl.Datetime) and series.dtype.time_zone is not None:
            s = series.dt.cast_time_unit("ns")
            overflow = s.dt.cast_time_unit(series.dtype.time_unit) != series
        else:
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "known_at_dtype": str(series.dtype),
                                                 "rule": "tz-aware time or ISO-8601 text with offset"})
        if overflow.any() or s.null_count():
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "known_at_overflow": True})
        return s.dt.epoch("ns").to_numpy()
    except (pl.exceptions.PolarsError, ValueError) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "known_at_parse_error": str(exc)}) from exc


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

    def __init__(self, sessions: list[date], tz: tzinfo, cutoff_local: time):
        if sorted(set(sessions)) != list(sessions):
            raise Refusal(Reason.INVALID_INPUT, {"calendar": "sessions not strictly increasing"})
        self.sessions = tuple(sessions)
        self.tz = tz
        self.cutoff_local = cutoff_local
        self._index = {d: i for i, d in enumerate(self.sessions)}

    @classmethod
    def from_json(cls, path: Path) -> Calendar:
        raw = json.loads(Path(path).read_text())
        zone = raw["timezone"]
        tz = parse_offset(zone) if zone.startswith(("+", "-")) else ZoneInfo(zone)
        return cls([date.fromisoformat(s) for s in raw["sessions"]], tz, time.fromisoformat(raw["cutoff_local"]))

    def for_region(self, spec: RegionSpec | None) -> Calendar:
        """Keep the declared sessions and use the market's decision clock."""
        if spec is None:
            return self
        zone, cutoff = ZoneInfo(spec.timezone), time.fromisoformat(spec.cutoff_time)
        if self.tz == zone and self.cutoff_local == cutoff:
            return self
        return Calendar(list(self.sessions), zone, cutoff)

    def index(self, d: date) -> int:
        if d not in self._index:
            raise Refusal(Reason.OUTSIDE_CALENDAR, {"date": d.isoformat()})
        return self._index[d]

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
