"""Independent TC04 reference: raw manifest + Parquet rows with plain Python loops (no quant_engine import).

active_set(root, di, ...) -> ("FRESH", {instrument: [record, ...]}) or ("GAP", reason); a record is a dict
with the record key, revision, times and field values (None for null).
"""
from __future__ import annotations

import json
import math
import statistics
from functools import lru_cache
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import polars as pl

FAMILY = "analyst/eps"
FIELDS = ("eps", "price_target")


def sessions(root: Path) -> list[date]:
    return [date.fromisoformat(s) for s in json.loads((Path(root) / "calendar.json").read_text())["sessions"]]


def _tz(root: Path) -> timezone:
    text = json.loads((Path(root) / "calendar.json").read_text())["timezone"]
    sign = -1 if text.startswith("-") else 1
    h, m = text.lstrip("+-").split(":")
    return timezone(sign * timedelta(hours=int(h), minutes=int(m)))


def cutoff(root: Path, di: date) -> datetime:
    raw = json.loads((Path(root) / "calendar.json").read_text())
    return datetime.combine(di, time.fromisoformat(raw["cutoff_local"]), _tz(root))


def _lines(root: Path, day: date) -> list[dict]:
    out = []
    for text in (Path(root) / "partitions.jsonl").read_text().splitlines():
        if text.strip():
            x = json.loads(text)
            if x["dataset"] == FAMILY and x["file_day"] == day.isoformat():
                out.append(x)
    return out


def partition_rows(root: Path, day: date, at: datetime) -> tuple[list[dict] | None, str | None]:
    """Rows of the legal version of one file day at cutoff `at`, or the reason there is none."""
    lines = _lines(root, day)
    committed = [x for x in lines if x["status"] == "committed"]
    visible = [x for x in committed if datetime.fromisoformat(x["available_time"]) <= at]
    if not visible:
        if committed:
            return None, "not_available_at_cutoff"
        if any(x["status"] not in ("committed", "missing") for x in lines):
            return None, "not_committed"
        return None, "missing_partition"
    best = max(visible, key=lambda x: (datetime.fromisoformat(x["available_time"]), x["revision_id"]))
    rows = _rows(str(Path(root) / best["path"]))
    if rows is None:
        return None, "corrupt_partition"
    if len(rows) != best["row_count"]:
        return None, "corrupt_partition"
    return [r for r in rows if datetime.fromisoformat(r["available_time"]) <= at], None


@lru_cache(maxsize=4096)
def _rows_cached(path: str, mtime_ns: int, size: int) -> tuple | None:
    try:
        return tuple(pl.read_parquet(path).to_dicts())
    except Exception:
        return None


def _rows(path: str) -> list[dict] | None:
    st = Path(path).stat()
    rows = _rows_cached(path, st.st_mtime_ns, st.st_size)
    return None if rows is None else list(rows)


def window(root: Path, di: date, shift: int, lookback: int) -> list[date] | None:
    cal = sessions(root)
    i = cal.index(di)
    last = i - 1 - shift
    if last - (lookback - 1) < 0:
        return None
    return cal[last - lookback + 1: last + 1]


def _record(r: dict, tz: timezone, file_day: date) -> dict:
    out = {"instrument_id": r["instrument_id"], "analyst_id": r["analyst_id"], "fiscal_period": r["fiscal_period"],
           "revision": r["revision_id"], "sequence": r["sequence_id"],
           "event_time": datetime.fromisoformat(r["event_time"]).astimezone(timezone.utc),
           "known_at": datetime.fromisoformat(r["available_time"]).astimezone(timezone.utc),
           "event_day": datetime.fromisoformat(r["event_time"]).astimezone(tz).date(), "file_day": file_day}
    for f in FIELDS:
        v = r[f]
        out[f] = None if v is None or (isinstance(v, float) and math.isnan(v)) else v
    return out


def active_set(root: Path, di: date, *, shift: int = 0, lookback: int = 6, staleness_days: int = 7,
               view: str = "asof") -> tuple[str, object]:
    """As-of active set at DI computed from scratch (or every visible revision when view == 'history')."""
    days = window(root, di, shift, lookback)
    if days is None:
        return "GAP", "history_window_incomplete"
    at, tz = cutoff(root, di), _tz(root)
    latest: dict[tuple, dict] = {}
    history: list[dict] = []
    seen = set()
    for k, day in enumerate(days):
        rows, reason = partition_rows(root, day, at)
        if rows is None:
            return "GAP", reason if k == len(days) - 1 else "history_window_incomplete"
        for r in rows:
            rec = _record(r, tz, day)
            full = (rec["instrument_id"], rec["analyst_id"], rec["fiscal_period"], rec["revision"])
            if full in seen:
                return "QUARANTINED", "duplicate_record"
            seen.add(full)
            if rec["event_time"] > rec["known_at"]:
                return "QUARANTINED", "event_after_known"
            if rec["event_day"] > rec["file_day"] or rec["event_day"] > days[-1]:
                return "QUARANTINED", "event_after_file_day"
            history.append(rec)
            if rec["known_at"] <= at and rec["event_day"] <= days[-1]:
                key = full[:3]
                if key not in latest or latest[key]["revision"] < rec["revision"]:
                    latest[key] = rec
    chosen = history if view == "history" else \
        [r for r in latest.values() if 0 <= (days[-1] - r["event_day"]).days <= staleness_days]
    out: dict[int, list[dict]] = {}
    for rec in chosen:
        out.setdefault(rec["instrument_id"], []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: (r["analyst_id"], r["fiscal_period"], r["revision"], r["sequence"]))
    return "FRESH", out


def expected_status(root: Path, di: date, **kw) -> tuple[str, date | None, int, str | None]:
    """(status, resolved_di, depth, reason) of a whole-group fallback chain computed from the oracle alone."""
    cal = sessions(root)
    status, payload = active_set(root, di, **kw)
    if status == "FRESH":
        return "FRESH", di, 0, None
    if status == "QUARANTINED":
        return "QUARANTINED", None, 0, payload
    depth, k = 0, cal.index(di)
    while k > 0:
        k -= 1
        depth += 1
        prev_status, _ = active_set(root, cal[k], **kw)
        if prev_status == "FRESH":
            return "FALLBACK", cal[k], depth, payload
        if prev_status == "QUARANTINED":
            return "UNAVAILABLE", None, 0, payload
    return "UNAVAILABLE", None, 0, payload


def aggregate(records: list[dict], how, field: str = "eps") -> float:
    """Reference aggregators on one instrument's records (statistics module, NaN where undefined)."""
    if how == "count":
        return float(len(records))
    vals = [r[field] for r in records if r[field] is not None]
    if how == "latest":
        fin = [r for r in records if r[field] is not None]
        return max(fin, key=lambda r: (r["known_at"], r["sequence"]))[field] if fin else math.nan
    if not vals:
        return math.nan
    if how == "mean":
        return statistics.fmean(vals)
    if how == "median":
        return statistics.median(vals)
    if how == "dispersion":
        return statistics.stdev(vals) if len(vals) > 1 else math.nan
    return float(how(vals))
