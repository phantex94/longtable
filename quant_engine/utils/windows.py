"""Lossless receipt windows. Calendar patterns encode dates already chosen by the PIT planner."""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from statistics import mode

from ..records import Reason, Refusal


@lru_cache(maxsize=128)
def _calendar(first: date, last: date, pattern: str) -> frozenset[str]:
    if pattern == "events":
        return frozenset()
    if pattern not in ("daily", "weekdays"):
        raise ValueError("unknown calendar pattern")
    dates = map(date.fromordinal, range(first.toordinal(), last.toordinal() + 1))
    return frozenset(d.isoformat() for d in dates if pattern == "daily" or d.weekday() < 5)


@lru_cache(maxsize=4096)
def _valid_day(day: str) -> bool:
    return date.fromisoformat(day).isoformat() == day


def _revisions(name: str, days: list[str], ids: list[str]) -> tuple[dict[str, str], list[int]]:
    # Shorter reads of this family are suffixes of its final, longest lookback.
    lookbacks = []
    while len(ids) > len(days):
        size = ids.index(ids[-1]) + 1
        if size > len(days) or ids[:size] != ids[-size:]:
            raise ValueError("independent lookbacks")
        lookbacks.append(size)
        ids = ids[size:]
    revisions = {}
    for day, snapshot in zip(days, ids, strict=True):
        prefix = f"{name}:{day}:"
        if not snapshot.startswith(prefix):
            raise ValueError("opaque snapshot")
        revisions[day] = snapshot[len(prefix):]
    if sorted(revisions) != days or not all(map(_valid_day, days)):
        raise ValueError("unordered or nonstandard dates")
    return revisions, lookbacks


def _pack(name: str, days: list[str], ids: list[str]) -> list | dict:
    revisions, lookbacks = _revisions(name, days, ids)
    if len(days) <= 4 and not lookbacks:
        return [[d, r] for d, r in revisions.items()]

    first, last = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    span = (last - first).days + 1
    pattern = "weekdays"
    if span == len(days):
        pattern = "daily"
    elif span > 2 * len(days):
        pattern = "events"
    baseline = _calendar(first, last, pattern)
    default = mode(revisions.values())
    overrides = {d: r for d, r in revisions.items() if r != default or d not in baseline}
    for closed in sorted(baseline.difference(revisions)):
        overrides[closed] = None
    window = dict(first=days[0], last=days[-1], count=len(days), default_rev=default, overrides=overrides)
    if pattern != "weekdays":
        window["calendar"] = pattern
    if lookbacks:
        window["lookbacks"] = lookbacks
    return window


def pack_windows(days: dict[str, list[str]], snapshots: list[str]) -> dict:
    """Keep exact ordered IDs when a manifest does not follow the dataset:day:revision convention."""
    windows = {}
    pos = 0
    repeated = len(snapshots) > sum(map(len, days.values()))
    try:
        for name, dates in days.items():
            end = pos + len(dates)
            while repeated and end < len(snapshots) and snapshots[end].startswith(f"{name}:"):
                end += 1
            windows[name] = _pack(name, dates, snapshots[pos:end])
            pos = end
        if pos != len(snapshots):
            raise ValueError("unmatched snapshots")
    except ValueError:
        return {"literal": True, "days": days, "snapshots": snapshots}
    return windows


def _expand(window: dict | list) -> tuple[dict[str, str], list[int]]:
    if isinstance(window, list):
        revisions = dict(window)
        if (len(revisions) != len(window) or len(window) > 4 or sorted(revisions) != list(revisions)
                or not all(_valid_day(d) and isinstance(r, str) for d, r in revisions.items())):
            raise ValueError("invalid day and revision pairs")
        return revisions, []

    first, last = date.fromisoformat(window["first"]), date.fromisoformat(window["last"])
    count, default, overrides = window["count"], window["default_rev"], window["overrides"]
    pattern = window.get("calendar", "weekdays")
    if type(count) is not int or count <= 0 or not isinstance(default, str) or not isinstance(overrides, dict):
        raise ValueError("invalid count, default revision or overrides")
    if pattern != "events" and (last - first).days >= 2 * count:
        raise ValueError("implausible window span")
    revisions = dict.fromkeys(_calendar(first, last, pattern), default)
    for day, revision in overrides.items():
        if revision is None:
            del revisions[day]
        elif isinstance(revision, str) and _valid_day(day):
            revisions[day] = revision
        else:
            raise ValueError("invalid override")
    if len(revisions) != count or min(revisions) != window["first"] or max(revisions) != window["last"]:
        raise ValueError("window bounds or count mismatch")
    lookbacks = window.get("lookbacks", [])
    if not isinstance(lookbacks, list) or any(type(n) is not int or not 0 < n <= count for n in lookbacks):
        raise ValueError("invalid lookback")
    return revisions, lookbacks


def unpack_windows(windows: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Restore the original day map and exact snapshot order without consulting a live manifest."""
    days, snapshots = {}, []
    name = None
    try:
        if windows.get("literal") is True:
            days, snapshots = windows["days"], windows["snapshots"]
            for values in (snapshots, *days.values()):
                if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                    raise ValueError("invalid literal dates or snapshots")
            return days, snapshots
        for name, window in windows.items():
            revisions, lookbacks = _expand(window)
            days[name] = sorted(revisions)
            ids = [f"{name}:{day}:{revisions[day]}" for day in days[name]]
            for size in lookbacks:
                snapshots.extend(ids[-size:])
            snapshots.extend(ids)
        return days, snapshots
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise Refusal(Reason.CONTENT_CONFLICT, {"window": name, "error": str(exc)}) from exc
