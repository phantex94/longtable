"""Serialized receipt windows hydrate without the original calendar or catalog."""
import json
from datetime import date, timedelta

import pytest

from mock.generate import trading_calendar
from quant_engine.records import Reason, Refusal
from quant_engine.utils.windows import pack_windows, unpack_windows


def _round_trip(days, snapshots):
    windows = json.loads(json.dumps(pack_windows(days, snapshots)))
    assert unpack_windows(windows) == (days, snapshots)
    return windows


def test_windows_keep_market_holidays_weekend_sessions_and_revisions():
    sessions = [str(d) for d in trading_calendar(120)]
    sessions.remove("2020-01-08")
    sessions.insert(sessions.index("2020-01-10") + 1, "2020-01-11")
    days = {"quotes": sessions, "basis": sessions[-2:], "no_events": []}
    snapshots = [f"{name}:{d}:r0" for name, dates in days.items() for d in dates]
    snapshots[0] = f"quotes:{sessions[0]}:corrected:1"
    windows = _round_trip(days, snapshots)
    quotes = windows["quotes"]
    assert (quotes["first"], quotes["last"], quotes["count"]) == (sessions[0], sessions[-1], 120)
    assert quotes["default_rev"] == "r0"
    assert quotes["overrides"][sessions[0]] == "corrected:1"
    assert quotes["overrides"]["2020-01-08"] is None
    assert quotes["overrides"]["2020-01-11"] == "r0"
    assert windows["basis"] == [[d, "r0"] for d in sessions[-2:]]
    assert windows["no_events"] == []


def test_sparse_events_and_overlapping_lookbacks_stay_compact():
    events = ["0001-01-01", "1980-08-01", "1993-01-01", "2025-02-12", "9999-12-31"]
    daily = [str(date(2020, 1, 1) + timedelta(days=n)) for n in range(600)]
    day_ids = [f"daily:{d}:live" for d in daily]
    event_ids = [f"events:{d}:r1" for d in events]
    snapshots = day_ids[-1:] + day_ids[-120:] + day_ids + event_ids + event_ids
    windows = _round_trip({"daily": daily, "events": events}, snapshots)
    assert len(json.dumps(windows)) < len(json.dumps(snapshots)) // 10
    assert windows["daily"]["overrides"] == {}
    assert list(windows["events"]["overrides"]) == events


@pytest.mark.parametrize("snapshots", [
    [f"custom_{d}" for d in trading_calendar(10)], [], [f"src:{d}:r1" for d in reversed(trading_calendar(10))],
])
def test_opaque_missing_or_reordered_snapshots_round_trip(snapshots):
    _round_trip({"src": [str(d) for d in trading_calendar(10)]}, snapshots)


@pytest.mark.parametrize("windows", [
    {"src": [["2020-01-02", "r1"], ["2020-01-02", "r0"]]}, {"src": [["unknown", "r1"]]},
    {"literal": True, "days": {"src": []}, "snapshots": "wrong"},
])
def test_malformed_pairs_and_literal_refused(windows):
    with pytest.raises(Refusal, match="content_conflict"):
        unpack_windows(windows)


@pytest.mark.parametrize("change", [
    {"count": 7}, {"first": "not-a-date"}, {"last": "2022-02-02"}, {"default_rev": None},
    {"overrides": {"2020-01-04": None}}, {"overrides": {"outside": "r2"}}, {"lookbacks": [-1]},
])
def test_damaged_window_refused(change):
    dates = [str(d) for d in trading_calendar(8)]
    windows = pack_windows({"src": dates}, [f"src:{d}:r0" for d in dates])
    windows["src"].update(change)
    with pytest.raises(Refusal) as err:
        unpack_windows(windows)
    assert err.value.reason == Reason.CONTENT_CONFLICT
