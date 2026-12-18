"""Run the TC04 case over a fixture and turn committed frames into oracle-shaped records."""
from __future__ import annotations

import math
from datetime import date, timezone
from pathlib import Path

import polars as pl

from quant_engine.api import run_use_day
from quant_engine.operators.multivalue.case import CaseParams, case_engine

from . import oracle


def run_all(fixture: Path, store: Path, p: CaseParams = CaseParams(), days=None, **kw):
    eng = case_engine(fixture, store, p, **kw)
    for d in days or eng.calendar.sessions:
        run_use_day(eng, d)
    return eng


def frame_of(eng, group: str, day: date) -> tuple[object, pl.DataFrame | None]:
    r = eng.store.receipt(group, day.isoformat(), eng.catalog.snapshot)
    return r, (eng.store.read(r) if r is not None and r.path else None)


def records(frame: pl.DataFrame) -> dict[int, list[dict]]:
    """Committed segmented L1 rows -> {instrument: [record]} in the committed (canonical) order."""
    out: dict[int, list[dict]] = {}
    for r in frame.to_dicts():
        rec = {"instrument_id": r["instrument_id"], "analyst_id": r["key.analyst_id"],
               "fiscal_period": r["key.fiscal_period"], "revision": r["revision"], "sequence": r["sequence"],
               "event_time": r["event_time"].replace(tzinfo=timezone.utc) if r["event_time"].tzinfo is None
               else r["event_time"], "known_at": r["known_at"], "file_day": r["file_day"]}
        for f in oracle.FIELDS:
            v = r[f]
            rec[f] = None if v is None or math.isnan(v) else v
        out.setdefault(r["instrument_id"], []).append(rec)
    return out


def strip(recs: dict[int, list[dict]]) -> dict[int, list[tuple]]:
    keys = ("analyst_id", "fiscal_period", "revision", "sequence", "event_time", "known_at", "file_day", *oracle.FIELDS)
    return {i: [tuple(r[k] for k in keys) for r in v] for i, v in recs.items()}


def okw(p: CaseParams) -> dict:
    """Oracle keyword arguments of one case parameter set."""
    return {"lookback": p.lookback, "staleness_days": p.staleness_days, "shift": p.shift or 0}


def universe(root: Path) -> list[int]:
    import json
    return [e["instrument_id"] for e in json.loads((Path(root) / "symbol_master.json").read_text())["entries"]]
