"""Independent TC03 oracles: plain JSON manifest + full Parquet reads + Python dict joins.

Shares no code with quant_engine.access (no maps, no rings, no layouts).
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import polars as pl


def manifest(root: Path) -> list[dict]:
    return [json.loads(t) for t in (root / "partitions.jsonl").read_text().splitlines() if t.strip()]


def family(root: Path, name: str) -> dict:
    raw = json.loads((root / "families" / f"{name}.json").read_text())
    return {"key": [raw["di_index"], raw["ii_index"]], "mapping": "symbol_master", **raw}


def sessions(root: Path) -> list[date]:
    return [date.fromisoformat(s) for s in json.loads((root / "calendar.json").read_text())["sessions"]]


def ticker_table(root: Path, day: date) -> dict[str, int]:
    out = {}
    for e in json.loads((root / "symbol_master.json").read_text())["entries"]:
        start = date.fromisoformat(e["valid_from"])
        end = date.fromisoformat(e["valid_to"]) if e.get("valid_to") else None
        if start <= day and (end is None or day <= end):
            out[e["ticker"]] = e["instrument_id"]
    return out


def chosen_version(root: Path, name: str, file_day: date, cutoff: datetime) -> dict | None:
    """Committed version with available_time <= cutoff and the latest (available_time, revision)."""
    lines = [x for x in manifest(root) if x["dataset"] == name and x["file_day"] == file_day.isoformat()
             and x["status"] == "committed" and datetime.fromisoformat(x["available_time"]) <= cutoff]
    return max(lines, key=lambda x: (datetime.fromisoformat(x["available_time"]), x["revision_id"])) if lines else None


def rows(root: Path, name: str, line: dict, cutoff: datetime, fields: tuple[str, ...]) -> list[dict]:
    """Rows of one version known at cutoff, with instrument_id resolved on the file day."""
    fam = family(root, name)
    frame = pl.read_parquet(root / line["path"])
    table = ticker_table(root, date.fromisoformat(line["file_day"]))
    out = []
    for r in frame.iter_rows(named=True):
        if datetime.fromisoformat(r["available_time"]) > cutoff:
            continue
        ii = r[fam["ii_index"]]
        iid = int(ii) if fam.get("instrument_mapping") == "identity" else table[ii]
        di = r[fam["di_index"]]
        di = di if isinstance(di, date) else (date(di // 10000, di // 100 % 100, di % 100) if isinstance(di, int)
                                              else date.fromisoformat(di))
        out.append({"id": iid, "di": di, "known": datetime.fromisoformat(r["available_time"]),
                    "revision": line["revision_id"], "available": datetime.fromisoformat(line["available_time"]),
                    **{f: (float("nan") if r[f] is None else float(r[f])) for f in fields}})
    return out


def daily(root: Path, name: str, file_day: date, cutoff: datetime, fields: tuple[str, ...]) -> dict[int, tuple]:
    """id -> field values of one daily partition (exact join oracle)."""
    line = chosen_version(root, name, file_day, cutoff)
    return {r["id"]: tuple(r[f] for f in fields) for r in rows(root, name, line, cutoff, fields)} if line else {}


def asof(root: Path, name: str, through: date, asof_days: list[date], cutoff: datetime, tolerance: int | None,
         fields: tuple[str, ...]) -> list[dict[int, tuple]]:
    """Backward as-of on economic time over every legal version of every event file day <= through."""
    cal = sessions(root)
    every = []
    for d in sorted({date.fromisoformat(x["file_day"]) for x in manifest(root) if x["dataset"] == name}):
        if d <= through:
            line = chosen_version(root, name, d, cutoff)
            if line:
                every += rows(root, name, line, cutoff, fields)
    out = []
    for t in asof_days:
        lo = cal[cal.index(t) - tolerance] if tolerance is not None and cal.index(t) >= tolerance else None
        best: dict[int, dict] = {}
        for r in every:
            if r["di"] > t or (lo is not None and r["di"] < lo):
                continue
            rank = (r["di"], r["available"], r["revision"])
            if r["id"] not in best or rank > best[r["id"]]["rank"]:
                best[r["id"]] = {"rank": rank, "row": r}
        out.append({i: tuple(b["row"][f] for f in fields) for i, b in best.items()})
    return out
