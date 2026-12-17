"""TC03 mock Data Families (LT-003 §9): synthetic only, fixed seed, manifest + known_at + revisions.

Families differ in column names, lags, dtypes and universes; tickers map to
instrument ids through a dated symbol master (one ticker change, one delisting).
python mock/tc03.py --out <dir> [--tickers 40 --days 30 --seed 261218] | --example --out <dir> (LT-003 §5)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mock.generate import trading_calendar  # noqa: E402  (seed calendar helper, unchanged)

TZ = timezone(timedelta(hours=8))
SEED = 261218
CHANGE_AT, DELIST_AT, LIST_AT = 10, 15, 6     # session indices of the ticker change, delisting and new listing


def stamp(d: date, hour: int = 18, minute: int = 0) -> str:
    return datetime.combine(d, time(hour, minute), TZ).isoformat()


class Writer:
    """Partitions + manifest lines of one fixture folder (append-only manifest)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "partitions.jsonl").touch()

    def calendar(self, sessions: list[date], cutoff: str = "08:30:00") -> None:
        (self.root / "calendar.json").write_text(json.dumps({
            "synthetic": True, "timezone": "+08:00", "cutoff_local": cutoff,
            "sessions": [d.isoformat() for d in sessions]}, indent=1))

    def family(self, name: str, spec: dict) -> None:
        path = self.root / "families" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec, indent=2) + "\n")

    def symbols(self, entries: list[dict]) -> None:
        (self.root / "symbol_master.json").write_text(json.dumps({"synthetic": True, "entries": entries}, indent=1))

    def line(self, entry: dict) -> None:
        with (self.root / "partitions.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")

    def partition(self, family: str, day: date, frame: pl.DataFrame | None, available_time: str, *,
                  revision: str = "r0", status: str = "committed", fault: str | None = None,
                  row_group_size: int | None = None, corrupt: bool = False) -> None:
        d = day.isoformat()
        rel = Path(family) / f"date={d}" / (f"revision={revision}" if revision != "r0" else "") / f"{d}.parquet"
        rel = Path(*[p for p in rel.parts if p])
        if status == "committed":
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            if corrupt:
                (self.root / rel).write_bytes(b"not a parquet file")
            else:
                frame.write_parquet(self.root / rel, row_group_size=row_group_size)
        self.line({"dataset": family, "file_day": d, "source_file_day": d, "revision_id": revision, "status": status,
                   "available_time": available_time, "recorded_time": available_time,
                   "snapshot_id": f"{family}:{d}:{revision}", "path": rel.as_posix() if status == "committed" else None,
                   "row_count": (frame.height if frame is not None else 0) if status == "committed" else None,
                   "fault": fault})


FAMILIES = {
    "tc03/market": {"di_index": "trade_date", "ii_index": "ticker", "di_shift_back_days": 0,
                    "fields": {"close": "float64", "volume": "int64", "turnover": "float32"},
                    "description": "daily prices; Date di, ticker strings"},
    "tc03/risk": {"di_index": "date", "ii_index": "instrument", "di_shift_back_days": 1,
                  "fields": {"beta": "float64", "size": "float64"},
                  "description": "integer yyyymmdd di, lag 1, correlated with market coverage"},
    "tc03/flow": {"di_index": "dt", "ii_index": "code", "di_shift_back_days": 0,
                  "fields": {"net_flow": "float64"},
                  "description": "independent coverage; one missing, one corrupt, one late, one empty partition"},
    "tc03/fundamental": {"di_index": "report_date", "ii_index": "security_id", "di_shift_back_days": 1,
                         "grain": "sparse_event", "expected_update": "declared_event_calendar",
                         "asof_tolerance_sessions": 12, "fields": {"eps": "float64", "bvps": "float64"},
                         "description": "sparse reports; revisions of older report dates arrive later"},
    "tc03/events": {"di_index": "event_day", "ii_index": "symbol", "di_shift_back_days": 0,
                    "key": ["event_day", "symbol", "seq"], "tie_breaker": "seq", "fields": {"size": "float64"},
                    "description": "event key: several rows per (day, symbol); the highest seq wins"},
}


def symbol_entries(n: int, sessions: list[date]) -> list[dict]:
    """Tickers T000.. -> ids 1000+k; ticker change of id 1007, delisting of id 1009, new listing id 1000+n."""
    out = []
    for k in range(n):
        iid = 1000 + k
        if k == 7:
            out.append({"ticker": "T007", "instrument_id": iid, "valid_from": sessions[0].isoformat(),
                        "valid_to": sessions[CHANGE_AT - 1].isoformat()})
            out.append({"ticker": "N007", "instrument_id": iid, "valid_from": sessions[CHANGE_AT].isoformat(),
                        "valid_to": None})
        elif k == 9:
            out.append({"ticker": "T009", "instrument_id": iid, "valid_from": sessions[0].isoformat(),
                        "valid_to": sessions[DELIST_AT - 1].isoformat()})
        else:
            out.append({"ticker": f"T{k:03d}", "instrument_id": iid, "valid_from": sessions[0].isoformat(),
                        "valid_to": None})
    out.append({"ticker": f"T{n:03d}", "instrument_id": 1000 + n, "valid_from": sessions[LIST_AT].isoformat(),
                "valid_to": None})
    return out


def listed(entries: list[dict], day: date) -> list[tuple[str, int]]:
    return [(e["ticker"], e["instrument_id"]) for e in entries
            if date.fromisoformat(e["valid_from"]) <= day and (e["valid_to"] is None or
                                                               day <= date.fromisoformat(e["valid_to"]))]


def generate(out: Path, *, tickers: int = 40, days: int = 30, seed: int = SEED) -> dict:
    """Write the TC03 fixture; returns a summary of the injected faults."""
    w = Writer(out)
    sessions = trading_calendar(days + 4, "2020-01-01")
    w.calendar(sessions)
    for name, spec in FAMILIES.items():
        w.family(name, spec)
    entries = symbol_entries(tickers, sessions)
    w.symbols(entries)
    rng = np.random.default_rng(seed)
    faults = {"flow_missing": sessions[8].isoformat(), "flow_corrupt": sessions[12].isoformat(),
              "flow_late": sessions[16].isoformat(), "flow_empty": sessions[20].isoformat(),
              "market_late_rows": sessions[5].isoformat(), "fundamental_revision_of": sessions[5].isoformat()}
    for i, d in enumerate(sessions[:days]):
        pool = listed(entries, d)
        live = [p for p in pool if rng.random() < 0.85]            # irregular market universe
        order = rng.permutation(len(live))                         # rows out of key order
        live = [live[j] for j in order]
        t = [p[0] for p in live]
        close = rng.normal(100, 5, len(t))
        close[rng.random(len(t)) < 0.1] = np.nan                    # observed null field
        vol = rng.integers(1_000, 9_000, len(t))
        known = [stamp(d)] * len(t)
        if i == 5 and t:
            known[0] = stamp(sessions[i + 1], 12)                   # one row known only after the next cutoff
        market = pl.DataFrame({"trade_date": pl.Series([d] * len(t), dtype=pl.Date), "ticker": t,
                               "close": close, "volume": pl.Series(vol, dtype=pl.Int64),
                               "turnover": pl.Series(close * vol / 1e6, dtype=pl.Float32),
                               "available_time": known})
        w.partition("tc03/market", d, market, stamp(d))
        risk_t = [x for x in t if rng.random() < 0.9]               # correlated: subset of market
        risk = pl.DataFrame({"date": pl.Series([int(d.strftime("%Y%m%d"))] * len(risk_t), dtype=pl.Int64),
                             "instrument": risk_t, "beta": rng.normal(1, .2, len(risk_t)),
                             "size": rng.normal(10, 1, len(risk_t)), "available_time": [stamp(d)] * len(risk_t)})
        w.partition("tc03/risk", d, risk, stamp(d))
        flow_t = [p[0] for p in pool if rng.random() < 0.6]          # independent coverage
        flow = pl.DataFrame({"dt": [d.isoformat()] * len(flow_t), "code": flow_t,
                             "net_flow": rng.normal(0, 1, len(flow_t)), "available_time": [stamp(d)] * len(flow_t)})
        if d.isoformat() == faults["flow_missing"]:
            w.partition("tc03/flow", d, None, stamp(d), status="missing", fault="expected_partition_missing")
        elif d.isoformat() == faults["flow_corrupt"]:
            w.partition("tc03/flow", d, flow, stamp(d), corrupt=True, fault="corrupt_file")
        elif d.isoformat() == faults["flow_late"]:
            w.partition("tc03/flow", d, flow, stamp(sessions[i + 2], 12), fault="arrived_after_next_cutoff")
        elif d.isoformat() == faults["flow_empty"]:
            w.partition("tc03/flow", d, flow.head(0), stamp(d), fault="complete_empty_snapshot")
        else:
            w.partition("tc03/flow", d, flow, stamp(d))
        if i % 5 == 0:                                              # scheduled sparse reports
            rep_t = [p[0] for p in pool if rng.random() < 0.5]
            rep = pl.DataFrame({"report_date": [d.isoformat()] * len(rep_t), "security_id": rep_t,
                                "eps": rng.normal(1, .3, len(rep_t)), "bvps": rng.normal(5, 1, len(rep_t)),
                                "available_time": [stamp(sessions[i + 1], 11)] * len(rep_t)})
            if i == 10:                                             # this file also revises the reports of day 5
                old = pool[:3]
                rev = pl.DataFrame({"report_date": [sessions[5].isoformat()] * len(old),
                                    "security_id": [p[0] for p in old], "eps": [9.0] * len(old),
                                    "bvps": [9.0] * len(old), "available_time": [stamp(sessions[i + 1], 11)] * len(old)})
                rep = pl.concat([rep, rev])
            w.partition("tc03/fundamental", d, rep, stamp(sessions[i + 1], 11))
            if i == 5:                                              # same-file revision r1 known two sessions later
                w.partition("tc03/fundamental", d, rep.with_columns(pl.col("eps") + 100.0,
                            pl.lit(stamp(sessions[i + 3], 11)).alias("available_time")),
                            stamp(sessions[i + 3], 11), revision="r1", fault="late_revision")
        ev_t = [p[0] for p in pool[:6]]
        seq = [1, 2] * len(ev_t)
        ev = pl.DataFrame({"event_day": [d] * (2 * len(ev_t)), "symbol": [x for x in ev_t for _ in (0, 1)],
                           "seq": pl.Series(seq, dtype=pl.Int64), "size": rng.normal(0, 1, 2 * len(ev_t)),
                           "available_time": [stamp(d)] * (2 * len(ev_t))})
        w.partition("tc03/events", d, ev, stamp(d))
    summary = {"status": "complete", "seed": seed, "tickers": tickers, "days": days, "faults": faults,
               "symbol_events": {"ticker_change": {"instrument_id": 1007, "from": "T007", "to": "N007",
                                                   "on": sessions[CHANGE_AT].isoformat()},
                                 "delisting": {"instrument_id": 1009, "last_day": sessions[DELIST_AT - 1].isoformat()},
                                 "listing": {"instrument_id": 1000 + tickers, "first_day": sessions[LIST_AT].isoformat()}},
               "actual_data_kind": "synthetic"}
    (Path(out) / "run_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


S5_DAYS = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)]
S5_IDS = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}


def s5_example(out: Path) -> Path:
    """LT-003 §5: example/a = {A:10, B:20, C:30, E:50}, example/b = {B:2, C:3, D:4}; F listed in neither."""
    w = Writer(out)
    w.calendar(S5_DAYS)
    w.family("example/a", {"di_index": "trade_date", "ii_index": "ticker", "di_shift_back_days": 0})
    w.family("example/b", {"di_index": "dt", "ii_index": "code", "di_shift_back_days": 0})
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for t, i in S5_IDS.items()])
    d = S5_DAYS[1]
    a = pl.DataFrame({"trade_date": pl.Series([d] * 4, dtype=pl.Date), "ticker": ["E", "A", "C", "B"],
                      "value": [50.0, 10.0, 30.0, 20.0], "available_time": [stamp(d)] * 4})
    b = pl.DataFrame({"dt": [d.isoformat()] * 3, "code": ["D", "B", "C"], "value": [4.0, 2.0, 3.0],
                      "available_time": [stamp(d)] * 3})
    w.partition("example/a", d, a, stamp(d))
    w.partition("example/b", d, b, stamp(d))
    (Path(out) / "run_manifest.json").write_text(json.dumps({"status": "complete", "case": "lt003_s5_example",
                                                             "use_day": S5_DAYS[2].isoformat()}, indent=2))
    return Path(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tickers", type=int, default=40)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--example", action="store_true", help="write the LT-003 §5 hand example instead")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"refusing non-empty output folder {args.out}")
    if args.example:
        s5_example(args.out)
        print(json.dumps({"status": "complete", "out": str(args.out)}))
        return 0
    print(json.dumps(generate(args.out, tickers=args.tickers, days=args.days, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
