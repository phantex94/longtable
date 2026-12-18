"""TC04 mock analyst EPS forecasts (LTQE-5): synthetic only, fixed seed, one partition per session.

Each partition holds the forecasts published that session: 0..N rows per instrument
(instrument 1000 cycles 3, 5, 0), revisions of earlier records, late rows, nulls.
python mock/tc04.py --out <dir> [--profile tiny|dev|realistic] [--seed 261219] [--fault kind@index ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mock.tc03 import Writer  # noqa: E402  (partition + manifest writer, unchanged)

TZ = timezone(timedelta(hours=8))
SEED = 261219
FAMILY = "analyst/eps"
FAMILY_JSON = ROOT / "config" / "families" / "analyst" / "eps.json"
HOLIDAYS = frozenset({date(2020, 12, 25), date(2021, 1, 1), date(2021, 2, 12), date(2021, 4, 5)})
SHOWCASE = 1000                  # instrument whose daily publications cycle 3, 5, 0
FAULTS = ("missing", "not_committed", "late", "corrupt", "empty")


@dataclass(frozen=True)
class Profile:
    instruments: int
    analysts: int
    sessions: int
    rate: float                  # mean publications per instrument and session
    start: str = "2020-11-23"
    empty_every: int = 13        # every k-th session publishes nothing (a legal empty partition)
    late_share: float = 0.05     # rows known only after the next cutoff (late inside an on-time file)
    null_share: float = 0.05     # eps nulls (observed invalid)


PROFILES = {"tiny": Profile(24, 8, 45, 0.5), "dev": Profile(400, 40, 160, 0.4, start="2020-09-01"),
            "realistic": Profile(5000, 250, 300, 0.4, start="2020-03-02")}


def sessions(n: int, start: str) -> list[date]:
    """Weekdays minus declared holidays (Christmas, New Year, ...): crosses year end in every profile."""
    out, d = [], date.fromisoformat(start)
    while len(out) < n:
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


def stamp(d: date, hour: int, minute: int = 0) -> str:
    return datetime.combine(d, time(hour, minute), TZ).isoformat()


def day_frame(i: int, cal: list[date], p: Profile, seed: int, state: dict, seq: list[int]) -> pl.DataFrame:
    """Publications of session i; `state` holds the last revision of every (instrument, analyst, period)."""
    d = cal[i]
    rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
    ids = np.arange(1000, 1000 + p.instruments, dtype=np.int64)
    counts = np.zeros(p.instruments, dtype=np.int64) if p.empty_every and i % p.empty_every == p.empty_every - 1 \
        else rng.poisson(p.rate, p.instruments)
    if counts.any():
        counts[0] = (3, 5, 0)[i % 3]
    rows = []
    nxt = cal[i + 1] if i + 1 < len(cal) else d + timedelta(days=1)
    for inst, k in zip(ids, counts):
        base = 1.0 + (inst % 17) / 10.0
        for _ in range(int(k)):
            analyst = int(rng.integers(1, p.analysts + 1))
            period = d.year + int(rng.integers(0, 2))
            rec = (int(inst), analyst, period)
            rev = state.get(rec, -1) + 1
            state[rec] = rev
            seq[0] += 1
            if rng.random() < 0.1 and i > 0:      # issued the previous session, delivered today
                event = stamp(cal[i - 1], 15, int(rng.integers(0, 60)))
            else:
                event = stamp(d, 9 + int(rng.integers(0, 8)), int(rng.integers(0, 60)))
            known = stamp(nxt, 9, 15) if rng.random() < p.late_share else stamp(d, 19, 0)
            eps = None if rng.random() < p.null_share else round(base * (1 + 0.08 * (period - 2020))
                                                                 + rng.normal(0, 0.05), 6)
            target = None if rng.random() < 0.2 else round(20 * base + rng.normal(0, 1), 4)
            rows.append((d, int(inst), analyst, period, rev, seq[0], event, known, eps, target))
    order = rng.permutation(len(rows))           # file row order is not the canonical order
    cols = list(zip(*[rows[j] for j in order])) if rows else [[]] * 10
    return pl.DataFrame({
        "pub_date": pl.Series(cols[0], dtype=pl.Date), "instrument_id": pl.Series(cols[1], dtype=pl.Int64),
        "analyst_id": pl.Series(cols[2], dtype=pl.Int32), "fiscal_period": pl.Series(cols[3], dtype=pl.Int32),
        "revision_id": pl.Series(cols[4], dtype=pl.Int32), "sequence_id": pl.Series(cols[5], dtype=pl.Int64),
        "event_time": pl.Series(cols[6], dtype=pl.String), "available_time": pl.Series(cols[7], dtype=pl.String),
        "eps": pl.Series(cols[8], dtype=pl.Float64), "price_target": pl.Series(cols[9], dtype=pl.Float64)})


def generate(out: Path, *, profile: str = "tiny", seed: int = SEED, shift: int | None = None,
             faults: tuple[str, ...] = ()) -> dict:
    """Write calendar, family JSON, symbol master, partitions and manifest; refuse a non-empty folder."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty {out.name}")
    p = PROFILES[profile]
    cal = sessions(p.sessions, p.start)
    w = Writer(out)
    w.calendar(cal)
    family = json.loads(FAMILY_JSON.read_text())
    if shift is not None:
        family["di_shift_back_days"] = shift
    w.family(FAMILY, family)
    w.symbols([{"ticker": f"A{k:04d}", "instrument_id": 1000 + k, "valid_from": cal[0].isoformat(), "valid_to": None}
               for k in range(p.instruments)])
    state, seq, rows = {}, [0], 0
    for i, d in enumerate(cal):
        frame = day_frame(i, cal, p, seed, state, seq)
        rows += frame.height
        w.partition(FAMILY, d, frame, stamp(d, 19, 30))
    for spec in faults:
        kind, index = spec.split("@")
        apply_fault(out, kind, int(index))
    summary = {"status": "complete", "case": "tc04_analyst_eps", "profile": profile, "seed": seed,
               "sessions": len(cal), "instruments": p.instruments, "analysts": p.analysts, "rows": rows,
               "family_shift": family["di_shift_back_days"], "faults": list(faults), "synthetic": True}
    (out / "run_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


def _manifest(root: Path) -> list[dict]:
    return [json.loads(t) for t in (Path(root) / "partitions.jsonl").read_text().splitlines() if t.strip()]


def _write_manifest(root: Path, lines: list[dict]) -> None:
    (Path(root) / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def apply_fault(root: Path, kind: str, index: int, *, until: str | None = None) -> date:
    """Fault on the partition of session `index` (a fixture copy): missing, not_committed, late, corrupt, empty.

    late: the only version becomes available at `until` (default: 3 sessions later, 08:00, before that cutoff).
    """
    root = Path(root)
    cal = [date.fromisoformat(s) for s in json.loads((root / "calendar.json").read_text())["sessions"]]
    day = cal[index].isoformat()
    lines = _manifest(root)
    hit = [x for x in lines if x["dataset"] == FAMILY and x["file_day"] == day]
    if kind not in FAULTS or not hit:
        raise ValueError(f"fault {kind}@{index}: unknown kind or no partition")
    for x in hit:
        x["fault"] = kind
        if kind in ("missing", "not_committed"):
            if x["path"]:
                (root / x["path"]).unlink(missing_ok=True)
            x.update(status="missing" if kind == "missing" else "pending", path=None, row_count=None)
        elif kind == "late":
            x["available_time"] = until or stamp(cal[min(index + 3, len(cal) - 1)], 8, 0)
        elif kind == "corrupt":
            (root / x["path"]).write_bytes(b"not a parquet file")
        elif kind == "empty":
            frame = pl.read_parquet(root / x["path"]).head(0)
            frame.write_parquet(root / x["path"])
            x["row_count"] = 0
    _write_manifest(root, lines)
    return cal[index]


def copy_fixture(src: Path, dst: Path) -> Path:
    return Path(shutil.copytree(src, dst))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="tiny")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--shift", type=int, default=None, help="override di_shift_back_days of the fixture family")
    ap.add_argument("--fault", action="append", default=[], help="kind@session_index, kind in " + ",".join(FAULTS))
    args = ap.parse_args(argv)
    print(json.dumps(generate(args.out, profile=args.profile, seed=args.seed, shift=args.shift,
                              faults=tuple(args.fault)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
