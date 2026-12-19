"""Seed fixtures only; NOT the production resolver or Alpha engine.

Synthetic archive written offline. File presence never implies PIT eligibility.
Normal output uses Polars Parquet; --dry-run uses only NumPy.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta, datetime, time, timezone
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = json.loads((ROOT / "configs/lab.json").read_text())
DATASETS = json.loads((ROOT / "configs/datasets.json").read_text())["datasets"]
TZ = timezone(timedelta(hours=8))
HOLIDAYS = {date(2020, 1, 20)}


def trading_calendar(n: int, start: str = "2020-01-01") -> list[date]:
    """Synthetic weekday calendar plus an explicit synthetic holiday."""
    out = []
    d = date.fromisoformat(start)
    while len(out) < n:
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


def stamp(d: date, hour: int = 18, minute: int = 0) -> str:
    return datetime.combine(d, time(hour, minute), TZ).isoformat()


def day_rng(seed: int, i: int, stream: int = 0):
    return np.random.default_rng(np.random.SeedSequence([seed, i, stream]))


def security_ids(n: int, i: int) -> np.ndarray:
    # Controlled entry/exit every fifth trading session; stable integer identities.
    offset = i // 5 * max(1, n // 100)
    return np.arange(offset, offset + n, dtype=np.int64)


def exact_mask(n: int, coverage: float, rng) -> np.ndarray:
    if not 0 <= coverage <= 1:
        raise ValueError("coverage outside [0,1]")
    mask = np.zeros(n, dtype=bool)
    count = int(round(n * coverage))
    mask[rng.choice(n, size=count, replace=False)] = True
    return mask


def frame(ids, values, names):
    if len(names) != values.shape[1]:
        raise ValueError("column-name/dimension mismatch")
    return {"instrument_id": np.asarray(ids, dtype=np.int64),
            **{name: values[:, j] for j, name in enumerate(names)}}


def barra_arrays(i: int, n: int, p: int, m: int, groups: int,
                 coverage: float, seed: int = 261217, mask_case: str = "shared"):
    rng = day_rng(seed, i)
    ids = security_ids(n, i)
    x = rng.normal(size=(n, p))
    x[:, 0] = 1.0
    if p > 2:
        x[:, 2] = .6*x[:, 1] + .8*x[:, 2]
    w = np.exp(rng.normal(0, .6, n))
    b = rng.normal(size=(p, m)) / np.sqrt(p)
    y = x @ b + rng.normal(0, .3, size=(n, m))
    if mask_case == "rank_deficient" and p > 1:
        x[:, -1] = x[:, 0]
    elif mask_case == "near_threshold" and p > 1:
        x[:, -1] = x[:, 0] + 1e-12*rng.normal(size=n)
    elif mask_case == "exact_zero":
        x[:] = 0
    elif mask_case == "high_leverage_missing" and p > 1:
        x[:, -1] = 0
        x[0, -1] = 1e4
    groups = max(1, min(groups, m))
    if mask_case == "independent":
        groups = m
    masks = np.column_stack([exact_mask(n, coverage, rng) for _ in range(groups)])
    if mask_case == "empty":
        masks[:, 0] = False
    if mask_case == "high_leverage_missing":
        masks[0, :] = False
    for j in range(m):
        y[~masks[:, j % groups], j] = np.nan
    return ids, x, w, y


def ridge_arrays(i: int, n: int, k: int, coverage: float,
                 seed: int = 261218):
    rng = day_rng(seed, i)
    ids = security_ids(n, i)
    x = rng.normal(size=(n, k))
    if k > 2:
        x[:, 2] = .5*x[:, 1] + np.sqrt(.75)*x[:, 2]
    beta = day_rng(seed, 0, 9).normal(size=k) / np.sqrt(k)
    # Synthetic 5d-style scalar target; actual economic returns are not simulated.
    # It is written offline but explicitly marked unavailable until t+gap.
    y = x @ beta + rng.normal(0, .3, n)
    w = np.exp(rng.normal(0, .6, n))
    for j in range(0, k, 10):
        keep = exact_mask(n, coverage, rng)
        x[~keep, j:min(j+10, k)] = np.nan
    # Distinct alternate group mask even with small K.
    split = max(1, k // 2)
    if split < k:
        keep = exact_mask(n, coverage, rng)
        x[~keep, split:] = np.nan
    return ids, x, y, w


def shuffled(data, seed, i, stream):
    n = len(data["instrument_id"])
    idx = day_rng(seed, i, stream).permutation(n)
    return {key: np.asarray(value)[idx] for key, value in data.items()}


def validate_output_path(root: Path):
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"refusing nonempty output: {root}")
    root.mkdir(parents=True, exist_ok=True)


class Archive:
    """Mock archive writer; manifest entries define logical committed sources."""
    def __init__(self, root: Path, calendar: list[date], scenario: str, dry: bool):
        self.root, self.calendar, self.scenario, self.dry = root, calendar, scenario, dry
        self.counts = {"written": 0, "planned_missing": 0, "rows": 0, "revision_files": 0}
        self.first_entries = []
        self.handle = None
        if not dry:
            try:
                import polars as pl
            except ImportError as exc:
                raise SystemExit("Parquet output requires Polars. Install requirements-dev.txt; --dry-run is NumPy-only.") from exc
            self.pl = pl
            validate_output_path(root)
            self.handle = (root / "partitions.jsonl").open("w", encoding="utf8")

    def close(self):
        if self.handle is not None:
            self.handle.close()

    def emit(self, dataset: str, i: int, columns: dict, *,
             known_i: int | None = None, known_hour: int = 18,
             status: str = "committed", revision: str = "r0",
             fault: str | None = None, sample_day: bool = False):
        d = self.calendar[i].isoformat()
        k = self.calendar[i if known_i is None else known_i]
        avail = stamp(k, known_hour)
        n = len(columns["instrument_id"])
        if any(len(np.asarray(v)) != n for v in columns.values()):
            raise ValueError(f"inconsistent record length in {dataset}")
        spec = DATASETS[dataset]
        rel = Path(dataset) / f"date={d}"
        if revision != "r0":
            rel /= f"revision={revision}"
        rel /= f"{d}.parquet"
        entry = {
            "dataset": dataset, "file_day": d, "source_file_day": d,
            "revision_id": revision, "status": status,
            "expected_update": spec["expected_update"] if "expected_update" in spec else "each_sample",
            "di_shift_back_days": spec["di_shift_back_days"],
            "available_time": avail, "recorded_time": avail,
            "snapshot_id": f"{dataset}:{d}:{revision}",
            "path": rel.as_posix() if status == "committed" else None,
            "row_count": n if status == "committed" else None, "fault": fault,
        }
        if sample_day:
            entry["sample_data_day"] = d
        if len(self.first_entries) < 6:
            self.first_entries.append(entry)
        if status == "committed":
            self.counts["written"] += 1
            self.counts["rows"] += n
            self.counts["revision_files"] += int(revision != "r0")
            if not self.dry:
                extra = {
                    "date": np.full(n, d, dtype="U10"),
                    "available_time": [avail] * n,
                    "revision_id": [revision] * n,
                }
                if sample_day:
                    extra["sample_data_day"] = np.full(n, d, dtype="U10")
                # Empty committed snapshots keep types, including columns with zero rows.
                table = self.pl.DataFrame({
                    **{key: self.pl.Series(key, vals, dtype=self.pl.String) for key, vals in extra.items()},
                    **columns,
                })
                path = self.root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".parquet.tmp")
                table.write_parquet(tmp)
                tmp.replace(path)
        else:
            self.counts["planned_missing"] += 1
        if self.handle is not None:
            self.handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def emit_daily_group(archive, dataset, i, data, *, timing_target=False,
                     known_i=None, known_hour=18, sample_day=False):
    """Deliberately inject declared partition errors, not hidden source substitution."""
    if archive.scenario == "timing" and timing_target:
        if i in (2, 3):
            archive.emit(dataset, i, data, status="missing",
                         fault="expected_latest_partition_missing")
            return
        if i == 5:
            archive.emit(dataset, i, data, known_i=i+1, known_hour=12,
                         fault="arrived_after_next_DI_cutoff")
            return
        if i == 7:
            # Complete empty snapshot, not missing partition.
            empty = {k: np.asarray(v)[:0] for k, v in data.items()}
            archive.emit(dataset, i, empty, known_i=known_i, known_hour=known_hour,
                         fault="complete_empty_snapshot")
            return
    archive.emit(dataset, i, data, known_i=known_i, known_hour=known_hour,
                 sample_day=sample_day)
    if archive.scenario == "timing" and timing_target and i == 6:
        # New revision not known at its original DI; do not replace r0.
        revision = {k: np.asarray(v).copy() for k, v in data.items()}
        key = next(k for k in data if k != "instrument_id")
        revision[key] += 7.0
        archive.emit(dataset, i, revision, known_i=i+2, known_hour=12,
                     revision="r1", fault="late_revision",
                     sample_day=sample_day)


def make_barra_day(a, i, p, seed, cov, mask_case):
    n, k, m, groups = p["n"], p["p"], p["m"], p["mask_groups"]
    ids, x, w, y = barra_arrays(i,n,k,m,groups,cov,seed,mask_case)
    factors = frame(ids,x,[f"x_{j:02d}" for j in range(k)])
    weights = {"instrument_id":ids.copy(),"w":w.copy()}
    alphas = frame(ids,y,[f"alpha_{j:03d}" for j in range(m)])
    alphas = shuffled(alphas,seed,i,1)  # must align by key, not by row number
    if a.scenario == "invalid" and i == 1:
        weights["w"][0] = -1.0
    if a.scenario == "invalid" and i == 2:
        alphas = {k:np.concatenate([v,v[:1]]) for k,v in alphas.items()}
    if a.scenario == "invalid" and i == 3:
        alphas["alpha_000"][0] = np.inf
    if a.scenario == "invalid" and i == 4:
        weights["w"][0] = 0.0
        # Valid extra asset outside risk universe; must not be projected.
        alphas = {k: np.concatenate([v, [99_999_999 if k=="instrument_id" else 1.0]]) for k,v in alphas.items()}
    emit_daily_group(a,"barra/exposure",i,factors)
    emit_daily_group(a,"barra/weight",i,weights)
    emit_daily_group(a,"barra/raw_alpha",i,alphas,timing_target=True)


def make_ridge_day(a, i, p, seed, cov):
    n,k,gap = p["n"],p["k"],p["gap"]
    ids,x,y,w = ridge_arrays(i,n,k,cov,seed)
    split=max(1,k//2)
    pv=shuffled(frame(ids,x[:,:split],[f"alpha_{j:03d}" for j in range(split)]),seed,i,1)
    alt=shuffled(frame(ids,x[:,split:],[f"alpha_{j:03d}" for j in range(split,k)]),seed,i,2)
    weights={"instrument_id":ids.copy(),"w":w.copy()}
    label={"instrument_id":ids.copy(),"y":y.copy()}
    if a.scenario=="invalid" and i==1:
        weights["w"][0]=-1.0
    if a.scenario=="invalid" and i==3:
        pv["alpha_000"][0]=np.inf
    if a.scenario=="invalid" and i==4:
        weights["w"][0]=0.0
    emit_daily_group(a,"ridge/raw/pv",i,pv,timing_target=True)
    emit_daily_group(a,"ridge/raw/alt",i,alt,known_i=i+1,known_hour=11)
    emit_daily_group(a,"ridge/weight",i,weights,sample_day=True)
    if a.scenario=="timing" and i==5:
        # Arrives two sessions later than the required initial schedule.
        a.emit("ridge/label",i,label,known_i=i+gap+2,sample_day=True,
               fault="late_label")
    else:
        a.emit("ridge/label",i,label,known_i=i+gap,sample_day=True)


def make_seasonal(a,i,p,seed):
    """Scheduled sparse event; absence between events is NOT missing daily data."""
    if i%5==0:
        n=min(4,p["n"])
        ids=security_ids(n,i)
        rng=day_rng(seed,i,5)
        a.emit("aux/seasonal",i,{"instrument_id":ids,
               "report_period":np.full(n, a.calendar[i].isoformat(),dtype="U10"),
               "value":rng.normal(size=n)},known_i=i+1,known_hour=11)
    # No entry for non-scheduled sessions by design.


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=["barra","ridge"],required=True)
    parser.add_argument("--profile",required=True)
    parser.add_argument("--scenario",choices=LAB["mock"]["scenarios"],default="base")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--coverage",type=float)
    parser.add_argument("--mask-case",choices=LAB["barra"]["mask_cases"],default="shared")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(argv)
    cfg=LAB[args.case]
    if args.profile not in cfg["profiles"]:
        parser.error(f"profile must be one of {list(cfg['profiles'])}")
    p=cfg["profiles"][args.profile]
    seed=cfg["seed"] if args.seed is None else args.seed
    cov=p.get("coverage", .83 if args.profile=="tiny" else .99) if args.coverage is None else args.coverage
    if not 0 <= cov <= 1:
        parser.error("coverage must lie in [0,1]")
    if not args.dry_run and args.out is None:
        parser.error("--out required for Parquet writing")
    if args.case=="ridge" and args.mask_case!="shared":
        parser.error("mask-case applies only to barra")
    days=p["days"]
    cal=trading_calendar(days+LAB["mock"]["extra_calendar_sessions"], LAB["mock"]["start_date"])
    out=args.out or Path("dry_run_only")
    a=Archive(out,cal,args.scenario,args.dry_run)
    # dry-run covers all tiny sessions and a two-day preview for larger profiles
    iterate=days if not args.dry_run or args.profile=="tiny" else min(2, days)
    if not args.dry_run:
        (out/"calendar.json").write_text(json.dumps({
            "synthetic":True,"timezone":"+08:00","cutoff_local":"08:30:00",
            "sessions":[x.isoformat() for x in cal],
            "raw_data_days":[x.isoformat() for x in cal[:days]],
            "output_use_days":[x.isoformat() for x in cal[1:days+1]],
            "scheduled_seasonal_indices":list(range(0,days,5)),
            "note":"Toy weekday calendar with one explicit holiday; not a real exchange calendar."
        },indent=2))
    try:
        for i in range(iterate):
            if args.case=="barra":
                make_barra_day(a,i,p,seed,cov,args.mask_case)
            else:
                make_ridge_day(a,i,p,seed,cov)
            make_seasonal(a,i,p,seed)
    finally:
        a.close()
    report={"status":"dry_run" if args.dry_run else "complete",
            "case":args.case,"profile":args.profile,"profile_params":p,
            "seed":seed,"coverage":cov,"scenario":args.scenario,
            "mask_case":args.mask_case,"days_generated_or_previewed":iterate,
            "planned_days":days,"counts":a.counts,
            "actual_data_kind":"synthetic","generator_version":LAB["version"],
            "manifest_note":"Offline archive only; enforce file-day and available_time before use."}
    if not args.dry_run:
        (out/"run_manifest.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    sys.exit(main())
