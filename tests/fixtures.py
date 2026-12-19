"""Test-local fixture builder: runs mock/generate.py, then edits only the *copy*.

Scenarios the generator lacks (shift 2, mixed row times, corrupt files, label
revisions, custom calendars) are added here; mock/ itself is never changed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "configs" / "datasets.json"


def generate(out: Path, case: str, scenario: str, profile: str = "tiny") -> Path:
    cmd = [sys.executable, str(ROOT / "mock" / "generate.py"), "--case", case, "--profile", profile,
           "--scenario", scenario, "--out", str(out)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    return out


def copy_fixture(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def sessions(root: Path) -> list[date]:
    """Hand reference: the fixture's own calendar list (never the engine's prev_td)."""
    return [date.fromisoformat(s) for s in json.loads((root / "calendar.json").read_text())["sessions"]]


def manifest(root: Path) -> list[dict]:
    return [json.loads(t) for t in (root / "partitions.jsonl").read_text().splitlines() if t.strip()]


def write_manifest(root: Path, lines: list[dict]) -> None:
    (root / "partitions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def edit_line(root: Path, dataset: str, file_day: date, **changes) -> None:
    lines = manifest(root)
    hit = [x for x in lines if x["dataset"] == dataset and x["file_day"] == file_day.isoformat()]
    assert hit, (dataset, file_day)
    for x in hit:
        x.update(changes)
    write_manifest(root, lines)


def mark_missing(root: Path, dataset: str, file_day: date) -> None:
    edit_line(root, dataset, file_day, status="missing", path=None, row_count=None,
              fault="test_expected_partition_missing")


def partition_path(root: Path, dataset: str, file_day: date, revision: str = "r0") -> Path:
    line = next(x for x in manifest(root) if x["dataset"] == dataset and x["file_day"] == file_day.isoformat()
                and x["revision_id"] == revision)
    return root / line["path"]


def write_partition(root: Path, dataset: str, file_day: date, columns: dict, available_time: str, *,
                    revision: str = "r0", row_times: list[str] | None = None, sample_day: bool = False) -> None:
    """Write one Parquet partition plus its manifest line (used for added revisions and custom calendars)."""
    d = file_day.isoformat()
    n = len(columns["instrument_id"])
    rel = Path(dataset) / f"date={d}" / (f"revision={revision}" if revision != "r0" else "") / f"{d}.parquet"
    rel = Path(*[p for p in rel.parts if p])
    extra = {"date": [d] * n, "available_time": row_times or [available_time] * n, "revision_id": [revision] * n}
    if sample_day:
        extra["sample_data_day"] = [d] * n
    frame = pl.DataFrame({**{k: pl.Series(k, v, dtype=pl.String) for k, v in extra.items()},
                          "instrument_id": pl.Series(np.asarray(columns["instrument_id"], dtype=np.int64)),
                          **{k: pl.Series(k, np.asarray(v, dtype=np.float64)) for k, v in columns.items()
                             if k != "instrument_id"}})
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(root / rel)
    entry = {"dataset": dataset, "file_day": d, "source_file_day": d, "revision_id": revision,
             "status": "committed", "expected_update": "each_session", "di_shift_back_days": 0,
             "available_time": available_time, "recorded_time": available_time,
             "snapshot_id": f"{dataset}:{d}:{revision}", "path": rel.as_posix(), "row_count": n, "fault": None}
    if sample_day:
        entry["sample_data_day"] = d
    path = root / "partitions.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_raw(root: Path, dataset: str, file_day: date, revision: str = "r0") -> pl.DataFrame:
    return pl.read_parquet(partition_path(root, dataset, file_day, revision))


def custom_calendar(root: Path, days: list[date], timezone: str = "+08:00", cutoff: str = "08:30:00") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "calendar.json").write_text(json.dumps({"synthetic": True, "timezone": timezone, "cutoff_local": cutoff,
                                                    "sessions": [d.isoformat() for d in days]}))
    (root / "partitions.jsonl").write_text("")
