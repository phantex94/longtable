"""Dataset registry, source manifest and PIT version selection.

A partition is usable only if the manifest says committed, its available_time
is <= cutoff and its file is complete; file existence alone proves nothing.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import pyarrow.parquet as pq

from .profiling import Stopwatch
from .records import PartitionRef, Reason, Refusal, SourceSpec
from .temporal import parse_time


class DatasetRegistry:
    """config/datasets.json: per-source shift, grain and update schedule."""

    def __init__(self, datasets: dict[str, dict]):
        self.datasets = datasets

    @classmethod
    def load(cls, path: Path) -> DatasetRegistry:
        return cls(json.loads(Path(path).read_text())["datasets"])

    def spec(self, dataset: str, columns: tuple[str, ...], *, lookback_sessions: int = 0,
             shift_override: int | None = None) -> SourceSpec:
        if dataset not in self.datasets:
            raise Refusal(Reason.INVALID_INPUT, {"unknown_dataset": dataset})
        raw = self.datasets[dataset]
        shift = raw["di_shift_back_days"] if shift_override is None else shift_override
        if not isinstance(shift, int) or shift < 0:
            raise Refusal(Reason.INVALID_INPUT, {"dataset": dataset, "di_shift_back_days": shift})
        return SourceSpec(dataset, tuple(columns), shift, raw["grain"],
                          raw.get("expected_update", "each_sample"), lookback_sessions)


def _ref(line: dict) -> PartitionRef:
    return PartitionRef(
        dataset=line["dataset"], file_day=date.fromisoformat(line["file_day"]),
        revision_id=line["revision_id"], status=line["status"], path=line.get("path"),
        available_time=parse_time(line["available_time"]), row_count=line.get("row_count"),
        snapshot_id=line["snapshot_id"])


def select_version(refs: tuple[PartitionRef, ...], cutoff: datetime) -> tuple[PartitionRef | None, Reason | None]:
    """r* = argmax over committed versions with available_time <= cutoff of (available_time, revision)."""
    committed = [r for r in refs if r.status == "committed"]
    visible = [r for r in committed if r.available_time <= cutoff]
    if visible:
        return max(visible, key=lambda r: (r.available_time, r.revision_id)), None
    if committed:
        return None, Reason.NOT_AVAILABLE_AT_CUTOFF
    if any(r.status not in ("committed", "missing") for r in refs):
        return None, Reason.NOT_COMMITTED
    return None, Reason.MISSING_PARTITION


class Catalog:
    """One frozen input snapshot: data root + manifest + registry."""

    def __init__(self, root: Path, registry: DatasetRegistry, *, snapshot: str | None = None,
                 _lines: dict[tuple[str, date], list[PartitionRef]] | None = None,
                 _integrity: dict[str, bool] | None = None):
        self.root = Path(root)
        self.registry = registry
        self.snapshot = snapshot or self.root.name
        if _lines is not None:
            self._lines = _lines
        else:
            self._lines: dict[tuple[str, date], list[PartitionRef]] = defaultdict(list)
            for text in (self.root / "partitions.jsonl").read_text().splitlines():
                if text.strip():
                    ref = _ref(json.loads(text))
                    self._lines[(ref.dataset, ref.file_day)].append(ref)
        self._integrity: dict[str, bool] = _integrity if _integrity is not None else {}
        self.read_log: list[tuple[str, str]] = []  # (snapshot_id, purpose) per physical open
        self.watch = Stopwatch()  # shared with the Engine's planner and store

    def entries(self, dataset: str, file_day: date) -> tuple[PartitionRef, ...]:
        return tuple(self._lines.get((dataset, file_day), ()))

    def file_days(self, dataset: str) -> list[date]:
        return sorted(d for (ds, d) in self._lines if ds == dataset)

    def path(self, ref: PartitionRef) -> Path:
        return self.root / ref.path

    def complete(self, ref: PartitionRef) -> bool:
        """Footer readable and row count equals the manifest; one check per partition."""
        if ref.snapshot_id not in self._integrity:
            with self.watch.section("preflight"):
                ok = ref.path is not None and self.path(ref).is_file()
                if ok:
                    try:
                        with open(self.path(ref), "rb") as handle:
                            rows = pq.read_metadata(handle).num_rows
                        ok = rows == ref.row_count
                    except Exception:  # unreadable footer is a corrupt partition, not a crash
                        ok = False
                self.read_log.append((ref.snapshot_id, "integrity"))
                self._integrity[ref.snapshot_id] = ok
        return self._integrity[ref.snapshot_id]

    def resolve(self, dataset: str, file_day: date, cutoff: datetime) -> tuple[PartitionRef | None, Reason | None]:
        """Legal, complete version of one partition at cutoff, or the reason it is not there."""
        ref, reason = select_version(self.entries(dataset, file_day), cutoff)
        if ref is not None and not self.complete(ref):
            return None, Reason.CORRUPT_PARTITION
        return ref, reason

    def asof_events(self, dataset: str, through_day: date,
                    cutoff: datetime) -> tuple[tuple[PartitionRef, ...], Reason | None]:
        """Sparse carry-in: latest legal version of every event day <= through_day.

        Events not yet known are skipped; a known but corrupt event is a reason, not a skip.
        """
        out = []
        for d in self.file_days(dataset):
            if d <= through_day:
                ref, reason = self.resolve(dataset, d, cutoff)
                if reason == Reason.CORRUPT_PARTITION:
                    return tuple(out), reason
                if ref is not None:
                    out.append(ref)
        return tuple(out), None
