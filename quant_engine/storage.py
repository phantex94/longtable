"""PIT partition reads and the output store (stage -> verify -> single-writer commit).

A committed output is visible only through its line in receipts.jsonl; files
without a receipt (crash, half-write) are invisible and never overwritten.
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from .catalog import Catalog
from .profiling import Stopwatch
from .records import PartitionRef, Reason, Receipt, Refusal, Status
from .temporal import known_ns, to_ns

_STAGE_SEQUENCE = itertools.count()


def read_partition(catalog: Catalog, ref: PartitionRef, columns: tuple[str, ...],
                   cutoff: datetime, *, purpose: str = "read") -> tuple[pl.DataFrame, int]:
    """Projected read of one partition; rows known after cutoff are dropped and counted."""
    with catalog.watch.section("read"):
        return _read_partition(catalog, ref, columns, cutoff, purpose)


def _read_partition(catalog: Catalog, ref: PartitionRef, columns: tuple[str, ...], cutoff: datetime,
                    purpose: str) -> tuple[pl.DataFrame, int]:
    path = catalog.path(ref)
    schema = pl.read_parquet_schema(path)
    missing = [c for c in ("instrument_id", "available_time", *columns) if c not in schema]
    if missing:
        raise Refusal(Reason.INVALID_INPUT, {"partition": ref.snapshot_id, "missing_columns": missing})
    catalog.read_log.append((ref.snapshot_id, purpose))
    frame = pl.scan_parquet(path).select("instrument_id", "available_time", *columns).collect()
    keep = known_ns(frame["available_time"], ref.snapshot_id) <= to_ns(cutoff)
    kept = frame.filter(keep).drop("available_time")
    return kept, frame.height - kept.height


def canonical_bits(values: np.ndarray) -> np.ndarray:
    """Float64 bit pattern with one canonical NaN; NaN payload is not a business value."""
    arr = np.ascontiguousarray(values, dtype=np.float64).copy()
    arr[np.isnan(arr)] = np.nan
    return arr.view(np.int64)


def frames_identical(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    """Exact equality: same columns, dtypes, keys and float bit patterns (NaN canonical)."""
    if a.columns != b.columns or a.dtypes != b.dtypes or a.height != b.height:
        return False
    for name, dtype in zip(a.columns, a.dtypes):
        if dtype.is_float():
            if not np.array_equal(canonical_bits(a[name].to_numpy()), canonical_bits(b[name].to_numpy())):
                return False
        elif not a[name].equals(b[name]):
            return False
    return True


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class InjectedCrash(RuntimeError):
    """Test-only fault: the writer died at a declared point."""


@dataclass(frozen=True)
class StagedOutput:
    receipt: Receipt
    frame: pl.DataFrame | None
    staging_path: Path | None


PROVENANCE_FIELDS = ("status", "requested_di", "resolved_di", "origin_data_day", "fallback_depth",
                     "fallback_reason", "source_file_days", "source_snapshots", "parents",
                     "operator_version", "model_ref", "row_count")


def _receipt_from_json(raw: dict) -> Receipt:
    return Receipt(**{**raw, "status": Status(raw["status"])})


class OutputStore:
    """Committed outputs and artifacts of one store root; receipts.jsonl is the visibility log."""

    def __init__(self, root: Path, *, crash_at: str | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "_staging").mkdir(exist_ok=True)
        self.log = self.root / "receipts.jsonl"
        self.log.touch()
        self.crash_at = crash_at  # None | "after_stage" | "after_publish"
        self._parsed: list[Receipt] = []
        self._parsed_bytes = 0
        self._latest: dict[str, Receipt] = {}
        self.watch = Stopwatch()  # the Engine shares its own

    @contextmanager
    def _lock(self):
        with open(self.root / ".writer.lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def receipts(self, kind: str | None = None) -> list[Receipt]:
        """Committed receipts; a torn last line (writer died mid-append) is invisible."""
        self._refresh()
        return [r for r in self._parsed if kind is None or r.kind == kind]

    def _refresh(self) -> None:
        """Parse only the complete lines appended since the last call."""
        with self.watch.section("receipt_index"):
            self._refresh_tail()

    def _refresh_tail(self) -> None:
        with self.log.open("rb") as handle:
            if handle.seek(0, os.SEEK_END) < self._parsed_bytes:   # log replaced: parse from scratch
                self._parsed, self._parsed_bytes, self._latest = [], 0, {}
            handle.seek(self._parsed_bytes)
            tail = handle.read()
        complete = tail[: tail.rfind(b"\n") + 1]
        for text in complete.decode("utf8").splitlines():
            if text.strip():
                receipt = _receipt_from_json(json.loads(text))
                self._parsed.append(receipt)
                self._latest[receipt.key] = receipt
        self._parsed_bytes += len(complete)

    def receipt(self, group: str, use_day: str, snapshot: str, kind: str = "alpha") -> Receipt | None:
        self._refresh()
        return self._latest.get(f"{kind}:{group}:{use_day}:{snapshot}")

    def read(self, receipt: Receipt) -> pl.DataFrame:
        if receipt.path is None:
            raise Refusal(Reason.NO_LEGAL_PREDECESSOR, {"receipt": receipt.key, "status": receipt.status})
        with self.watch.section("output_read"):
            return pl.read_parquet(self.root / receipt.path)

    def stage(self, draft: Receipt, frame: pl.DataFrame | None) -> StagedOutput:
        """Write the frame to staging and verify it reads back with unique keys."""
        if frame is None:
            return StagedOutput(replace(draft, row_count=0, path=None), None, None)
        key = [c for c in ("instrument_id", "segment_pos") if c in frame.columns]   # segmented: one row per value
        if key and frame.select(key).is_duplicated().any():
            raise Refusal(Reason.INVALID_INPUT, {"output": draft.key, "duplicate_keys": True})
        name = f"{draft.kind}-{draft.output_group}-{draft.use_day}-pid{os.getpid()}-n{next(_STAGE_SEQUENCE)}.parquet"
        path = self.root / "_staging" / name.replace("/", "_")
        with self.watch.section("write"):
            frame.write_parquet(path)
        with self.watch.section("verify"):
            back = pl.read_parquet(path)
            if not frames_identical(back, frame):
                raise Refusal(Reason.CORRUPT_PARTITION, {"staging": str(path)})
        if self.crash_at == "after_stage":
            raise InjectedCrash("after_stage")
        return StagedOutput(replace(draft, row_count=frame.height), frame, path)

    def commit(self, staged: StagedOutput) -> Receipt:
        """Single-writer publish; an equal retry is a no-op, a different one is refused."""
        with self.watch.section("commit"):
            return self._commit(staged)

    def _commit(self, staged: StagedOutput) -> Receipt:
        draft = staged.receipt
        with self._lock():
            existing = self.receipt(draft.output_group, draft.use_day, draft.snapshot, draft.kind)
            if existing is not None:
                same = (all(getattr(existing, f) == getattr(draft, f) for f in PROVENANCE_FIELDS)
                        and existing.diagnostics == json.loads(json.dumps(draft.diagnostics, default=str)))
                if same and staged.frame is not None:
                    same = frames_identical(self.read(existing), staged.frame)
                if staged.staging_path is not None:
                    staged.staging_path.unlink(missing_ok=True)
                if not same:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"key": draft.key})
                return existing
            self._drop_torn_tail()
            seq = len(self.log.read_text().splitlines()) + 1
            path = None
            if staged.staging_path is not None:
                folder = Path(draft.kind) / draft.output_group / f"use_day={draft.use_day}"
                rel = folder / f"commit{seq:06d}.parquet"
                attempt = 1
                while (self.root / rel).exists():  # orphan of a crashed publish: never overwrite it
                    attempt += 1
                    rel = folder / f"commit{seq:06d}-attempt{attempt}.parquet"
                (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
                with self.watch.section("fsync"):
                    _fsync_file(staged.staging_path)
                os.replace(staged.staging_path, self.root / rel)
                with self.watch.section("fsync"):
                    _fsync_dir((self.root / rel).parent)
                path = rel.as_posix()
            if self.crash_at == "after_publish":
                raise InjectedCrash("after_publish")
            receipt = replace(draft, path=path, commit_seq=seq)
            with self.log.open("a", encoding="utf8") as handle:
                handle.write(json.dumps(asdict(receipt), ensure_ascii=False, default=str) + "\n")
                handle.flush()
                with self.watch.section("fsync"):
                    os.fsync(handle.fileno())
            return receipt

    def _drop_torn_tail(self) -> None:
        """Under the writer lock: cut a partial last line so the next append starts clean."""
        data = self.log.read_bytes()
        if data and not data.endswith(b"\n"):
            with self.log.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)

    def put_artifact(self, kind: str, group: str, day: str, frame: pl.DataFrame, *,
                     snapshot: str, diagnostics: dict | None = None) -> Receipt:
        """Commit a non-LongTable artifact (daily stats, candidate model, pin) by readable key."""
        if kind == "alpha":
            raise Refusal(Reason.INVALID_INPUT, {"artifact_kind": kind})
        draft = Receipt(output_group=group, use_day=day, requested_di=day, resolved_di=day,
                        origin_data_day=None, status=Status.FRESH, fallback_depth=0, fallback_reason=None,
                        source_file_days={}, source_snapshots=[], cutoff="", parents=[],
                        operator_version="", model_ref=None, path=None, row_count=0, commit_seq=0,
                        snapshot=snapshot, release_gate=[], kind=kind, diagnostics=diagnostics or {})
        return self.commit(self.stage(draft, frame))

    def visible_files(self) -> set[str]:
        return {r.path for r in self.receipts() if r.path}
