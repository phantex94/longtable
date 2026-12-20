"""PIT partition reads and the output store (stage -> verify -> single-writer commit).

A committed output is visible only through its line in receipts.jsonl; files
without a receipt (crash, half-write) are invisible and never overwritten.
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from .catalog import Catalog
from .owned import ensure_target, owned
from .profiling import Stopwatch
from .records import (DECOMP_MODES, DayPlan, PartitionRef, Reason, Receipt, Refusal, Status,
                      receipt_key, semantic_version)
from .temporal import known_ns, to_ns
from .utils import fallback_logging
from .utils.columns import projected_columns, validate_nulls, validate_schema
from .utils.config import REGION_CODE, ROOT, region_name
from .utils.dictionary import AlphaDictionary
from .utils.receipts import decode_receipt, encode_receipt
from .utils.specs import SpecLedger, spec_ref

_STAGE_SEQUENCE = itertools.count()
_TAIL_CHUNK = 4096
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _thread_lock_for(root: Path) -> threading.Lock:
    key = root.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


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
    fallback_trigger: dict | None = None
    origin: DayPlan | None = None
    descriptions: dict = field(default_factory=dict)


def _declared_alpha(receipt: Receipt) -> bool:
    binding = receipt.diagnostics.get("binding", {})
    return receipt.kind == "alpha" and (receipt.spec_ref is not None or "outputs" in binding)


def _verify_alpha(staged: StagedOutput) -> None:
    """Recheck the final staged bytes against the declaration before publishing any batch member."""
    receipt, frame, path = staged.receipt, staged.frame, staged.staging_path
    if frame is None and path is None and receipt.status not in (Status.FRESH, Status.FALLBACK):
        return
    if frame is None or path is None or receipt.status not in (Status.FRESH, Status.FALLBACK):
        raise Refusal(Reason.INVALID_INPUT, {"receipt": receipt.key, "status": receipt.status})
    try:
        footer = pq.read_metadata(path)
        schema = pl.Schema(footer.schema.to_arrow_schema())
    except (OSError, ValueError, TypeError, pl.exceptions.PolarsError) as exc:
        raise Refusal(Reason.CORRUPT_PARTITION, {"receipt": receipt.key, "footer": str(exc)}) from exc
    validate_schema(receipt, schema)
    if not (receipt.row_count == frame.height == footer.num_rows) or list(frame.schema.items()) != list(schema.items()):
        raise Refusal(Reason.CORRUPT_PARTITION, {"receipt": receipt.key, "staging": "schema or row count changed"})
    validate_nulls(receipt, frame)


PROVENANCE_FIELDS = ("status", "requested_di", "resolved_di", "origin_data_day", "fallback_depth",
                     "fallback_reason", "source_file_days", "source_snapshots", "parents",
                     "decomp_mode", "model_ref", "row_count", "region", "model_id", "factor_count")


def region_store_root(store: Path | str, region: str = "DEFAULT") -> Path:
    """Keep legacy store/alpha and put each named market's writer under store/<region>/alpha."""
    root = Path(store)
    return root / "alpha" if region_name(region) == "DEFAULT" else root / region / "alpha"


def _store_region(root: Path) -> str:
    """Reserve store/<code>/alpha and registered markets without claiming legacy paths like B3/alpha."""
    code = root.parent.name
    if root.name != "alpha" or not REGION_CODE.fullmatch(code):
        return "DEFAULT"
    if root.parent.parent.name == "store" or (ROOT / "configs/regions" / f"{code}.yaml").is_file():
        return code
    return "DEFAULT"


def _extract_str(line: bytes, marker: bytes, start: int, end: int) -> tuple[str, int] | None:
    i = line.find(marker, start, end)
    if i < 0:
        return None
    vstart = i + len(marker)
    vend = line.find(b'"', vstart, end)
    if vend < 0:
        return None
    raw = line[vstart:vend]
    if b"\\" in raw:
        return None
    return raw.decode("utf8"), vend + 1


class _Entry(NamedTuple):
    offset: int
    length: int
    kind: str
    key: str
    spec_ref: str = ""

    def line(self) -> str:
        return "\t".join(map(str, self)) + "\n"


def _index_entry(offset: int, line: bytes) -> _Entry:
    """Skip the large inline bindings of historical receipts when rebuilding the index."""
    if line.startswith(b'{"output_group": "') and b'"spec_ref":' not in line and b'"decomp_mode":' not in line:
        diag_pos = line.find(b', "diagnostics":')
        if diag_pos > 0:
            og = _extract_str(line, b'"output_group": "', 0, diag_pos)
            if og is not None:
                ud = _extract_str(line, b', "use_day": "', og[1], diag_pos)
                if ud is not None:
                    seq_pos = line.find(b', "commit_seq": ', ud[1], diag_pos)
                    if seq_pos > 0:
                        sn = _extract_str(line, b', "snapshot": "', seq_pos, diag_pos)
                        if sn is not None:
                            kd = _extract_str(line, b', "kind": "', sn[1], diag_pos)
                            if kd is not None:
                                return _Entry(offset, len(line), kd[0], f"{kd[0]}:{og[0]}:{ud[0]}:{sn[0]}")
    raw = json.loads(line)
    kind = raw.get("kind", "alpha")
    key = receipt_key(kind, raw["output_group"], raw["use_day"], raw["snapshot"], raw.get("decomp_mode"))
    return _Entry(offset, len(line), kind, key, raw.get("spec_ref") or "")


def _check_unique_keys(draft: Receipt, frame: pl.DataFrame) -> None:
    key = [c for c in ("instrument_id", "segment_pos") if c in frame.columns]
    if not key or frame.height <= 1:
        return
    if key == ["instrument_id"] and frame["instrument_id"].dtype.is_integer():
        ids = frame["instrument_id"].to_numpy()
        if (ids[1:] > ids[:-1]).all():
            return
    if frame.select(key).is_duplicated().any():
        raise Refusal(Reason.INVALID_INPUT, {"output": draft.key, "duplicate_keys": True})


def _same_receipt(a: Receipt, b: Receipt) -> bool:
    if semantic_version(a.operator_version) != semantic_version(b.operator_version):
        return False
    if not all(getattr(a, f) == getattr(b, f) for f in PROVENANCE_FIELDS):
        return False
    if a.diagnostics == b.diagnostics:
        return True
    return (json.loads(json.dumps(a.diagnostics, default=str))
            == json.loads(json.dumps(b.diagnostics, default=str)))


class OutputStore:
    """Committed outputs and artifacts of one store root; receipts.jsonl is the visibility log."""

    def __init__(self, root: Path, *, crash_at: str | None = None):
        self.root = Path(root)
        self.region = _store_region(self.root.absolute())
        physical_region = _store_region(self.root.resolve())
        if self.region != physical_region:
            raise Refusal(Reason.INVALID_INPUT, {"store_region": self.region, "physical_region": physical_region})
        self.root.mkdir(parents=True, exist_ok=True)
        if self.region != "DEFAULT" and not owned(self.root):
            ensure_target(self.root)
        (self.root / "_staging").mkdir(exist_ok=True)
        self.log = self.root / "receipts.jsonl"
        if not self.log.exists():
            self.log.touch()
        self.specs = SpecLedger(self.root)
        self.dictionary = AlphaDictionary(self.root)
        self._idx_path = self.root / ".receipts.idx"
        self.crash_at = crash_at
        self._entries: list[_Entry] = []
        self._inline: list[int] = []
        self._verified = 0
        self._latest_idx: dict[str, int] = {}
        self._parsed: dict[int, Receipt] = {}
        self._parsed_bytes = 0
        self._latest: dict[str, Receipt] = {}
        self._stat_sig: tuple[int, int, int] | None = None
        self._created_dirs: set[Path] = set()
        self.commit_count = 0
        self.watch = Stopwatch()  # the Engine shares its own

    def require_region(self, region: str) -> None:
        """Refuse unscoped writers, including aliases pointing into another market."""
        if self.region != region:
            raise Refusal(Reason.INVALID_INPUT, {"store_region": self.region, "expected_region": region})

    @contextmanager
    def _lock(self):
        with _thread_lock_for(self.root):
            with open(self.root / ".writer.lock", "a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _reset_index(self) -> None:
        self._entries.clear()
        self._inline.clear()
        self._verified = 0
        self._latest_idx.clear()
        self._parsed.clear()
        self._latest.clear()
        self._parsed_bytes = 0
        self._stat_sig = None

    def _try_load_idx(self, log_handle, log_size: int) -> bool:
        """Load disposable byte-offset index if verified against receipts.jsonl boundaries."""
        if not self._idx_path.is_file():
            return False
        try:
            raw = self._idx_path.read_bytes()
        except OSError:
            return False
        cut = raw.rfind(b"\n")
        if cut < 0:
            return False
        entries: list[_Entry] = []
        latest: dict[str, int] = {}
        self.specs.refresh()
        try:
            for line in raw[:cut].decode("utf8").splitlines():
                if not line:
                    continue
                off_s, len_s, kind, key, *ref = line.split("\t")
                if len(ref) > 1 or (ref and ref[0] and ref[0] not in self.specs):
                    return False
                idx = len(entries)
                entries.append(_Entry(int(off_s), int(len_s), kind, key, *ref))
                latest[key] = idx
        except (ValueError, UnicodeDecodeError):
            return False
        if not entries:
            return False
        end = entries[-1].offset + entries[-1].length
        if end > log_size:
            return False
        # Verify first and last entry directly against receipts.jsonl (no hashes, pure content check).
        for entry in (entries[0], entries[-1]):
            log_handle.seek(entry.offset)
            chunk = log_handle.read(entry.length)
            if len(chunk) != entry.length or not chunk.endswith(b"\n"):
                return False
            try:
                if _index_entry(entry.offset, chunk) != entry:
                    return False
            except (ValueError, KeyError):
                return False
        self._entries = entries
        self._latest_idx = latest
        self._parsed_bytes = end
        return True

    def _materialize(self, idx: int, handle=None, *, cache: bool = True) -> Receipt:
        hit = self._parsed.get(idx)
        if hit is not None:
            return hit
        entry = self._entries[idx]
        if handle is None:
            with self.log.open("rb") as h:
                return self._materialize(idx, h, cache=cache)
        handle.seek(entry.offset)
        raw = handle.read(entry.length)

        def by_seq(seq):
            if seq > idx:
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": entry.key, "parent_seq": seq})
            return self._materialize(seq - 1, handle)

        rec = decode_receipt(json.loads(raw), self.specs, by_seq)
        self.require_region(rec.region)
        if rec.spec_ref and (rec.key != entry.key or rec.commit_seq != idx + 1 or rec.spec_ref != entry.spec_ref):
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": entry.key, "commit_seq": rec.commit_seq})
        if cache:
            self._parsed[idx] = rec
            if self._latest_idx.get(entry.key) == idx:
                self._latest[entry.key] = rec
        return rec

    def _inline_receipts(self, groups: set[str]):
        """Stream matching pre-upgrade rows only when first registering a contract."""
        if self._inline:
            prefixes = tuple(f"alpha:{group}:" for group in groups)
            with self.log.open("rb") as handle:
                for i in self._inline:
                    if self._entries[i].key.startswith(prefixes):
                        yield self._materialize(i, handle, cache=False)

    def receipts(self, kind: str | None = None) -> list[Receipt]:
        """Committed receipts; a torn last line (writer died mid-append) is invisible."""
        self._refresh()
        wanted = [i for i, e in enumerate(self._entries) if kind is None or e.kind == kind]
        if any(i not in self._parsed for i in wanted):
            with self.log.open("rb") as handle:
                return [self._materialize(i, handle) for i in wanted]
        return [self._parsed[i] for i in wanted]

    def _refresh(self) -> None:
        """Index only the complete lines appended since the last call."""
        with self.watch.section("receipt_index"):
            self._refresh_tail()
            self.specs.refresh()
            while self._verified < len(self._entries):
                entry = self._entries[self._verified]
                ref = entry.spec_ref
                if ref and ref not in self.specs:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": entry.key, "missing_spec": ref})
                if entry.kind == "alpha" and not ref:
                    self._inline.append(self._verified)
                self._verified += 1

    def _refresh_tail(self) -> None:
        st = os.stat(self.log)
        sig = (st.st_ino, st.st_size, st.st_mtime_ns)
        if sig == self._stat_sig:
            return
        if self._stat_sig is not None and (st.st_ino != self._stat_sig[0] or st.st_size < self._parsed_bytes):
            self._reset_index()
        if st.st_size > self._parsed_bytes:
            with self.log.open("rb") as handle:
                if self._parsed_bytes == 0 and st.st_size > 0:
                    self._try_load_idx(handle, st.st_size)
                if st.st_size > self._parsed_bytes:
                    handle.seek(self._parsed_bytes)
                    for line in handle:
                        if not line.endswith(b"\n"):
                            break
                        if line.strip():
                            entry = _index_entry(self._parsed_bytes, line)
                            self._latest_idx[entry.key] = len(self._entries)
                            self._entries.append(entry)
                            self._latest.pop(entry.key, None)
                        self._parsed_bytes += len(line)
        self._stat_sig = sig

    def _receipt_loaded(self, key: str) -> Receipt | None:
        idx = self._latest_idx.get(key)
        return None if idx is None else self._materialize(idx)

    def preload_keys(self, keys: Sequence[str]) -> None:
        """Materialize multiple already-indexed receipt keys through a single file handle."""
        todo = [self._latest_idx[k] for k in keys if k in self._latest_idx and self._latest_idx[k] not in self._parsed]
        if not todo:
            return
        with self.log.open("rb") as handle:
            for idx in todo:
                self._materialize(idx, handle)

    def _alpha_receipt(self, group: str, use_day: str, snapshot: str, mode: str | None) -> Receipt | None:
        if mode is not None:
            if mode not in DECOMP_MODES:
                raise Refusal(Reason.INVALID_INPUT, {"decomp_mode": mode})
            hit = self._receipt_loaded(receipt_key("alpha", group, use_day, snapshot, mode))
            if hit is not None:
                return hit
        # Historical L2 receipts used the unqualified key for every mode.
        base = self._receipt_loaded(receipt_key("alpha", group, use_day, snapshot))
        if mode is not None:
            return base if base is not None and base.decomp_mode == mode else None
        found = base
        for tag in DECOMP_MODES:
            tagged = self._receipt_loaded(receipt_key("alpha", group, use_day, snapshot, tag))
            if tagged is not None:
                if found is not None:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"group": group, "select": "decomp_mode"})
                found = tagged
        return found

    def receipt(self, group: str, use_day: str, snapshot: str, kind: str = "alpha", *,
                decomp_mode: str | None = None) -> Receipt | None:
        self._refresh()
        if kind == "alpha":
            return self._alpha_receipt(group, use_day, snapshot, decomp_mode)
        return self._receipt_loaded(receipt_key(kind, group, use_day, snapshot))

    def read(self, receipt: Receipt, columns: Sequence[str] | None = None, include_marks: bool = True) -> pl.DataFrame:
        """Validate the footer before pushing the requested alpha fields into the Parquet scan."""
        self.require_region(receipt.region)
        if receipt.path is None:
            raise Refusal(Reason.NO_LEGAL_PREDECESSOR, {"receipt": receipt.key, "status": receipt.status})
        with self.watch.section("output_read"):
            path = self.root / receipt.path
            schema = pl.read_parquet_schema(path)
            if receipt.kind == "alpha":
                validate_schema(receipt, schema, reading=True)
                needed = projected_columns(schema, columns, include_marks)
            else:
                needed = list(schema) if columns is None else columns
            return pl.scan_parquet(path).select(pl.selectors.by_name(needed)).collect()

    def _stage(self, draft: Receipt, frame: pl.DataFrame | None, *, verify_full: bool) -> StagedOutput:
        self.require_region(draft.region)
        if draft.spec_ref and not draft.commit_seq:
            draft = replace(draft, spec_ref=spec_ref(draft.alpha_id))
        if frame is None:
            return StagedOutput(replace(draft, row_count=0, path=None), None, None)
        _check_unique_keys(draft, frame)
        name = f"{draft.kind}-{draft.output_group}-{draft.use_day}-pid{os.getpid()}-n{next(_STAGE_SEQUENCE)}.parquet"
        path = self.root / "_staging" / name.replace("/", "_")
        with self.watch.section("write"):
            frame.write_parquet(path, compression="snappy", statistics=False)
        with self.watch.section("verify"):
            if verify_full:
                back = pl.read_parquet(path)
                if not frames_identical(back, frame):
                    raise Refusal(Reason.CORRUPT_PARTITION, {"staging": str(path)})
            else:
                try:
                    with open(path, "rb") as handle:
                        meta = pq.read_metadata(handle)
                    ok = meta.num_rows == frame.height and meta.schema.to_arrow_schema().names == frame.columns
                except Exception:
                    ok = False
                if not ok:
                    raise Refusal(Reason.CORRUPT_PARTITION, {"staging": str(path)})
        if self.crash_at == "after_stage":
            raise InjectedCrash("after_stage")
        return StagedOutput(replace(draft, row_count=frame.height), frame, path)

    def stage(self, draft: Receipt, frame: pl.DataFrame | None) -> StagedOutput:
        """Write the frame to staging and verify unique keys plus Parquet footer, schema and row count."""
        return self._stage(draft, frame, verify_full=False)

    def stage_fast(self, draft: Receipt, frame: pl.DataFrame | None) -> StagedOutput:
        """Stage with Parquet footer/schema/row-count integrity check (respects test subclasses of stage)."""
        if type(self).stage is not OutputStore.stage:
            return self.stage(draft, frame)
        return self._stage(draft, frame, verify_full=False)

    def commit(self, staged: StagedOutput, *, fsync_files: bool = False) -> Receipt:
        """Single-writer publish; an equal retry is a no-op, a different one is refused."""
        return self.commit_batch((staged,), fsync_files=fsync_files)[0]

    def commit_batch(self, staged_list: Sequence[StagedOutput], *, fsync_files: bool = False) -> list[Receipt]:
        """Single-lock atomic batch publish with incremental O(1) receipts.jsonl append and one log fsync."""
        if not staged_list:
            return []
        with fallback_logging.operation(), self.watch.section("commit"):
            return self._commit_batch(staged_list, fsync_files=fsync_files)

    def _cleanup_staging(self, items: Sequence[StagedOutput]) -> None:
        for s in items:
            if s.staging_path is not None:
                s.staging_path.unlink(missing_ok=True)

    def refresh_dictionary(self, descriptions: dict) -> None:
        """Apply current descriptions on verified replay without appending a receipt or spec."""
        with self._lock():
            self._refresh()
            self.dictionary.refresh(len(self._entries))
            self._index_alphas(descriptions, {})

    def _index_alphas(self, descriptions: dict, frames: dict) -> None:
        for i in range(self.dictionary.commit_seq, len(self._entries)):
            if self._entries[i].kind == "alpha":
                self.dictionary.record(self._materialize(i, cache=False), frames.get(i + 1))
        if self.dictionary.publish(len(self._entries), descriptions):
            _fsync_dir(self.root)

    def _commit_batch(self, staged_list: Sequence[StagedOutput], *, fsync_files: bool) -> list[Receipt]:
        with self._lock():
            self._refresh()
            descriptions = {}
            alphas = [s for s in staged_list if _declared_alpha(s.receipt)]
            try:
                if alphas:
                    self.dictionary.refresh(len(self._entries))
                for staged in alphas:
                    _verify_alpha(staged)
                    descriptions.update(staged.descriptions)
            except Refusal:
                self._cleanup_staging(staged_list)
                raise
            results: list[Receipt | None] = [None] * len(staged_list)
            new_indices: list[int] = []
            pending_by_key: dict[str, tuple[int, StagedOutput]] = {}
            dup_of_new: list[tuple[int, int]] = []
            to_unlink: list[StagedOutput] = []

            for i, staged in enumerate(staged_list):
                draft = staged.receipt
                self.require_region(draft.region)
                existing = (self._alpha_receipt(draft.output_group, draft.use_day, draft.snapshot, draft.decomp_mode)
                            if draft.decomp_mode else self._receipt_loaded(draft.key))
                if existing is not None:
                    same = _same_receipt(existing, draft)
                    if same and staged.frame is not None:
                        same = frames_identical(self.read(existing), staged.frame)
                    if not same:
                        self._cleanup_staging(staged_list)
                        raise Refusal(Reason.CONTENT_CONFLICT, {"key": draft.key})
                    to_unlink.append(staged)
                    results[i] = existing
                elif draft.key in pending_by_key:
                    first_pos, first_staged = pending_by_key[draft.key]
                    same = _same_receipt(first_staged.receipt, draft)
                    if same and staged.frame is not None and first_staged.frame is not None:
                        same = frames_identical(first_staged.frame, staged.frame)
                    elif (staged.frame is None) != (first_staged.frame is None):
                        same = False
                    if not same:
                        self._cleanup_staging(staged_list)
                        raise Refusal(Reason.CONTENT_CONFLICT, {"key": draft.key})
                    to_unlink.append(staged)
                    dup_of_new.append((i, first_pos))
                else:
                    pending_by_key[draft.key] = (i, staged)
                    new_indices.append(i)

            self._cleanup_staging(to_unlink)
            for existing in results:
                if existing is not None:
                    fallback_logging.reused(self.root, existing)
            if not new_indices:
                if alphas:
                    self._index_alphas(descriptions, {})
                self.commit_count += len(results)
                return results  # type: ignore[return-value]

            self._drop_torn_tail()
            try:
                drafts = (staged_list[i].receipt for i in new_indices)
                if self.specs.append(drafts, self._inline_receipts):
                    _fsync_dir(self.root)
            except Refusal:
                self._cleanup_staging(staged_list)
                raise
            if self.crash_at == "after_specs":
                raise InjectedCrash("after_specs")
            seq = len(self._entries) + 1
            published: list[tuple[int, Receipt]] = []
            dirs_to_sync: list[Path] = []
            dirs_seen: set[Path] = set()

            for i in new_indices:
                staged = staged_list[i]
                draft = staged.receipt
                path = None
                if staged.staging_path is not None:
                    folder = Path(draft.kind) / draft.output_group / f"use_day={draft.use_day}"
                    rel = folder / f"commit{seq:06d}.parquet"
                    attempt = 1
                    while (self.root / rel).exists():  # orphan of a crashed publish: never overwrite it
                        attempt += 1
                        rel = folder / f"commit{seq:06d}-attempt{attempt}.parquet"
                    parent = (self.root / rel).parent
                    if parent not in self._created_dirs:
                        os.makedirs(parent, exist_ok=True)
                        self._created_dirs.add(parent)
                    if fsync_files:
                        with self.watch.section("fsync"):
                            _fsync_file(staged.staging_path)
                    os.replace(staged.staging_path, self.root / rel)
                    if fsync_files and parent not in dirs_seen:
                        dirs_seen.add(parent)
                        dirs_to_sync.append(parent)
                    path = rel.as_posix()
                published.append((i, replace(draft, path=path, commit_seq=seq)))
                seq += 1

            if dirs_to_sync:
                with self.watch.section("fsync"):
                    for parent in dirs_to_sync:
                        _fsync_dir(parent)

            if self.crash_at == "after_publish":
                raise InjectedCrash("after_publish")

            earlier = {}

            def lookup(name, day, snapshot, mode):
                key = receipt_key("alpha", name, day, snapshot, mode)
                return earlier.get(key) or self._alpha_receipt(name, day, snapshot, mode)

            encoded_lines = []
            for slot, rec in published:
                encoded_lines.append(encode_receipt(rec, staged_list[slot].origin, lookup))
                earlier[rec.key] = rec
            payload = b"".join(encoded_lines)
            with self.log.open("ab") as handle:
                base_off = handle.seek(0, os.SEEK_END)
                handle.write(payload)
                handle.flush()
                with self.watch.section("fsync"):
                    os.fsync(handle.fileno())
                st = os.fstat(handle.fileno())

            for slot, rec in published:
                fallback_logging.published(self.root, rec, staged_list[slot].fallback_trigger)

            pos = base_off
            idx_chunk: list[str] = []
            for (slot, rec), raw_line in zip(published, encoded_lines):
                idx = len(self._entries)
                length = len(raw_line)
                entry = _Entry(pos, length, rec.kind, rec.key, rec.spec_ref or "")
                self._entries.append(entry)
                self._latest_idx[rec.key] = idx
                self._parsed[idx] = rec
                self._latest[rec.key] = rec
                idx_chunk.append(entry.line())
                results[slot] = rec
                pos += length

            self._parsed_bytes = pos
            self._stat_sig = (st.st_ino, st.st_size, st.st_mtime_ns)
            self._update_idx(base_off, idx_chunk)
            if alphas:
                self._index_alphas(descriptions, {r.commit_seq: staged_list[i].frame for i, r in published})

            for slot, first_pos in dup_of_new:
                results[slot] = results[first_pos]

            self.commit_count += len(results)
            return results  # type: ignore[return-value]

    def _idx_tail_end(self) -> int | None:
        """Read the last recorded end offset (off + len) from .receipts.idx in O(1) tail bytes."""
        try:
            with self._idx_path.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                if size == 0:
                    return 0
                start = max(0, size - 512)
                handle.seek(start)
                buf = handle.read(size - start)
            if not buf.endswith(b"\n"):
                return None
            prev = buf.rfind(b"\n", 0, len(buf) - 1)
            last_line = buf[prev + 1:-1] if prev >= 0 else buf[:-1]
            parts = last_line.split(b"\t")
            return int(parts[0]) + int(parts[1]) if len(parts) in (4, 5) else None
        except (OSError, ValueError):
            return None

    def _update_idx(self, base_off: int, new_lines: list[str]) -> None:
        """Keep the disposable .receipts.idx cache in sync under the writer lock in O(1) bytes."""
        try:
            if base_off == 0:
                self._idx_path.write_text("".join(new_lines), encoding="utf8")
            elif self._idx_path.is_file() and self._idx_tail_end() == base_off:
                with self._idx_path.open("a", encoding="utf8") as handle:
                    handle.write("".join(new_lines))
            elif len(self._entries) >= 32:
                tmp = self.root / f".receipts.idx.pid{os.getpid()}"
                tmp.write_text("".join(entry.line() for entry in self._entries), encoding="utf8")
                os.replace(tmp, self._idx_path)
        except OSError:
            pass

    def _drop_torn_tail(self) -> None:
        """Under the writer lock: cut a partial last line in O(1) tail bytes so the next append starts clean."""
        with self.log.open("r+b") as handle:
            size = handle.seek(0, os.SEEK_END)
            if size == 0:
                return
            handle.seek(size - 1)
            if handle.read(1) == b"\n":
                return
            pos = size
            while pos > 0:
                step = min(_TAIL_CHUNK, pos)
                pos -= step
                handle.seek(pos)
                buf = handle.read(step)
                nl = buf.rfind(b"\n")
                if nl != -1:
                    handle.truncate(pos + nl + 1)
                    self._stat_sig = None
                    return
            handle.truncate(0)
            self._stat_sig = None

    def _artifact(self, kind: str, group: str, day: str, snapshot: str, diagnostics: dict | None) -> Receipt:
        if kind == "alpha":
            raise Refusal(Reason.INVALID_INPUT, {"artifact_kind": kind})
        diag = diagnostics or {}
        trace = diag if "region" in diag else {}
        self.require_region(trace.get("region", self.region))
        return Receipt(output_group=group, use_day=day, requested_di=day, resolved_di=day,
                       origin_data_day=None, status=Status.FRESH, fallback_depth=0, fallback_reason=None,
                       source_file_days={}, source_snapshots=[], cutoff="", parents=[],
                       operator_version="", model_ref=None, path=None, row_count=0, commit_seq=0,
                       snapshot=snapshot, release_gate=[], kind=kind, diagnostics=diag, region=self.region,
                       model_id=trace.get("model_id"), factor_count=trace.get("factor_count"))

    def put_artifact(self, kind: str, group: str, day: str, frame: pl.DataFrame, *,
                     snapshot: str, diagnostics: dict | None = None) -> Receipt:
        """Commit a non-LongTable artifact (daily stats, candidate model, pin) by readable key."""
        draft = self._artifact(kind, group, day, snapshot, diagnostics)
        return self.commit(self.stage(draft, frame))

    def put_artifacts_batch(self, items: Sequence[tuple[str, str, str, pl.DataFrame, str, dict | None]]) -> list[Receipt]:
        """Batch-commit non-LongTable artifacts: (kind, group, day, frame, snapshot, diagnostics)."""
        staged = []
        for kind, group, day, frame, snapshot, diagnostics in items:
            draft = self._artifact(kind, group, day, snapshot, diagnostics)
            staged.append(self.stage_fast(draft, frame))
        return self.commit_batch(staged)

    def visible_files(self) -> set[str]:
        return {r.path for r in self.receipts() if r.path}
