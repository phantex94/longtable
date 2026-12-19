"""DataAccess (one per run / shard / worker) and the researcher context ctx.read / ctx.align / ctx.emit.

Partitions come only from a PIT plan (core Planner); key decode, row layout,
axis and gather maps are cached in rings keyed by snapshot and layout names.
"""
from __future__ import annotations

from collections import OrderedDict
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from ..records import FULL_SNAPSHOT, MULTI_VALUE, SPARSE_EVENT, DayPlan, PartitionRef, Reason, Refusal, SourceNeed
from ..segmented import SEGMENT_POS, is_segmented
from ..temporal import known_ns as _known_ns, to_ns
from .family import DataFamily, FamilyRegistry
from .panel import RollingDailyPanel
from .ring import Ring, nbytes_of
from .scan import ScanStats, block_file_stats, read_projected, scan_block_parquet
from .series import AlignedSeries, Axis, align
from .symbols import SymbolMaster

MB = 2**20
SYMBOL_MASTER_FILE = "symbol_master.json"


def day_number(d: date) -> int:
    return int(np.datetime64(d, "D").astype(np.int64))


@dataclass(frozen=True)
class PartitionKeys:
    """Cutoff-independent decoded keys of one partition (Raw ring entry)."""
    ids: np.ndarray          # int64 instrument ids per row, -1 = ticker not listed that day
    econ: np.ndarray         # int64 day numbers of di_index (economic time)
    known: np.ndarray        # int64 ns UTC of known_at per row
    extra: np.ndarray        # int64 [rows, k] dense ranks of the extra key columns (tie-breaker first)
    record: dict | None = None   # multi_value: raw int64 record columns (key, revision, sequence, event ns)


@dataclass(frozen=True)
class Column:
    values: np.ndarray       # float64 per row, null -> NaN
    dtype: str


@dataclass(frozen=True)
class Layout:
    """Legal rows of one partition at one cutoff: known, mapped, de-duplicated on the declared key."""
    token: str               # "all" or "known<=<cutoff>"
    rows: np.ndarray         # int64 row positions in the partition
    ids: np.ndarray          # int64 instrument ids of those rows
    econ: np.ndarray         # int64 day numbers of those rows
    late: int
    sorted_ids: np.ndarray | None = None
    sorted_order: np.ndarray | None = None
    max_known_ns: int | None = None


@dataclass(frozen=True)
class _SortedAsof:
    """Sorted sparse event snapshot reusable across as-of days and axes."""
    ids: np.ndarray
    econ: np.ndarray
    pos: np.ndarray


@dataclass
class AccessStats:
    layouts: int = 0
    axes: int = 0
    axis_hits: int = 0
    day_read_hits: int = 0
    day_align_hits: int = 0
    panel_rows: int = 0
    panel_bypasses: int = 0
    preload_skipped: int = 0
    ms: dict = field(default_factory=lambda: {"scan": 0.0, "layout": 0.0, "map": 0.0, "gather": 0.0,
                                               "align": 0.0, "context": 0.0})


@dataclass(frozen=True)
class FamilyInput:
    """One declared read of a family: the PIT need (chosen refs per window row) and its purpose."""
    family: DataFamily
    need: SourceNeed
    purpose: str = "read"


@dataclass(frozen=True)
class FrameInput:
    """A same-day upstream output (parent alpha) or any committed frame with instrument_id."""
    name: str
    frame: pl.DataFrame
    lineage: str
    fields: tuple[str, ...] | None = None   # declared fields (None: any column, e.g. training frames)


class DataAccess:
    """Shared read path of one process: scan stats, Raw / Layout / Map rings, axis versions."""

    def __init__(self, catalog, calendar, *, registry: FamilyRegistry | None = None,
                 symbols: SymbolMaster | None = None, raw_budget_mb: float = 512.0,
                 layout_budget_mb: float = 128.0, map_budget_mb: float = 256.0,
                 block_budget_mb: float = 256.0, cache: bool = True, universe: np.ndarray | None = None):
        self.catalog, self.calendar = catalog, calendar
        self.registry = registry if registry is not None else catalog.registry
        if not isinstance(self.registry, FamilyRegistry):
            raise Refusal(Reason.INVALID_INPUT, {"access": "needs a FamilyRegistry (config/families)"})
        master = Path(catalog.root) / SYMBOL_MASTER_FILE
        self.symbols = symbols if symbols is not None else (SymbolMaster.load(master) if master.is_file() else None)
        self.cache = cache
        self.raw = Ring("raw", int(raw_budget_mb * MB) if cache else 0)
        self._raw_budget = self.raw.budget_bytes
        self._panels: dict[tuple, RollingDailyPanel] = {}
        self._manifest_version = catalog.manifest_version
        self.layouts = Ring("layout", int(layout_budget_mb * MB) if cache else 0)
        self.maps = Ring("map", int(map_budget_mb * MB) if cache else 0)
        self.blocks = Ring("block", int(block_budget_mb * MB) if cache else 0)   # optional hot aligned fields
        self.scan = ScanStats()
        self.stats = AccessStats()
        self.universe = None if universe is None else np.unique(np.asarray(universe, dtype=np.int64))
        self._axes: list[Axis] = []
        self._day_axis: OrderedDict[date, Axis] = OrderedDict()
        self._day_axis_layouts: dict[date, set[str]] = {}
        self._day_axis_limit = 64
        self._col_dtypes: dict[tuple[str, str], str] = {}
        self._asof_index: OrderedDict[tuple, _SortedAsof] = OrderedDict()
        self._asof_index_limit = 16
        self._day_cache_scope: tuple[date, datetime | None] | None = None
        self._day_layouts: dict[str, Layout] = {}
        self._day_series: dict[tuple, tuple[int, tuple, AlignedSeries]] = {}
        self._day_series_meta: dict[int, tuple[AlignedSeries, tuple]] = {}
        self._day_align: dict[tuple, tuple[AlignedSeries, ...]] = {}

    def _reset_day_cache(self, scope: tuple[date, datetime | None] | None) -> None:
        """Reset per-day shared caches strictly bound to one (use_day, cutoff)."""
        self._day_cache_scope = scope
        self._day_layouts = {}
        self._day_series.clear()
        self._day_series_meta.clear()
        self._day_align.clear()

    def _check_manifest(self) -> None:
        """A catalog refresh can replace a partition even under the same snapshot name."""
        if self._manifest_version == self.catalog.manifest_version:
            return
        self._manifest_version = self.catalog.manifest_version
        self._reset_day_cache(None)
        self._day_axis.clear()
        self._day_axis_layouts.clear()
        self._panels.clear()
        self.raw.budget_bytes = self._raw_budget
        for ring in (self.raw, self.layouts, self.maps, self.blocks):
            ring.clear()
        self._col_dtypes.clear()
        self._asof_index.clear()

    def _projected(self, *args, **kwargs) -> pl.DataFrame:
        """Physical projected read, timed as the engine's `read` stage (when the catalog carries a ledger)."""
        watch = getattr(self.catalog, "watch", None)
        if watch is None:
            return read_projected(*args, **kwargs)
        with watch.section("read"):
            return read_projected(*args, **kwargs)

    # ------------------------------------------------------------------ raw partitions
    def _filter(self, family: DataFamily, ref: PartitionRef) -> tuple[str, tuple[str, frozenset] | None]:
        """Universe pushdown on the raw ii column (tickers listed on the file day for symbol-master families)."""
        snap = self.catalog.snapshot      # ring keys never cross input snapshots (fixture folders)
        if self.universe is None:
            return f"{snap}|all", None
        if family.instrument_mapping == "identity":
            values = frozenset(int(i) for i in self.universe)
        else:
            wanted = set(self.universe.tolist())
            values = frozenset(t for t, i in self._master().on(ref.file_day).items() if i in wanted)
        return f"{snap}|universe(n={self.universe.size})", (family.ii_index, values)

    def _master(self) -> SymbolMaster:
        if self.symbols is None:
            raise Refusal(Reason.INVALID_INPUT, {"symbol_master": f"missing {SYMBOL_MASTER_FILE}"})
        return self.symbols

    def ensure(self, family: DataFamily, ref: PartitionRef, columns: tuple[str, ...], purpose: str = "read") -> None:
        """One projected open for the keys and value columns of this partition that are not cached yet."""
        token, key_filter = self._filter(family, ref)
        need_keys = ("keys", ref.snapshot_id, token) not in self.raw
        missing = tuple(c for c in dict.fromkeys(columns) if ("col", ref.snapshot_id, token, c) not in self.raw)
        if not need_keys and not missing:
            self.raw.stats.hits += 1
            return
        self.raw.stats.misses += 1
        if family.fields is not None:
            unknown = [c for c in missing if c not in family.fields]
            if unknown:
                raise Refusal(Reason.INVALID_INPUT, {"family": family.name, "undeclared_fields": unknown})
        cols = tuple(dict.fromkeys(_key_columns(family) + missing))
        t0 = time.perf_counter()
        frame = self._projected(self.catalog.path(ref), cols, snapshot_id=ref.snapshot_id, purpose=purpose,
                               stats=self.scan, key_filter=key_filter)
        self.catalog.read_log.append((ref.snapshot_id, purpose))
        self.stats.ms["scan"] += (time.perf_counter() - t0) * 1e3
        was_evicted = ("keys", ref.snapshot_id, token) in self.raw._evicted
        self.raw.put(("keys", ref.snapshot_id, token), self._decode_keys(family, ref, frame))
        for c in missing:
            col_obj = _column(frame[c], family.name, c)
            self._col_dtypes[(ref.snapshot_id, c)] = col_obj.dtype
            self.raw.put(("col", ref.snapshot_id, token, c), col_obj)
        self.raw.stats.builds += 1
        if was_evicted:
            self.raw.stats.rebuilds += 1

    def preload_refs(
        self,
        requests: Sequence[tuple[DataFamily, PartitionRef, tuple[str, ...], str]],
        *,
        tolerant: bool = True,
    ) -> int:
        """Batch-preload planned partitions into the raw ring without evicting already-loaded halo."""
        if not self.cache or self.raw.budget_bytes <= 0 or not requests:
            return 0
        merged: dict[tuple[str, str], tuple[DataFamily, PartitionRef, list[str], str]] = {}
        for fam, ref, cols, purpose in requests:
            token, _ = self._filter(fam, ref)
            slot = merged.get((ref.snapshot_id, token))
            if slot is None:
                merged[(ref.snapshot_id, token)] = (fam, ref, list(cols), purpose)
            else:
                slot[2].extend(cols)
        # Touch already-held halo keys so LRU evicts only stale old-block entries, and measure retained bytes.
        needed_held_bytes = 0
        uncached: list[tuple[DataFamily, PartitionRef, str, bool, tuple[str, ...], str]] = []
        for (sid, token), (fam, ref, col_list, purpose) in merged.items():
            uniq_cols = tuple(dict.fromkeys(col_list))
            kkey = ("keys", sid, token)
            need_keys = kkey not in self.raw
            if not need_keys:
                self.raw.peek(kkey)
                needed_held_bytes += self.raw.size_of(kkey)
            missing_list: list[str] = []
            for c in uniq_cols:
                ckey = ("col", sid, token, c)
                if ckey in self.raw:
                    self.raw.peek(ckey)
                    needed_held_bytes += self.raw.size_of(ckey)
                else:
                    missing_list.append(c)
            if need_keys or missing_list:
                uncached.append((fam, ref, token, need_keys, tuple(missing_list), purpose))
        if not uncached:
            return 0
        budget_left = self.raw.budget_bytes - needed_held_bytes
        if budget_left <= 0:
            self.stats.preload_skipped += len(uncached)
            return 0
        # Select only as many partitions (earliest halo/days first) as fit alongside retained halo.
        groups: dict[tuple[str, str, tuple[str, ...]], list[tuple[DataFamily, PartitionRef, bool, tuple[str, ...], str, tuple[str, frozenset] | None]]] = {}
        for idx, (fam, ref, token, need_keys, missing, purpose) in enumerate(uncached):
            if fam.fields is not None:
                unknown = [c for c in missing if c not in fam.fields]
                if unknown:
                    if tolerant:
                        continue
                    raise Refusal(Reason.INVALID_INPUT, {"family": fam.name, "undeclared_fields": unknown})
            est = _estimate_raw_bytes(fam, ref, need_keys, missing)
            if est > budget_left:
                self.stats.preload_skipped += len(uncached) - idx
                break
            budget_left -= est
            _, key_filter = self._filter(fam, ref)
            proj = tuple(dict.fromkeys(_key_columns(fam) + missing))
            gkey = (fam.name, token, proj)
            groups.setdefault(gkey, []).append((fam, ref, need_keys, missing, purpose, key_filter))
        loaded = 0
        actual_remaining = self.raw.budget_bytes - needed_held_bytes
        for (_, token, proj), items in groups.items():
            if actual_remaining <= 0:
                self.stats.preload_skipped += len(items)
                break
            if len(items) == 1:
                fam, ref, need_keys, missing, purpose, _ = items[0]
                est = _estimate_raw_bytes(fam, ref, need_keys, missing)
                if est > actual_remaining:
                    self.stats.preload_skipped += 1
                    break
                try:
                    self.ensure(fam, ref, missing, purpose)
                    actual_remaining -= _held_raw_bytes(self.raw, ref.snapshot_id, token, need_keys, missing)
                    loaded += 1
                except Refusal:
                    if not tolerant:
                        raise
                continue
            # Symbol-master universe filters vary by file_day; keep identical key_filters together.
            subgroups: dict[tuple[str, frozenset] | None, list] = {}
            for item in items:
                subgroups.setdefault(item[5], []).append(item)
            for key_filter, sub in subgroups.items():
                if actual_remaining <= 0:
                    self.stats.preload_skipped += len(sub)
                    break
                paths = [self.catalog.path(ref) for _, ref, _, _, _, _ in sub]
                t0 = time.perf_counter()
                try:
                    watch = getattr(self.catalog, "watch", None)
                    if watch is not None:
                        with watch.section("read"):
                            frames = scan_block_parquet(paths, proj, key_filter=key_filter)
                    else:
                        frames = scan_block_parquet(paths, proj, key_filter=key_filter)
                except Exception:
                    for fam, ref, need_keys, missing, purpose, _ in sub:
                        if _estimate_raw_bytes(fam, ref, need_keys, missing) > actual_remaining:
                            self.stats.preload_skipped += 1
                            break
                        try:
                            self.ensure(fam, ref, missing, purpose)
                            actual_remaining -= _held_raw_bytes(self.raw, ref.snapshot_id, token, need_keys, missing)
                            loaded += 1
                        except Refusal:
                            if not tolerant:
                                raise
                    continue
                self.stats.ms["scan"] += (time.perf_counter() - t0) * 1e3
                stats_by_path: dict[Path, object] = {}
                for sub_i, ((fam, ref, need_keys, missing, purpose, _), p) in enumerate(zip(sub, paths)):
                    frame = frames[str(p)]
                    bfs = stats_by_path.get(p)
                    if bfs is None:
                        bfs = block_file_stats(p, proj, key_filter=key_filter)
                        stats_by_path[p] = bfs
                    self.scan.add(ref.snapshot_id, purpose, proj, bfs.bytes_read, bfs.size,
                                  bfs.column_chunks, bfs.row_groups_skipped, frame.height)
                    self.catalog.read_log.append((ref.snapshot_id, purpose))
                    self.raw.stats.misses += 1
                    try:
                        decoded_keys = self._decode_keys(fam, ref, frame)
                        decoded_cols = [(c, _column(frame[c], fam.name, c)) for c in missing]
                    except Refusal:
                        if not tolerant:
                            raise
                        continue
                    entry_bytes = (nbytes_of(decoded_keys) if need_keys else 0) + sum(
                        nbytes_of(col_obj) for _, col_obj in decoded_cols)
                    if entry_bytes > actual_remaining:
                        self.stats.preload_skipped += len(sub) - sub_i
                        actual_remaining = 0
                        break
                    was_evicted = ("keys", ref.snapshot_id, token) in self.raw._evicted
                    self.raw.put(("keys", ref.snapshot_id, token), decoded_keys)
                    for c, col_obj in decoded_cols:
                        self._col_dtypes[(ref.snapshot_id, c)] = col_obj.dtype
                        self.raw.put(("col", ref.snapshot_id, token, c), col_obj)
                    actual_remaining -= entry_bytes
                    self.raw.stats.builds += 1
                    if was_evicted:
                        self.raw.stats.rebuilds += 1
                    loaded += 1
        return loaded

    def preload_plans(self, plans: Sequence[DayPlan], *, tolerant: bool = True) -> int:
        """Batch-preload all raw partitions needed by a block of manifest-FRESH L1 plans into the raw ring."""
        reqs = []
        for plan in plans:
            if plan.status.value != "FRESH" or plan.level != "L1":
                continue
            for need in plan.needs:
                fam = self.registry[need.spec.dataset]
                for ref in need.chosen:
                    reqs.append((fam, ref, need.spec.columns, "read"))
        return self.preload_refs(reqs, tolerant=tolerant)

    def release_day(self, di: date) -> None:
        """Release cached shared day axis and per-day read/align caches once a use_day finishes."""
        self._day_axis.pop(di, None)
        self._day_axis_layouts.pop(di, None)
        if self._day_cache_scope is not None and self._day_cache_scope[0] == di:
            self._reset_day_cache(None)

    def _decode_keys(self, family: DataFamily, ref: PartitionRef, frame: pl.DataFrame) -> PartitionKeys:
        try:
            ii = frame[family.ii_index]
            if ii.null_count():
                raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "null_keys": int(ii.null_count())})
            if family.instrument_mapping == "identity":
                if not ii.dtype.is_integer():
                    raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "ii_dtype": str(ii.dtype)})
                ids = ii.cast(pl.Int64).to_numpy()
            else:
                ids = self._master().resolve(ii.cast(pl.String).to_list(), ref.file_day)
            return PartitionKeys(np.ascontiguousarray(ids, dtype=np.int64), _days(frame[family.di_index], family.name),
                                 _known_ns(frame[family.known_at], family.name), _extra_ranks(family, frame),
                                 _record_columns(family, frame) if family.grain == MULTI_VALUE else None)
        except (pl.exceptions.PolarsError, ValueError) as exc:
            raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "key_decode_error": str(exc)}) from exc

    def keys(self, family: DataFamily, ref: PartitionRef, purpose: str = "read") -> PartitionKeys:
        token, _ = self._filter(family, ref)
        hit = self.raw.peek(("keys", ref.snapshot_id, token))
        if hit is None:
            self.ensure(family, ref, (), purpose)
            hit = self.raw.peek(("keys", ref.snapshot_id, token))
        if hit is None:   # budget 0 / evicted at once: decode again without holding
            return self._decode_keys(family, ref, self._read_uncached(family, ref, (), purpose))
        return hit

    def column(self, family: DataFamily, ref: PartitionRef, name: str, purpose: str = "read") -> Column:
        token, _ = self._filter(family, ref)
        hit = self.raw.peek(("col", ref.snapshot_id, token, name))
        if hit is None:
            self.ensure(family, ref, (name,), purpose)
            hit = self.raw.peek(("col", ref.snapshot_id, token, name))
        if hit is None:
            frame = self._read_uncached(family, ref, (name,), purpose)
            return _column(frame[name], family.name, name)
        return hit

    def _read_uncached(self, family, ref, columns, purpose) -> pl.DataFrame:
        token, key_filter = self._filter(family, ref)
        t0 = time.perf_counter()
        frame = self._projected(self.catalog.path(ref), tuple(dict.fromkeys(_key_columns(family) + tuple(columns))),
                               snapshot_id=ref.snapshot_id, purpose=purpose, stats=self.scan, key_filter=key_filter)
        self.catalog.read_log.append((ref.snapshot_id, purpose))
        self.stats.ms["scan"] += (time.perf_counter() - t0) * 1e3
        return frame

    # ------------------------------------------------------------------ layouts and maps
    def _peek_layout(self, family: DataFamily, ref: PartitionRef, cutoff: datetime, cutoff_ns: int) -> Layout | None:
        ftoken, _ = self._filter(family, ref)
        lay = self.layouts.peek(("layout", ref.snapshot_id, ftoken, "all"))
        if lay is not None and lay.max_known_ns is not None and lay.max_known_ns <= cutoff_ns:
            self.layouts.stats.hits += 1
            return lay
        lay = self.layouts.peek(("layout", ref.snapshot_id, ftoken, f"known<={cutoff.isoformat()}"))
        if lay is not None:
            self.layouts.stats.hits += 1
            return lay
        return None

    def layout(self, family: DataFamily, ref: PartitionRef, cutoff: datetime, purpose: str = "read") -> Layout:
        """Rows known at cutoff, mapped to instruments and unique on the declared key (refusal otherwise)."""
        cutoff_ns = to_ns(cutoff)
        cached = self._peek_layout(family, ref, cutoff, cutoff_ns)
        if cached is not None:
            return cached
        keys = self.keys(family, ref, purpose)
        visible = keys.known <= cutoff_ns
        late = int((~visible).sum())
        token = "all" if late == 0 else f"known<={cutoff.isoformat()}"
        ftoken, _ = self._filter(family, ref)

        def build() -> Layout:
            t0 = time.perf_counter()
            self.stats.layouts += 1
            out = _legal_rows(family, ref, keys, visible, token, late)
            self.stats.ms["layout"] += (time.perf_counter() - t0) * 1e3
            return out
        return self.layouts.get(("layout", ref.snapshot_id, ftoken, token), build)

    def axis(self, ids: np.ndarray, scope: str) -> Axis:
        """Axis of these ids; an existing axis with equal content keeps its label (map reuse)."""
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        if self.universe is not None:
            ids = np.intersect1d(ids, self.universe)
        for ax in reversed(self._axes):
            if ax.ids.size == ids.size and np.array_equal(ax.ids, ids):
                self.stats.axis_hits += 1
                return ax
        self.stats.axes += 1
        ax = Axis(f"axis{self.stats.axes:04d}:{scope}:n={ids.size}", ids)
        self._axes = (self._axes + [ax])[-64:]
        return ax

    def exact_map(self, axis: Axis, family: DataFamily, ref: PartitionRef, layout: Layout) -> np.ndarray:
        """int64 [N]: partition row of each axis id, -1 if absent (never used as an index)."""
        ftoken, _ = self._filter(family, ref)

        def build() -> np.ndarray:
            t0 = time.perf_counter()
            out = _match_layout(axis.ids, layout)
            self.stats.ms["map"] += (time.perf_counter() - t0) * 1e3
            return out
        return self.maps.get(("exact", axis.label, ref.snapshot_id, ftoken, layout.token), build)

    def _sorted_asof(self, ftoken: str, refs: tuple[PartitionRef, ...], layouts: list[Layout]) -> _SortedAsof:
        """Sort sparse event history once per unique (refs, layout tokens) snapshot."""
        refs_sig = tuple((r.snapshot_id, lay.token) for r, lay in zip(refs, layouts))
        ikey = (ftoken, refs_sig)
        if self.cache:
            hit = self._asof_index.get(ikey)
            if hit is not None:
                self._asof_index.move_to_end(ikey)
                return hit
        built = _build_sorted_asof(refs, layouts)
        if self.cache:
            self._asof_index[ikey] = built
            self._asof_index.move_to_end(ikey)
            while len(self._asof_index) > self._asof_index_limit:
                self._asof_index.popitem(last=False)
        return built

    def asof_map(self, axis: Axis, family: DataFamily, refs: tuple[PartitionRef, ...], layouts: list[Layout],
                 asof_days: tuple[date, ...]) -> np.ndarray:
        """int64 [W, N]: row (over the concatenated layouts) of the latest legal state at each as-of day."""
        ftoken = self._filter(family, refs[0])[0] if refs else f"{self.catalog.snapshot}|all"
        refs_sig = tuple((r.snapshot_id, lay.token) for r, lay in zip(refs, layouts))
        key = ("asof", axis.label, refs_sig, ftoken, asof_days, family.asof_tolerance_sessions)

        def build() -> np.ndarray:
            t0 = time.perf_counter()
            sorted_idx = self._sorted_asof(ftoken, refs, layouts)
            out = _asof_query(axis.ids, sorted_idx, asof_days, family.asof_tolerance_sessions, self.calendar)
            self.stats.ms["map"] += (time.perf_counter() - t0) * 1e3
            return out
        return self.maps.get(key, build)

    def block(self, axis: Axis, family: DataFamily, ref: PartitionRef, layout: Layout, name: str, col: Column,
              gmap: np.ndarray) -> np.ndarray:
        """Hot block: one field gathered onto one axis (float64 [N], NaN where absent), shared by every reader."""
        ftoken, _ = self._filter(family, ref)
        self._col_dtypes[(ref.snapshot_id, name)] = col.dtype

        def build() -> np.ndarray:
            _check_finite(col.values[layout.rows], family.name, (name,))
            out = np.full(axis.size, np.nan)
            hit = gmap >= 0
            out[hit] = col.values[gmap[hit]]
            return out
        return self.blocks.get(("block", axis.label, ref.snapshot_id, ftoken, layout.token, name), build)

    # ------------------------------------------------------------------ contexts
    def inputs_of(self, plan: DayPlan, purposes: Mapping[str, str] | None = None) -> list[FamilyInput]:
        return [FamilyInput(self.registry[n.spec.dataset], n, (purposes or {}).get(n.spec.dataset, "read"))
                for n in plan.needs]

    def prefetch(self, inputs: list[FamilyInput], cutoff: datetime, *, tolerant: bool = False) -> dict[str, Layout]:
        """Fused scan: one open per partition for the union of columns every input needs on its days.

        tolerant (day-level request): a refused partition is skipped, so only the groups that read it
        meet the refusal again in their own context and are quarantined alone (LT-002 §4)."""
        per_ref: dict[str, tuple[FamilyInput, PartitionRef, list[str]]] = {}
        for inp in inputs:
            for ref in inp.need.chosen:
                slot = per_ref.setdefault(ref.snapshot_id, (inp, ref, []))
                slot[2].extend(inp.need.spec.columns)
        out = {}
        cutoff_ns = to_ns(cutoff)
        bounded = self.cache and self.raw.budget_bytes > 0
        needed_held = 0
        if bounded:
            for sid, (inp, ref, cols) in per_ref.items():
                token, _ = self._filter(inp.family, ref)
                kkey = ("keys", sid, token)
                if kkey in self.raw:
                    self.raw.peek(kkey)
                    needed_held += self.raw.size_of(kkey)
                for c in dict.fromkeys(cols):
                    ckey = ("col", sid, token, c)
                    if ckey in self.raw:
                        self.raw.peek(ckey)
                        needed_held += self.raw.size_of(ckey)
        headroom = max(0, self.raw.budget_bytes - needed_held)
        for sid, (inp, ref, cols) in per_ref.items():
            try:
                uniq_cols = tuple(dict.fromkeys(cols))
                cached_lay = self._peek_layout(inp.family, ref, cutoff, cutoff_ns)
                token, _ = self._filter(inp.family, ref)
                need_keys = ("keys", sid, token) not in self.raw
                missing = tuple(c for c in uniq_cols if ("col", sid, token, c) not in self.raw)
                if not need_keys and not missing:
                    self.raw.stats.hits += 1
                    out[sid] = cached_lay if cached_lay is not None else self.layout(inp.family, ref, cutoff, inp.purpose)
                    continue
                if bounded:
                    est = _estimate_raw_bytes(inp.family, ref, need_keys, missing)
                    if est > headroom:
                        if cached_lay is not None:
                            out[sid] = cached_lay
                            continue
                        # Budget tight: load keys only to build the layout without evicting earlier datasets.
                        self.ensure(inp.family, ref, (), inp.purpose)
                        out[sid] = self.layout(inp.family, ref, cutoff, inp.purpose)
                        continue
                    headroom -= est
                self.ensure(inp.family, ref, uniq_cols, inp.purpose)
                out[sid] = cached_lay if cached_lay is not None else self.layout(inp.family, ref, cutoff, inp.purpose)
            except Refusal:
                if not tolerant:
                    raise
        return out

    def share_day_axis(self, di: date, plans: list[DayPlan], anchors: list[np.ndarray] = (),
                       metas: list | None = None) -> Axis:
        """Global request of one DI: one fused scan over all FRESH plans and one axis shared by their contexts."""
        self._check_manifest()
        pairs = [(p, m) for p, m in zip(plans, metas or [None] * len(plans))
                 if p.status.value == "FRESH" and p.level == "L1"]
        cutoffs = {p.cutoff for p, _ in pairs}
        if len(cutoffs) > 1:
            raise Refusal(Reason.INVALID_INPUT, {"share_day_axis": "plans of one DI share one cutoff"})
        cutoff = pairs[0][0].cutoff if pairs else None
        self._reset_day_cache((di, cutoff) if (self.cache and pairs) else None)
        inputs = [inp for p, _ in pairs for inp in self.inputs_of(p)]
        layouts = self.prefetch(inputs, cutoff, tolerant=True) if pairs else {}
        if self._day_cache_scope is not None:
            self._day_layouts = layouts
        ids = list(anchors) + [lay.ids for lay in layouts.values()]
        for p, m in pairs:
            rows = max([len(n.file_days) if n.spec.grain != SPARSE_EVENT else n.spec.lookback_sessions + 1
                        for n in p.needs] or [1])
            try:
                ids += anchor_ids(self, m, p.data_day, rows)
            except Refusal:          # the group meets it again in its own context
                pass
        axis = self.axis(np.concatenate(ids) if ids else np.zeros(0, np.int64), f"day={di.isoformat()}")
        self._day_axis[di] = axis
        self._day_axis.move_to_end(di)
        self._day_axis_layouts[di] = set(layouts)
        while len(self._day_axis) > self._day_axis_limit:
            old_day, _ = self._day_axis.popitem(last=False)
            self._day_axis_layouts.pop(old_day, None)
        return axis

    def context(self, plan: DayPlan, alpha=None, parents: Mapping[str, pl.DataFrame] | None = None, *,
                purposes: Mapping[str, str] | None = None, meta=None) -> AlphaContext:
        """Context of one FRESH plan: L1 reads its planned partitions, L2/L3 the same-use_day parent frames."""
        self._check_manifest()
        t0 = time.perf_counter()
        meta = meta if meta is not None else (alpha.operator.context if alpha is not None else None)
        declared: dict[str, list[str]] = {}
        for r in getattr(meta, "reads", ()):
            if r.kind == "alpha":
                declared.setdefault(r.source, []).extend(r.fields)
        frames = [FrameInput(p, f, f"alpha:{p}:{plan.requested_di.isoformat()}:{plan.snapshot}",
                             tuple(declared[p]) if meta is not None and p in declared else
                             (() if meta is not None else None))
                  for p, f in (parents or {}).items()]
        ctx = AlphaContext(self, self.inputs_of(plan, purposes), frames, plan.cutoff, plan.data_day, meta,
                           shared_axis=self._day_axis.get(plan.requested_di), plan=plan)
        self.stats.ms["context"] += (time.perf_counter() - t0) * 1e3
        return ctx

    def snapshot_stats(self) -> dict:
        """Counters for evidence tables (A06..A13)."""
        return {"opens": self.scan.opens, "bytes_read": self.scan.bytes_read, "file_bytes": self.scan.file_bytes,
                "column_chunks": self.scan.column_chunks, "row_groups_skipped": self.scan.row_groups_skipped,
                "rows_decoded": self.scan.rows_decoded, "raw_hits": self.raw.stats.hits,
                "raw_misses": self.raw.stats.misses, "raw_evictions": self.raw.stats.evictions,
                "raw_rebuilds": self.raw.stats.rebuilds, "raw_peak_mb": self.raw.stats.peak_bytes / MB,
                "panel_bytes": self._raw_budget - self.raw.budget_bytes,
                "panel_rows": self.stats.panel_rows, "panel_bypasses": self.stats.panel_bypasses,
                "layout_builds": self.stats.layouts, "layout_evictions": self.layouts.stats.evictions,
                "layout_peak_mb": self.layouts.stats.peak_bytes / MB,
                "layout_budget_mb": self.layouts.budget_bytes / MB,
                "map_builds": self.maps.stats.builds, "map_hits": self.maps.stats.hits,
                "map_evictions": self.maps.stats.evictions, "block_builds": self.blocks.stats.builds,
                "block_hits": self.blocks.stats.hits, "axes_built": self.stats.axes,
                "axis_hits": self.stats.axis_hits, "day_read_hits": self.stats.day_read_hits,
                "day_align_hits": self.stats.day_align_hits, "preload_skipped": self.stats.preload_skipped,
                **{f"{k}_ms": round(v, 3) for k, v in self.stats.ms.items()}}


class AlphaContext:
    """ctx of one output group and use_day: read declared inputs, align, emit declared outputs."""

    def __init__(self, access: DataAccess, inputs: list[FamilyInput], frames: list[FrameInput], cutoff: datetime,
                 data_day: date | None, meta=None, *, shared_axis: Axis | None = None, plan: DayPlan | None = None):
        self.access, self.cutoff, self.data_day, self.meta, self.plan = access, cutoff, data_day, meta, plan
        self.params: dict[str, Any] = {}
        self._inputs: dict[str, list[FamilyInput]] = {}
        for inp in inputs:
            self._inputs.setdefault(inp.family.name, []).append(inp)
        self._frames = {f.name: f for f in frames}
        self._day_cache_active = bool(
            access.cache and plan is not None and access._day_cache_scope == (plan.requested_di, cutoff)
        )
        day_layouts = access._day_layouts if self._day_cache_active else None
        if (day_layouts and all(r.snapshot_id in day_layouts for inp in inputs for r in inp.need.chosen)):
            self._layouts: dict[str, Layout] = day_layouts
        else:
            self._layouts = access.prefetch(inputs, cutoff)
        self._frame_ids = {name: _frame_ids(f.frame, name) for name, f in self._frames.items()}
        day_sids = access._day_axis_layouts.get(plan.requested_di) if plan is not None else None
        has_anchor = bool(getattr(self.meta, "anchor", None))
        if (shared_axis is not None and day_sids is not None and not self._frames and not has_anchor
                and (self._layouts is day_layouts or set(self._layouts) <= day_sids)):
            self.axis = shared_axis
        else:
            own = [lay.ids for lay in self._layouts.values()] + list(self._frame_ids.values()) + self._anchor_ids()
            own_ids = np.unique(np.concatenate(own)) if own else np.zeros(0, np.int64)
            if shared_axis is not None and np.isin(own_ids, shared_axis.ids).all():
                self.axis = shared_axis
            else:
                scope = f"use_day={plan.requested_di.isoformat()}" if plan is not None else "context"
                self.axis = access.axis(own_ids, scope)
        self._emitted: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self._rows: tuple[np.ndarray, np.ndarray, dict] | None = None

    # ------------------------------------------------------------------ read
    def _anchor_ids(self) -> list[np.ndarray]:
        rows = max([len(i.need.file_days) if i.family.grain != SPARSE_EVENT else i.need.spec.lookback_sessions + 1
                    for group in self._inputs.values() for i in group] or [1])
        return anchor_ids(self.access, self.meta, self.data_day, rows)

    def read(self, name: str, lookback: int = 1, fields: tuple[str, ...] | list[str] | None = None) -> AlignedSeries:
        """'family.field' (or family + fields) over the last `lookback` decision rows of its PIT window."""
        family_name, fields = self._split(name, fields)
        if not isinstance(lookback, int) or lookback < 1:
            raise Refusal(Reason.INVALID_INPUT, {"read": name, "lookback": lookback, "rule": "integer >= 1"})
        if family_name in self._frames:
            if is_segmented(self._frames[family_name].frame):
                raise Refusal(Reason.INVALID_INPUT, {"read": name, "rule": "multi-value output: use ctx.read_multi"})
            if lookback != 1:
                raise Refusal(Reason.INVALID_INPUT, {"read": name, "rule": "upstream alphas: same use_day only"})
            return self._read_frame(self._frames[family_name], fields)
        if family_name not in self._inputs:
            raise Refusal(Reason.INVALID_INPUT, {"read": name, "rule": "family not declared by this alpha",
                                                 "declared": sorted(self._inputs) + sorted(self._frames)})
        inp = self._pick(family_name, fields, lookback)
        if inp.family.grain == MULTI_VALUE:
            raise Refusal(Reason.INVALID_INPUT, {"read": name, "rule": "multi_value family: use ctx.read_multi"})
        t0 = time.perf_counter()
        is_sparse = inp.family.grain == SPARSE_EVENT
        if self._day_cache_active:
            base_key = (self.axis.label, inp.family.name, fields, self.data_day, inp.purpose)
            req_refs = inp.need.chosen if is_sparse else inp.need.chosen[-lookback:]
            req_sig = tuple((r.snapshot_id, self._layouts[r.snapshot_id].token) for r in req_refs)
            cached = self.access._day_series.get(base_key)
            if cached is not None:
                cached_w, cached_sig, cached_series = cached
                sig_ok = (cached_sig == req_sig) if is_sparse else (cached_sig[-lookback:] == req_sig)
                if lookback <= cached_w and sig_ok:
                    self.access.stats.day_read_hits += 1
                    view = cached_series.tail(lookback)
                    policy = getattr(self.meta, "sample_policy", "observed")
                    if view.sample_policy != policy:
                        view = replace(view, sample_policy=policy)
                    self.access._day_series_meta[id(view)] = (view, (base_key, lookback, req_sig, policy))
                    self.access.stats.ms["gather"] += (time.perf_counter() - t0) * 1e3
                    return view
            out = (self._read_sparse(inp, fields, lookback) if is_sparse else
                   self._read_daily(inp, fields, lookback, req_sig))
            out.mark_readonly()
            if cached is None or lookback > cached[0]:
                self.access._day_series[base_key] = (lookback, req_sig, out)
            self.access._day_series_meta[id(out)] = (out, (base_key, lookback, req_sig, out.sample_policy))
            self.access.stats.ms["gather"] += (time.perf_counter() - t0) * 1e3
            return out
        out = self._read_sparse(inp, fields, lookback) if is_sparse else self._read_daily(inp, fields, lookback)
        self.access.stats.ms["gather"] += (time.perf_counter() - t0) * 1e3
        return out

    def read_multi(self, name: str, fields: tuple[str, ...] | list[str] | None = None, *, view: str = "asof",
                   staleness_days: int | None = None):
        """Multi-value read (LTQE-5): every legal record of a multi_value family or segmented upstream output."""
        from .multivalue import read_multi
        return read_multi(self, name, fields, view=view, staleness_days=staleness_days)

    def emit_segments(self, series) -> None:
        """Emit a multi-value series as LongTable rows (one per value); outputs = its fields."""
        declared = tuple(getattr(self.meta, "outputs", ()) or series.fields)
        if tuple(series.fields) != declared or not np.array_equal(series.block.ids, self.axis.ids):
            raise Refusal(Reason.INVALID_INPUT, {"emit_segments": list(series.fields), "declared": list(declared)})
        ids = series.block.ids[series.block.counts() > 0]
        self._rows = (ids, np.zeros((ids.size, 0)), {"segments": series.block})

    def _split(self, name: str, fields) -> tuple[str, tuple[str, ...]]:
        if fields is not None:
            return name, tuple(fields)
        known = list(self._inputs) + list(self._frames)
        for fam in sorted(known, key=len, reverse=True):
            if name.startswith(fam + "."):
                return fam, (name[len(fam) + 1:],)
        raise Refusal(Reason.INVALID_INPUT, {"read": name, "rule": "use 'family.field' or fields=[...]",
                                             "declared": sorted(known)})

    def _pick(self, family_name: str, fields: tuple[str, ...], lookback: int) -> FamilyInput:
        """The declared read that covers these fields over this many rows (refusal if none does)."""
        for inp in sorted(self._inputs[family_name], key=lambda i: len(i.need.file_days)):
            window = len(inp.need.file_days) if inp.family.grain != SPARSE_EVENT else inp.need.spec.lookback_sessions + 1
            if set(fields) <= set(inp.need.spec.columns) and lookback <= window:
                return inp
        raise Refusal(Reason.INVALID_INPUT, {"read": family_name, "fields": list(fields), "lookback": lookback,
                                             "rule": "fields / lookback exceed the declared read"})

    def _decision_days(self, lookback: int) -> tuple[date, ...]:
        cal = self.access.calendar
        return tuple(cal.prev_td(self.data_day, k) for k in range(lookback - 1, -1, -1))

    def _gather_daily(self, inp: FamilyInput, fields: tuple[str, ...], lookback: int):
        fam, refs = inp.family, inp.need.chosen[-lookback:]
        w, n, c = lookback, self.axis.size, len(fields)
        values = np.full((w, n, c), np.nan)
        cover = np.zeros((w, n), dtype=bool)
        can_batch_ensure = self.access.cache and self.access.raw.budget_bytes > 0
        for k, ref in enumerate(refs):
            lay = self._layouts[ref.snapshot_id]
            gmap = self.access.exact_map(self.axis, fam, ref, lay)
            hit = gmap >= 0
            cover[k] = hit
            ftoken, _ = self.access._filter(fam, ref)
            missing_fields: list[tuple[int, str]] = []
            for j, f in enumerate(fields):
                bkey = ("block", self.axis.label, ref.snapshot_id, ftoken, lay.token, f)
                blk = self.access.blocks.peek(bkey)
                dtype = self.access._col_dtypes.get((ref.snapshot_id, f))
                if blk is not None and dtype is not None:
                    self.access.blocks.stats.hits += 1
                    values[k][:, j] = blk
                else:
                    missing_fields.append((j, f))
            if missing_fields:
                if can_batch_ensure and len(missing_fields) > 1:
                    self.access.ensure(fam, ref, tuple(f for _, f in missing_fields), inp.purpose)
                for j, f in missing_fields:
                    col = self.access.column(fam, ref, f, inp.purpose)
                    values[k][:, j] = self.access.block(self.axis, fam, ref, lay, f, col, gmap)
        return values, cover, np.isfinite(values)

    def _read_daily(self, inp: FamilyInput, fields: tuple[str, ...], lookback: int,
                    signature: tuple = ()) -> AlignedSeries:
        fam, refs = inp.family, inp.need.chosen[-lookback:]
        access = self.access
        arrays = None
        if signature and lookback > 1 and fields and fam.grain == FULL_SNAPSHOT:
            key = (fam.name, fields)
            panel = access._panels.get(key)
            previous = panel.nbytes if panel else 0
            if panel is None or panel.window != lookback:
                panel = RollingDailyPanel(lookback, len(fields))

            def gather(count):
                result = self._gather_daily(inp, fields, count)
                access.stats.panel_rows += count
                return result

            arrays = panel.read(self.axis.ids, signature, access.raw, gather)
            if arrays is None:
                access.stats.panel_bypasses += 1
            else:
                access.raw.budget_bytes += previous - panel.nbytes
                access._panels[key] = panel
        if arrays is None:
            arrays = self._gather_daily(inp, fields, lookback)
        values, cover, valid = arrays
        dtypes = {access._col_dtypes[r.snapshot_id, f] for r in refs for f in fields}
        filled = np.broadcast_to(False, valid.shape) if signature else np.zeros_like(valid)
        return AlignedSeries(f"{fam.name}.{','.join(fields)}", fields, self.axis, self._decision_days(lookback),
                             values, cover, valid, filled, cover if signature else cover.copy(), ",".join(sorted(dtypes)),
                             tuple(r.snapshot_id for r in refs), "daily_exact",
                             sample_policy=getattr(self.meta, "sample_policy", "observed"),
                             file_days=tuple(r.file_day for r in refs))

    def _read_sparse(self, inp: FamilyInput, fields: tuple[str, ...], lookback: int) -> AlignedSeries:
        fam, refs = inp.family, inp.need.chosen
        cal = self.access.calendar
        latest = cal.prev_td(self.data_day, fam.di_shift_back_days)
        asof_days = tuple(cal.prev_td(latest, k) for k in range(lookback - 1, -1, -1))
        layouts = [self._layouts[r.snapshot_id] for r in refs]
        total_rows = sum(lay.rows.size for lay in layouts)
        stacked = np.empty((total_rows, len(fields)), dtype=np.float64)
        dtypes = set()
        can_batch_ensure = self.access.cache and self.access.raw.budget_bytes > 0 and len(fields) > 1
        offset = 0
        for ref, lay in zip(refs, layouts):
            if can_batch_ensure:
                self.access.ensure(fam, ref, fields, inp.purpose)
            cols = [self.access.column(fam, ref, f, inp.purpose) for f in fields]
            dtypes.update(col.dtype for col in cols)
            m = lay.rows.size
            if m:
                for j, col in enumerate(cols):
                    stacked[offset:offset + m, j] = col.values[lay.rows]
                offset += m
        _check_finite(stacked, fam.name, fields)
        gmap = self.access.asof_map(self.axis, fam, refs, layouts, asof_days) if refs else \
            np.full((lookback, self.axis.size), -1, dtype=np.int64)
        cover = gmap >= 0
        values = np.full((lookback, self.axis.size, len(fields)), np.nan)
        values[cover] = stacked[gmap[cover]]
        valid = cover[..., None] & np.isfinite(values)
        return AlignedSeries(f"{fam.name}.{','.join(fields)}", fields, self.axis, self._decision_days(lookback),
                             values, cover, valid, np.zeros_like(valid), cover.copy(), ",".join(sorted(dtypes)),
                             tuple(r.snapshot_id for r in refs), "asof_backward",
                             sample_policy=getattr(self.meta, "sample_policy", "observed"), file_days=asof_days)

    def _read_frame(self, inp: FrameInput, fields: tuple[str, ...]) -> AlignedSeries:
        if inp.fields is not None and not set(fields) <= set(inp.fields):
            raise Refusal(Reason.INVALID_INPUT, {"read": inp.name, "fields": list(fields),
                                                 "declared": list(inp.fields), "rule": "fields exceed the declared read"})
        missing = [f for f in fields if f not in inp.frame.columns]
        if missing:
            raise Refusal(Reason.INVALID_INPUT, {"source": inp.name, "missing_columns": missing})
        if not fields:
            mat = np.zeros((inp.frame.height, 0))
        elif all(inp.frame[f].dtype == pl.Float64 for f in fields):
            mat = np.column_stack([inp.frame[f].to_numpy() for f in fields]) if inp.frame.height else \
                np.zeros((0, len(fields)))
        else:
            mat = inp.frame.select([pl.col(f).cast(pl.Float64) for f in fields]).to_numpy()
        _check_finite(mat, inp.name, fields)
        src_ids = self._frame_ids[inp.name]
        key = ("frame", self.axis.label, inp.lineage)

        def build():
            t0 = time.perf_counter()
            out = _match(self.axis.ids, src_ids, np.arange(inp.frame.height, dtype=np.int64))
            self.access.stats.ms["map"] += (time.perf_counter() - t0) * 1e3
            return src_ids.copy(), out

        _, gmap = self.access.maps.get(key, build, valid=lambda entry: np.array_equal(entry[0], src_ids))
        hit = gmap >= 0
        values = np.full((1, self.axis.size, len(fields)), np.nan)
        values[0][hit] = mat[gmap[hit]]
        rows = hit[None, :]
        valid = rows[..., None] & np.isfinite(values)
        filled = np.zeros_like(valid)
        field_absent = np.zeros_like(valid)
        for j, f in enumerate(fields):        # upstream fills stay fills; upstream structural absence stays absence
            for suffix, target in ((FILLED_SUFFIX, filled), (ABSENT_SUFFIX, field_absent)):
                if f"{f}{suffix}" in inp.frame.columns:
                    target[0, hit, j] = inp.frame[f"{f}{suffix}"].fill_null(True).to_numpy().astype(bool)[gmap[hit]]
        absent_all = field_absent[0].all(axis=1) if fields else np.zeros(self.axis.size, dtype=bool)
        cover = rows & ~absent_all[None, :]           # key coverage: a source key existed for some field read
        field_absent &= cover[..., None]
        raw = np.where(rows[..., None] & np.isfinite(values), values, np.nan)   # upstream results, fills included
        valid &= ~filled & ~field_absent
        days = (self.data_day,) if self.data_day is not None else ()
        return AlignedSeries(f"{inp.name}.{','.join(fields)}", fields, self.axis, days, values, cover, valid,
                             filled, rows.copy(), "float64", (inp.lineage,), "same_use_day",
                             sample_policy=getattr(self.meta, "sample_policy", "observed"), file_days=days,
                             raw=raw, raw_filled=filled & np.isfinite(values), field_absent=field_absent)

    # ------------------------------------------------------------------ align / emit
    def anchor_mask(self, dates: tuple[date, ...]) -> np.ndarray:
        """[W, N] declared anchor universe per decision row (family key coverage, symbol master or ids)."""
        anchor = getattr(self.meta, "anchor", None) or {}
        if "family" in anchor:
            fam = anchor["family"]
            return self.read(fam, lookback=len(dates), fields=()).key_coverage
        if anchor.get("symbol_master"):
            master = self.access._master()
            return np.stack([np.isin(self.axis.ids, master.universe(d)) for d in dates])
        if "ids" in anchor:
            return np.broadcast_to(np.isin(self.axis.ids, np.asarray(anchor["ids"], np.int64)),
                                   (len(dates), self.axis.size)).copy()
        raise Refusal(Reason.INVALID_INPUT, {"coverage": "anchor", "rule": "the alpha declares no anchor"})

    def align(self, *series: AlignedSeries, coverage: str = "intersection", fill_value=None, fill_values=None,
              base: int | None = None, sample: str | None = None) -> tuple[AlignedSeries, ...] | AlignedSeries:
        """LT-003 §5 coverage, fill and sample policy over N series; no key re-matching."""
        t0 = time.perf_counter()
        align_key = None
        if self._day_cache_active and series:
            meta_map = self.access._day_series_meta
            if all(id(s) in meta_map for s in series):
                fill_key = _fill_cache_key(fill_value, fill_values)
                anchor_key = _anchor_cache_key(getattr(self.meta, "anchor", None)) if coverage == "anchor" else ()
                if fill_key is not None and anchor_key is not None:
                    series_keys = tuple(meta_map[id(s)][1] for s in series)
                    align_key = (series_keys, coverage, fill_key, base, sample, anchor_key)
                    hit = self.access._day_align.get(align_key)
                    if hit is not None:
                        self.access.stats.day_align_hits += 1
                        self.access.stats.ms["align"] += (time.perf_counter() - t0) * 1e3
                        return hit if len(hit) > 1 else hit[0]
        mask = self.anchor_mask(series[0].dates) if coverage == "anchor" else None
        if align_key is not None:
            # Shared reads already contain NaN for every unobserved cell.
            series = tuple(replace(s, raw=s.values) if s.raw is None else s for s in series)
        out = align(*series, coverage=coverage, fill_value=fill_value, fill_values=fill_values, base=base,
                    anchor_mask=mask, sample=sample)
        if align_key is not None:
            out = tuple(s.mark_readonly() for s in out)
            self.access._day_align[align_key] = out
            for j, s in enumerate(out):
                self.access._day_series_meta[id(s)] = (s, ("aligned", align_key, j))
        self.access.stats.ms["align"] += (time.perf_counter() - t0) * 1e3
        return out if len(out) > 1 else out[0]

    def emit(self, series: AlignedSeries | None = None, /, **outputs: AlignedSeries) -> None:
        """Emit declared outputs at the last decision row (multi-field AlignedSeries or keyword single-field series)."""
        if series is not None:
            if outputs:
                raise Refusal(Reason.INVALID_INPUT, {"emit": "pass either one AlignedSeries or keyword outputs, not both"})
            if not isinstance(series, AlignedSeries):
                raise Refusal(Reason.INVALID_INPUT, {"emit": type(series).__name__, "rule": "expected AlignedSeries"})
            if series.axis.label != self.axis.label:
                raise Refusal(Reason.INVALID_INPUT, {"emit": series.name, "rule": "series must be on this context axis"})
            declared = tuple(getattr(self.meta, "outputs", ()) or series.fields)
            if tuple(series.fields) == declared:
                col_idx = None
            elif len(series.fields) == len(declared) and set(series.fields) == set(declared):
                col_idx = [series.fields.index(o) for o in declared]
            elif len(declared) == 1 and len(series.fields) == 1:
                col_idx = None
            else:
                raise Refusal(Reason.INVALID_INPUT, {"emit": list(series.fields), "declared": list(declared)})
            domain = series.domain[-1]
            vals = series.values[-1][domain]
            filled_mat = series.filled[-1][domain]
            absent_mat = series.structural_absent[-1][domain]
            if col_idx is not None:
                vals = vals[:, col_idx]
                filled_mat = filled_mat[:, col_idx]
                absent_mat = absent_mat[:, col_idx]
            vals, inf_counts, inf_mask = _sanitize_inf(vals, declared)
            marks = {}
            for j, o in enumerate(declared):
                f_col = filled_mat[:, j]
                if inf_mask is not None:
                    f_col = f_col & ~inf_mask[:, j]
                marks[f"{o}{FILLED_SUFFIX}"] = f_col
                marks[f"{o}{ABSENT_SUFFIX}"] = absent_mat[:, j]
            prov: dict[str, Any] = {"marks": marks}
            if inf_counts:
                prov["inf_sanitized"] = inf_counts
                prov["inf_sanitized_total"] = int(sum(inf_counts.values()))
            self._rows = (self.axis.ids[domain], vals, prov)
            return

        declared = tuple(getattr(self.meta, "outputs", ()) or outputs)
        if set(outputs) != set(declared):
            raise Refusal(Reason.INVALID_INPUT, {"emit": sorted(outputs), "declared": list(declared)})
        domain = np.zeros(self.axis.size, dtype=bool)
        for s in outputs.values():
            if not isinstance(s, AlignedSeries) or s.axis.label != self.axis.label or len(s.fields) != 1:
                raise Refusal(Reason.INVALID_INPUT, {"emit": getattr(s, "name", type(s).__name__),
                                                     "rule": "one-field series on this context"})
            domain |= s.domain[-1]
        values = np.column_stack([np.where(outputs[o].domain[-1], outputs[o].values[-1][:, 0], np.nan)
                                  for o in declared]) if declared else np.zeros((self.axis.size, 0))
        vals_dom, inf_counts, inf_mask = _sanitize_inf(values[domain], declared)
        marks = {}
        for j, o in enumerate(declared):
            f_col = (outputs[o].filled[-1][:, 0] & outputs[o].domain[-1])[domain]
            if inf_mask is not None:
                f_col = f_col & ~inf_mask[:, j]
            marks[f"{o}{FILLED_SUFFIX}"] = f_col
            marks[f"{o}{ABSENT_SUFFIX}"] = outputs[o].structural_absent[-1][:, 0][domain]
        prov = {"marks": marks}
        if inf_counts:
            prov["inf_sanitized"] = inf_counts
            prov["inf_sanitized_total"] = int(sum(inf_counts.values()))
        self._rows = (self.axis.ids[domain], vals_dom, prov)

    def emit_rows(self, ids: np.ndarray, values: np.ndarray, provenance: dict | None = None) -> None:
        """Kernel-level emit: explicit ids and values [n, outputs] (e.g. Barra keeps its own row rule)."""
        arr = np.asarray(values, dtype=np.float64)
        prov = dict(provenance or {})
        if arr.ndim == 2:
            declared = tuple(getattr(self.meta, "outputs", ()) or ())
            col_names = declared if len(declared) == arr.shape[1] else tuple(f"col_{j}" for j in range(arr.shape[1]))
            arr, inf_counts, inf_mask = _sanitize_inf(arr, col_names)
            if inf_counts:
                prov["inf_sanitized"] = inf_counts
                prov["inf_sanitized_total"] = int(sum(inf_counts.values()))
                if "marks" in prov and inf_mask is not None:
                    marks = dict(prov["marks"])
                    for j, o in enumerate(col_names):
                        k = f"{o}{FILLED_SUFFIX}"
                        if k in marks:
                            marks[k] = np.asarray(marks[k], dtype=bool) & ~inf_mask[:, j]
                    prov["marks"] = marks
        self._rows = (np.asarray(ids, dtype=np.int64), arr, prov)

    def result(self):
        if self._rows is None:
            raise Refusal(Reason.INVALID_INPUT, {"alpha": getattr(self.meta, "name", "?"), "emit": "nothing emitted"})
        ids, values, prov = self._rows
        return (ids, values, prov) if prov else (ids, values)


# ---------------------------------------------------------------------- pure helpers
FILLED_SUFFIX = "__filled"   # committed next to an emitted output: True where the value came from a fill
ABSENT_SUFFIX = "__absent"   # ... and True where no source key existed (structural absence) at that cell


def anchor_ids(access: DataAccess, meta, data_day: date | None, rows: int) -> list[np.ndarray]:
    """Declared anchor ids over every decision row of the window (instruments that left keep their rows)."""
    anchor = getattr(meta, "anchor", None) or {}
    if "ids" in anchor:
        return [np.asarray(anchor["ids"], dtype=np.int64)]
    if anchor.get("symbol_master") and data_day is not None:
        cal = access.calendar
        days = [cal.prev_td(data_day, k) for k in range(rows) if cal.index(data_day) >= k]
        return [access._master().universe(d) for d in days]
    return []


def _days(series: pl.Series, source: str) -> np.ndarray:
    if series.null_count():
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "null_di": int(series.null_count())})
    dt = series.dtype
    if dt == pl.Date:
        s = series
    elif dt == pl.String:
        if series.len() >= 1 and (series.len() == 1 or (series == series[0]).all()):
            val = day_number(date.fromisoformat(series[0]))
            return np.full(series.len(), val, dtype=np.int64)
        s = series.str.to_date("%Y-%m-%d")
    elif isinstance(dt, pl.Datetime):
        s = series.dt.date()
    elif dt.is_integer():
        if series.len() >= 1 and (series.len() == 1 or (series == series[0]).all()):
            v = int(series[0])
            val = day_number(date(v // 10000, (v // 100) % 100, v % 100))
            return np.full(series.len(), val, dtype=np.int64)
        s = series.cast(pl.String).str.to_date("%Y%m%d")
    else:
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "di_dtype": str(dt)})
    return s.to_numpy().astype("datetime64[D]").astype(np.int64)


def _column(series: pl.Series, source: str, name: str) -> Column:
    dt = series.dtype
    if not (dt.is_numeric() or dt == pl.Boolean):
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "field": name, "non_numeric_dtype": str(dt)})
    try:
        if dt == pl.Float64:
            values = np.ascontiguousarray(series.to_numpy(), dtype=np.float64)
        elif dt.is_integer() and series.null_count() == 0:
            values = np.ascontiguousarray(series.to_numpy(), dtype=np.float64)
        else:
            values = np.ascontiguousarray(series.cast(pl.Float64).fill_null(np.nan).to_numpy(), dtype=np.float64)
    except (pl.exceptions.PolarsError, ValueError) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "field": name, "decode_error": str(exc)}) from exc
    return Column(values, str(dt).lower())


def _key_columns(family: DataFamily) -> tuple[str, ...]:
    """Columns decoded for every partition: di, ii, known_at, extra key columns (+ multi-value record times)."""
    record = (family.event_time, family.sequence) if family.grain == MULTI_VALUE else ()
    return tuple(dict.fromkeys((family.di_index, family.ii_index, family.known_at, *family.key[2:], *record)))


def _record_columns(family: DataFamily, frame: pl.DataFrame) -> dict:
    """Raw int64 record columns of a multi_value partition (exact values, comparable across file days)."""
    out = {}
    for name, col in [(k, k) for k in family.record_key] + [("revision", family.revision), ("sequence", family.sequence)]:
        s = frame[col]
        if s.null_count() or not s.dtype.is_integer():
            raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "record_column": col, "dtype": str(s.dtype),
                                                 "nulls": int(s.null_count()), "rule": "non-null integers"})
        out[name] = s.cast(pl.Int64).to_numpy()
    out["event_ns"] = _known_ns(frame[family.event_time], family.name)
    return out


def _extra_ranks(family: DataFamily, frame: pl.DataFrame) -> np.ndarray:
    """Exact order of the extra key columns as dense int64 ranks (tie-breaker first, then declared order)."""
    names = ([family.tie_breaker] if family.tie_breaker else []) + [c for c in family.key[2:] if c != family.tie_breaker]
    cols = []
    for c in names:
        col = frame[c]
        if col.null_count():
            raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "null_key_column": c})
        cols.append(col.rank("dense").cast(pl.Int64).to_numpy() if col.len() else np.zeros(0, np.int64))
    return np.column_stack(cols).astype(np.int64) if cols else np.zeros((frame.height, 0), np.int64)


def _sanitize_inf(values: np.ndarray, columns: Sequence[str]) -> tuple[np.ndarray, dict[str, int], np.ndarray | None]:
    """Sanitize +/-inf cells to NaN and return per-column counts (zero-copy fast path when finite)."""
    if not values.size:
        return values, {}, None
    inf_mask = np.isinf(values)
    if not inf_mask.any():
        return values, {}, None
    clean = np.array(values, dtype=np.float64, copy=True)
    clean[inf_mask] = np.nan
    counts = inf_mask.sum(axis=0)
    per_col = {col: int(cnt) for col, cnt in zip(columns, counts) if cnt}
    return clean, per_col, inf_mask


def _check_finite(values: np.ndarray, source: str, columns: Sequence[str] | None = None) -> None:
    if values.size and np.isinf(values).any():
        mask = np.isinf(values)
        evidence: dict[str, Any] = {"source": source, "inf_values": int(mask.sum())}
        if columns is not None:
            if values.ndim >= 2 and values.shape[-1] == len(columns):
                counts = mask.reshape(-1, len(columns)).sum(axis=0)
                bad = {col: int(cnt) for col, cnt in zip(columns, counts) if cnt}
            elif len(columns) == 1:
                bad = {columns[0]: int(mask.sum())}
            else:
                bad = {}
            if bad:
                evidence["inf_columns"] = list(bad)
                evidence["inf_by_column"] = bad
        raise Refusal(Reason.INVALID_INPUT, evidence)


def _frame_ids(frame: pl.DataFrame, source: str) -> np.ndarray:
    if is_segmented(frame):                   # multi-value output: unique on (instrument_id, segment_pos)
        if frame.select("instrument_id", SEGMENT_POS).is_duplicated().any():
            raise Refusal(Reason.INVALID_INPUT, {"source": source, "duplicate_segment_rows": True})
        return np.unique(frame["instrument_id"].to_numpy().astype(np.int64))
    ids = frame["instrument_id"].to_numpy().astype(np.int64)
    srt = np.sort(ids)
    if srt.size and (np.diff(srt) == 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": source,
                                             "duplicate_ids": np.unique(srt[1:][np.diff(srt) == 0]).tolist()[:10]})
    return ids


def _estimate_raw_bytes(family: DataFamily, ref: PartitionRef, need_keys: bool, missing: tuple[str, ...]) -> int:
    """Approximate in-memory bytes for a partition's uncached keys and columns using manifest row_count."""
    rows = int(ref.row_count or 0)
    if rows <= 0:
        return 0
    key_cols = (3 + len(family.key[2:]) + (2 if family.grain == MULTI_VALUE else 0)) if need_keys else 0
    return rows * 8 * (key_cols + len(missing))


def _held_raw_bytes(ring: Ring, snapshot_id: str, token: str, need_keys: bool, missing: tuple[str, ...]) -> int:
    total = ring.size_of(("keys", snapshot_id, token)) if need_keys else 0
    return total + sum(ring.size_of(("col", snapshot_id, token, c)) for c in missing)


def _norm_fill_spec(spec) -> tuple | None:
    if spec is None:
        return ("none",)
    if isinstance(spec, bool):
        return None
    if isinstance(spec, (int, float)):
        return ("const", float(spec))
    if isinstance(spec, dict):
        items = []
        for k in sorted(spec):
            v = spec[k]
            if v is None:
                items.append((k, None))
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            else:
                items.append((k, float(v)))
        return ("dict", tuple(items))
    return None


def _fill_cache_key(fill_value, fill_values) -> tuple | None:
    if fill_value is not None and fill_values is not None:
        return None
    if fill_values is not None:
        if not isinstance(fill_values, (list, tuple)):
            return None
        parts = tuple(_norm_fill_spec(v) for v in fill_values)
        return None if any(p is None for p in parts) else ("list", parts)
    norm = _norm_fill_spec(fill_value)
    return None if norm is None else ("single", norm)


def _anchor_cache_key(anchor) -> tuple | None:
    if not anchor:
        return None
    if "family" in anchor:
        return ("family", str(anchor["family"]))
    if anchor.get("symbol_master"):
        return ("symbol_master",)
    return None


def _match(axis_ids: np.ndarray, ids: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Exact key match: axis position -> rows[j] where ids[j] == axis id, else -1."""
    order = np.argsort(ids, kind="stable")
    return _match_sorted(axis_ids, ids[order], rows, order)


def _match_sorted(axis_ids: np.ndarray, sorted_ids: np.ndarray, rows: np.ndarray,
                  sorted_order: np.ndarray | None = None) -> np.ndarray:
    """Exact key match using a pre-sorted id index (no per-call argsort on daily drift)."""
    if not sorted_ids.size:
        return np.full(axis_ids.size, -1, dtype=np.int64)
    if sorted_ids.size == axis_ids.size and np.array_equal(sorted_ids, axis_ids):
        return rows[sorted_order] if sorted_order is not None else rows.copy()
    pos = np.searchsorted(sorted_ids, axis_ids)
    clipped = np.minimum(pos, sorted_ids.size - 1)
    hit = (pos < sorted_ids.size) & (sorted_ids[clipped] == axis_ids)
    out = np.full(axis_ids.size, -1, dtype=np.int64)
    matched = clipped[hit]
    out[hit] = rows[sorted_order[matched]] if sorted_order is not None else rows[matched]
    return out


def _match_layout(axis_ids: np.ndarray, layout: Layout) -> np.ndarray:
    if layout.sorted_ids is not None:
        return _match_sorted(axis_ids, layout.sorted_ids, layout.rows, layout.sorted_order)
    return _match(axis_ids, layout.ids, layout.rows)


def _legal_rows(family: DataFamily, ref: PartitionRef, keys: PartitionKeys, visible: np.ndarray, token: str,
                late: int) -> Layout:
    rows = np.flatnonzero(visible)
    ids, econ = keys.ids[rows], keys.econ[rows]
    max_known_ns = (int(keys.known.max()) if keys.known.size else -(1 << 62)) if late == 0 else None
    if (ids < 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "unknown_instruments": int((ids < 0).sum()),
                                             "file_day": ref.file_day.isoformat()})
    if family.grain != SPARSE_EVENT and (econ != day_number(ref.file_day)).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "di_mismatch_rows": int((econ != day_number(
            ref.file_day)).sum()), "file_day": ref.file_day.isoformat(), "di_index": family.di_index})
    extra = keys.extra[rows]
    if extra.shape[1] == 0 and family.grain != SPARSE_EVENT:
        if ids.size > 1 and not (ids[1:] > ids[:-1]).all():
            order = np.argsort(ids, kind="stable")
            srt = ids[order]
            if (np.diff(srt) == 0).any():
                dup = np.unique(srt[1:][np.diff(srt) == 0]).tolist()[:10]
                raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "duplicate_ids": dup})
            return Layout(token, rows, ids, econ, late, sorted_ids=srt, sorted_order=order, max_known_ns=max_known_ns)
        return Layout(token, rows, ids, econ, late, sorted_ids=ids, sorted_order=None, max_known_ns=max_known_ns)
    order = np.lexsort(tuple(extra[:, j] for j in reversed(range(extra.shape[1]))) + (ids, econ))
    rows, ids, econ, extra = rows[order], ids[order], econ[order], extra[order]
    same_key = (np.diff(econ) == 0) & (np.diff(ids) == 0)
    same_full = same_key & (np.diff(extra, axis=0) == 0).all(axis=1)
    if same_full.any():                       # refusal only on the full declared key
        dup = np.unique(ids[1:][same_full]).tolist()[:10]
        raise Refusal(Reason.INVALID_INPUT, {"source": family.name, "duplicate_full_key": dup} if family.event_key
                      else {"source": family.name, "duplicate_ids": dup})
    if family.event_key and family.grain != MULTI_VALUE:   # one event per (di, ii): the highest extra key wins
        keep = np.ones(rows.size, dtype=bool)
        keep[:-1] = ~same_key
        rows, ids, econ = rows[keep], ids[keep], econ[keep]
    if family.grain != SPARSE_EVENT:
        back = np.argsort(rows, kind="stable")      # daily layout keeps file row order
        rows, ids, econ = rows[back], ids[back], econ[back]
        if ids.size > 1 and not (ids[1:] > ids[:-1]).all():
            s_order = np.argsort(ids, kind="stable")
            return Layout(token, rows, ids, econ, late, sorted_ids=ids[s_order], sorted_order=s_order,
                          max_known_ns=max_known_ns)
        return Layout(token, rows, ids, econ, late, sorted_ids=ids, sorted_order=None, max_known_ns=max_known_ns)
    return Layout(token, rows, ids, econ, late, max_known_ns=max_known_ns)


def _build_sorted_asof(refs, layouts) -> _SortedAsof:
    """Sort sparse event rows once by (id, econ, version priority) ascending."""
    if not layouts:
        empty = np.zeros(0, dtype=np.int64)
        return _SortedAsof(empty, empty, empty)
    order = sorted(range(len(refs)), key=lambda k: (refs[k].available_time, refs[k].revision_id))
    priority = {k: r for r, k in enumerate(order)}
    ids = np.concatenate([lay.ids for lay in layouts])
    if not ids.size:
        empty = np.zeros(0, dtype=np.int64)
        return _SortedAsof(empty, empty, empty)
    econ = np.concatenate([lay.econ for lay in layouts])
    rank = np.concatenate([np.full(lay.ids.size, priority[k], dtype=np.int64) for k, lay in enumerate(layouts)])
    srt = np.lexsort((rank, econ, ids))
    return _SortedAsof(ids[srt], econ[srt], srt.astype(np.int64, copy=False))


def _asof_query(axis_ids: np.ndarray, idx: _SortedAsof, asof_days: tuple[date, ...],
                tolerance: int | None, calendar) -> np.ndarray:
    """Resolve backward as-of positions for every as-of day via searchsorted on the sorted index."""
    w, n = len(asof_days), axis_ids.size
    out = np.full((w, n), -1, dtype=np.int64)
    if w == 0 or n == 0 or idx.ids.size == 0:
        return out
    d_nums = [day_number(d) for d in asof_days]
    lo_nums = [
        day_number(calendar.prev_td(d, tolerance))
        if (tolerance is not None and calendar.index(d) >= tolerance)
        else None
        for d in asof_days
    ]
    s_ids, s_econ, s_pos = idx.ids, idx.econ, idx.pos
    a_pos = np.searchsorted(axis_ids, s_ids)
    in_axis = (a_pos < n) & (axis_ids[np.minimum(a_pos, n - 1)] == s_ids)
    if not in_axis.any():
        return out
    f_aidx = a_pos[in_axis]
    f_econ = s_econ[in_axis]
    f_pos = s_pos[in_axis]
    econ_min = min(int(f_econ.min()), min(d_nums))
    econ_max = max(int(f_econ.max()), max(d_nums))
    econ_base = econ_min - 1
    span = np.int64(econ_max - econ_base + 2)
    ckey = f_aidx * span + (f_econ - econ_base)
    axis_base = np.arange(n, dtype=np.int64) * span
    for t, (d_num, lo_num) in enumerate(zip(d_nums, lo_nums)):
        pos = np.searchsorted(ckey, axis_base + (d_num - econ_base), side="right") - 1
        ok = pos >= 0
        if not ok.any():
            continue
        ok_idx = np.flatnonzero(ok)
        p_ok = pos[ok_idx]
        hit = f_aidx[p_ok] == ok_idx
        if lo_num is not None:
            hit &= f_econ[p_ok] >= lo_num
        if hit.any():
            out[t, ok_idx[hit]] = f_pos[p_ok[hit]]
    return out


def _asof(axis_ids, refs, layouts, asof_days, tolerance, calendar) -> np.ndarray:
    """Backward as-of on economic time; on the same economic day the later version (known, revision) wins."""
    if not layouts:
        return np.full((len(asof_days), axis_ids.size), -1, dtype=np.int64)
    return _asof_query(axis_ids, _build_sorted_asof(refs, layouts), asof_days, tolerance, calendar)
