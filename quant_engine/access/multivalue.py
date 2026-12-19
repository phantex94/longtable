"""ctx.read_multi (LTQE-5): raw multi-values through PIT and alignment as a Segmented Array.

A multi_value family is planned like a daily window (every session partition
required); its as-of view keeps the latest revision of each logical record
known at the DI cutoff and drops records older than the staleness window.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Callable

import numpy as np

from ..records import MULTI_VALUE, Reason, Refusal
from ..segmented import SegmentedBlock, aggregate, is_segmented
from .context import to_ns
from .series import AlignedSeries, Axis

DEFAULT_STALENESS_DAYS = 90      # provisional (LTQE-5 O1, results/DECISIONS.md M1)
VIEWS = ("asof", "history")
DAY_NS = 86_400 * 10**9


@dataclass(frozen=True)
class MultiSeries:
    """Multi-value read on one context axis; aggregators turn it into ordinary AlignedSeries."""
    name: str
    fields: tuple[str, ...]
    axis: Axis
    block: SegmentedBlock
    day: date | None                 # decision row (data_day of the use_day)
    ref_day: date | None             # latest file day of the window (None: upstream output)
    view: str
    staleness_days: int | None
    lineage: tuple[str, ...]
    sample_policy: str = "observed"

    def where(self, mask: np.ndarray) -> MultiSeries:
        """Keep rows where mask [M] holds (e.g. one fiscal period); aggregators then see only those."""
        return replace(self, block=self.block.where(mask))

    def where_key(self, column: str, value: int) -> MultiSeries:
        if column not in self.block.columns:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "column": column,
                                                 "columns": sorted(self.block.columns)})
        return self.where(self.block.columns[column] == value)

    def agg(self, how: str | Callable, field: str | None = None, name: str | None = None) -> AlignedSeries:
        """One value per axis instrument; count covers the whole axis (0 is observed), others only rows > 0."""
        values, covered = aggregate(self.block, how, field)
        label = name or (how if isinstance(how, str) else getattr(how, "__name__", "custom"))
        cover = covered[None, :]
        valid = cover[..., None] & np.isfinite(values)[None, :, None]
        days = (self.day,) if self.day is not None else ()
        return AlignedSeries(f"{self.name}:{label}", (label,), self.axis, days, values[None, :, None], cover.copy(),
                             valid, np.zeros_like(valid), cover.copy(), "float64", self.lineage,
                             f"multi_value_{self.view}", sample_policy=self.sample_policy,
                             file_days=(self.ref_day,) if self.ref_day is not None else days)

    def count(self) -> AlignedSeries:
        return self.agg("count")

    def mean(self, field: str | None = None) -> AlignedSeries:
        return self.agg("mean", field)

    def median(self, field: str | None = None) -> AlignedSeries:
        return self.agg("median", field)

    def dispersion(self, field: str | None = None) -> AlignedSeries:
        return self.agg("dispersion", field)

    def latest(self, field: str | None = None) -> AlignedSeries:
        return self.agg("latest", field)

    def apply(self, fn: Callable[[np.ndarray], float], field: str | None = None,
              name: str | None = None) -> AlignedSeries:
        return self.agg(fn, field, name)


def event_days(event_ns: np.ndarray, tz) -> np.ndarray:
    """Calendar-timezone day numbers of UTC ns times."""
    offset = int(tz.utcoffset(None) / timedelta(microseconds=1)) * 1000
    return np.floor_divide(event_ns + offset, DAY_NS)


def _validate_timestamps(block: SegmentedBlock, tz, source: str = "segmented") -> None:
    """Quarantine impossible record timestamps: event after known_at or event day after file_day."""
    if not block.size:
        return
    event_ns = block.columns["event_ns"]
    known_ns = block.columns["known_ns"]
    after_known = event_ns > known_ns
    if after_known.any():
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "reason": "event_after_known",
                                             "rows": int(after_known.sum())})
    ev_day = event_days(event_ns, tz)
    after_file = ev_day > block.columns["file_day"]
    if after_file.any():
        raise Refusal(Reason.INVALID_INPUT, {"source": source, "reason": "event_after_file_day",
                                             "rows": int(after_file.sum())})


def asof_view(block: SegmentedBlock, ref_day: date, staleness_days: int, tz, *,
              cutoff: datetime | int | None = None, source: str = "segmented") -> SegmentedBlock:
    """Quarantine impossible times, enforce economic/knowledge bounds, pick latest revision, drop stale."""
    _validate_timestamps(block, tz, source)
    if not block.size:
        return block
    ref_num = int(np.datetime64(ref_day, "D").astype(np.int64))
    ev_day = event_days(block.columns["event_ns"], tz)
    eligible = (ev_day <= ref_num) & (block.columns["file_day"] <= ref_num)
    if cutoff is not None:
        cutoff_ns = cutoff if isinstance(cutoff, int) else to_ns(cutoff)
        eligible &= block.columns["known_ns"] <= cutoff_ns
    latest = block.where(eligible).latest_revision()
    if not latest.size:
        return latest
    age = ref_num - event_days(latest.columns["event_ns"], tz)
    return latest.where((age >= 0) & (age <= staleness_days))


def _declared_window(ctx, family_name: str, fields: tuple[str, ...]):
    for inp in sorted(ctx._inputs[family_name], key=lambda i: -len(i.need.file_days)):
        if set(fields) <= set(inp.need.spec.columns):
            return inp
    raise Refusal(Reason.INVALID_INPUT, {"read_multi": family_name, "fields": list(fields),
                                         "rule": "fields exceed the declared read"})


def read_multi(ctx, name: str, fields, *, view: str = "asof", staleness_days: int | None = None) -> MultiSeries:
    """Segmented read of a multi_value family (window of the declared read) or of a segmented upstream output."""
    if view not in VIEWS:
        raise Refusal(Reason.INVALID_INPUT, {"read_multi": name, "view": view, "allowed": list(VIEWS)})
    source, fields = ctx._split(name, fields)
    t0 = time.perf_counter()
    policy = getattr(ctx.meta, "sample_policy", "observed")
    if source in ctx._frames:
        inp = ctx._frames[source]
        if inp.fields is not None and not set(fields) <= set(inp.fields):
            raise Refusal(Reason.INVALID_INPUT, {"read": inp.name, "fields": list(fields), "declared": list(inp.fields)})
        if not is_segmented(inp.frame):
            raise Refusal(Reason.INVALID_INPUT, {"read_multi": source, "rule": "upstream output is not multi-value"})
        block = SegmentedBlock.from_frame(inp.frame, fields, ctx.axis.ids, source=source)
        _finite(block, source)
        _validate_timestamps(block, ctx.access.calendar.tz, source)
        out = MultiSeries(f"{source}.{','.join(fields)}", fields, ctx.axis, block, ctx.data_day, None, "upstream",
                          None, (inp.lineage,), policy)
    else:
        if source not in ctx._inputs:
            raise Refusal(Reason.INVALID_INPUT, {"read_multi": name, "rule": "family not declared by this alpha"})
        inp = _declared_window(ctx, source, fields)
        fam = inp.family
        if fam.grain != MULTI_VALUE:
            raise Refusal(Reason.INVALID_INPUT, {"read_multi": source, "grain": fam.grain, "rule": "multi_value only"})
        stale = staleness_days if staleness_days is not None else ctx.params.get("staleness_days",
                                                                                 DEFAULT_STALENESS_DAYS)
        if not isinstance(stale, int) or stale < 0:
            raise Refusal(Reason.INVALID_INPUT, {"read_multi": source, "staleness_days": stale})
        days = inp.need.file_days
        ref_day = days[-1]
        if view == "asof" and (ref_day - days[0]).days < stale:
            raise Refusal(Reason.INVALID_INPUT, {"read_multi": source, "window_first_day": days[0].isoformat(),
                                                 "ref_day": ref_day.isoformat(), "staleness_days": stale,
                                                 "rule": "the declared lookback must span the staleness window"})
        block = _window_block(ctx, inp, fields)
        _finite(block, source)
        _validate_timestamps(block, ctx.access.calendar.tz, source)
        if view == "asof":
            block = asof_view(block, ref_day, stale, ctx.access.calendar.tz, cutoff=ctx.cutoff, source=source)
        out = MultiSeries(f"{source}.{','.join(fields)}", fields, ctx.axis, block, ctx.data_day, ref_day, view,
                          stale if view == "asof" else None, tuple(r.snapshot_id for r in inp.need.chosen), policy)
    ctx.access.stats.ms["gather"] += (time.perf_counter() - t0) * 1e3
    return out


def _window_block(ctx, inp, fields: tuple[str, ...]) -> SegmentedBlock:
    """Every row of the window known at the cutoff (all revisions), on the context axis."""
    fam, access = inp.family, ctx.access
    parts = {k: [] for k in ("ids", "values", "known", "file_day", *fam.record_key, "revision", "sequence",
                             "event_ns")}
    for ref in inp.need.chosen:
        lay = ctx._layouts[ref.snapshot_id]
        keys = access.keys(fam, ref, inp.purpose)
        rows = lay.rows
        parts["ids"].append(lay.ids)
        cols = [access.column(fam, ref, f, inp.purpose).values[rows] for f in fields]
        parts["values"].append(np.column_stack(cols) if cols else np.zeros((rows.size, 0)))
        parts["known"].append(keys.known[rows])
        parts["file_day"].append(np.full(rows.size, int(np.datetime64(ref.file_day, "D").astype(np.int64))))
        for k in (*fam.record_key, "revision", "sequence", "event_ns"):
            parts[k].append(keys.record[k][rows])
    cat = {k: np.concatenate(v) if v else np.zeros(0, np.int64) for k, v in parts.items() if k != "values"}
    values = np.concatenate(parts["values"]) if parts["values"] else np.zeros((0, len(fields)))
    columns = {k: cat[k] for k in (*fam.record_key, "revision", "sequence", "event_ns", "file_day")}
    columns["known_ns"] = cat["known"]
    return SegmentedBlock.build(ctx.axis.ids, cat["ids"], values, fields, fam.record_key, columns, source=fam.name)


def _finite(block: SegmentedBlock, source: str) -> None:
    if block.values.size and np.isinf(block.values).any():
        mask = np.isinf(block.values)
        evidence = {"source": source, "inf_values": int(mask.sum())}
        if block.fields and block.values.shape[-1] == len(block.fields):
            counts = mask.sum(axis=0)
            bad = {col: int(cnt) for col, cnt in zip(block.fields, counts) if cnt}
            if bad:
                evidence["inf_columns"] = list(bad)
                evidence["inf_by_column"] = bad
        raise Refusal(Reason.INVALID_INPUT, evidence)
