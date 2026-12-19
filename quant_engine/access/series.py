"""AlignedSeries and the coverage / fill / sample policies (LT-003 §5).

Three separate steps: key matching (done before, by the map) -> output
coverage -> missing-value fill; the sample policy then decides which cells
enter math samples. Masks of the original observation survive every fill.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Sequence

import numpy as np

from ..records import Reason, Refusal

COVERAGES = ("intersection", "union", "left", "right", "anchor")
SAMPLE_POLICIES = ("observed", "include_filled")


@dataclass(frozen=True)
class Axis:
    """Sorted unique instrument ids every series of one context is gathered onto."""
    label: str
    ids: np.ndarray        # int64 [N]

    @property
    def size(self) -> int:
        return int(self.ids.size)


@dataclass(frozen=True)
class AlignedSeries:
    """Values [W, N, C] on one axis with the masks that LT-003 §5 requires.

    key_coverage   [W, N]    the key matched a legal row (structural presence)
    observed_valid [W, N, C] matched and the field is a finite number (original validity)
    filled         [W, N, C] the value was written by the fill policy
    domain         [W, N]    output coverage after ctx.align (default: key_coverage)
    """
    name: str
    fields: tuple[str, ...]
    axis: Axis
    dates: tuple[date, ...]        # decision rows (file days for daily families, as-of dates for sparse)
    values: np.ndarray
    key_coverage: np.ndarray
    observed_valid: np.ndarray
    filled: np.ndarray
    domain: np.ndarray
    dtype: str
    lineage: tuple[str, ...]       # snapshot ids (or parent output keys) the values come from
    time_semantics: str = "daily_exact"
    fill: str = "keep_nan"
    sample_policy: str = "observed"
    file_days: tuple[date, ...] = ()   # physical file day (or as-of day) behind each decision row
    raw: np.ndarray | None = None      # values every align starts from: observations, or computed results
    raw_filled: np.ndarray | None = None   # cells of raw that were computed from a fill (not observations)
    field_absent: np.ndarray | None = None  # [W, N, C] no source key for this field although the row exists

    @property
    def base(self) -> np.ndarray:
        return self.raw if self.raw is not None else np.where(self.observed_valid, self.values, np.nan)

    @property
    def base_filled(self) -> np.ndarray:
        return self.raw_filled if self.raw_filled is not None else np.zeros_like(self.observed_valid)

    @property
    def original_valid(self) -> np.ndarray:
        return self.observed_valid

    @property
    def absent_fields(self) -> np.ndarray:
        return self.field_absent if self.field_absent is not None else np.zeros_like(self.observed_valid)

    @property
    def structural_absent(self) -> np.ndarray:
        """[W, N, C] no legal source key for this cell (no row, or the field's own key was absent upstream)."""
        return ~self.key_coverage[..., None] | self.absent_fields

    @property
    def observed_invalid(self) -> np.ndarray:
        """[W, N, C] a key was matched but the field is null / NaN."""
        return ~self.structural_absent & ~self.observed_valid

    @property
    def effective_valid(self) -> np.ndarray:
        """[W, N, C] cells allowed into math samples under the sample policy."""
        usable = self.observed_valid | (self.filled if self.sample_policy == "include_filled" else False)
        return self.domain[..., None] & usable & np.isfinite(self.values)

    def rows(self, t: int = -1) -> tuple[np.ndarray, np.ndarray]:
        """(ids, values [n, C]) of the domain at decision row t, ids ascending."""
        keep = self.domain[t]
        return self.axis.ids[keep], self.values[t][keep]

    def vector(self, t: int = -1) -> np.ndarray:
        """Values [N] of a one-field series at decision row t (whole axis)."""
        if len(self.fields) != 1:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "vector_of_fields": list(self.fields)})
        return self.values[t][:, 0]

    def last(self) -> np.ndarray:
        """Read-only view of the latest decision row values[-1] ([N, C])."""
        view = self.values[-1].view()
        view.setflags(write=False)
        return view

    def observed(self) -> np.ndarray:
        """Values [W, N, C] masked to NaN outside observed_valid (or effective_valid if include_filled)."""
        return np.where(self.effective_valid, self.values, np.nan)

    def with_values(self, values, *, fields: Sequence[str] | str | None = None) -> AlignedSeries:
        """Build a derived series from [N], [N, C] (latest row), or [W, N, C], inheriting masks and lineage."""
        w, n, c_self = self.values.shape
        try:
            arr = np.array(values, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "with_values": str(exc)}) from exc
        if arr.ndim == 1:
            if arr.shape != (n,):
                raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "values_shape": list(arr.shape),
                                                     "expected_axis_size": n})
            vals = arr.reshape(1, n, 1)
            sl = slice(w - 1, w)
        elif arr.ndim == 2:
            if arr.shape[0] != n or arr.shape[1] < 1:
                raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "values_shape": list(arr.shape),
                                                     "expected_axis_size": n})
            vals = arr.reshape(1, n, arr.shape[1])
            sl = slice(w - 1, w)
        elif arr.ndim == 3:
            if arr.shape[0] != w or arr.shape[1] != n or arr.shape[2] < 1:
                raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "values_shape": list(arr.shape),
                                                     "expected_window": w, "expected_axis_size": n})
            vals = arr
            sl = slice(None)
        else:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "values_shape": list(arr.shape),
                                                 "rule": "values must have shape [N], [N, C], or [W, N, C]"})
        c_out = vals.shape[2]
        if fields is None:
            if c_out != c_self:
                raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "columns": c_out,
                                                     "template_fields": list(self.fields),
                                                     "rule": "pass fields=... when column count differs from template"})
            out_fields = self.fields
        else:
            out_fields = (fields,) if isinstance(fields, str) else tuple(fields)
            if (len(out_fields) != c_out or not all(isinstance(f, str) and f for f in out_fields)
                    or len(set(out_fields)) != len(out_fields)):
                raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "fields": list(out_fields),
                                                     "columns": c_out, "rule": "fields must be C unique non-empty names"})
        finite = np.isfinite(vals)
        domain = self.domain[sl].copy()
        tpl_obs = self.observed_valid[sl]
        tpl_filled = self.filled[sl]
        tpl_absent = self.structural_absent[sl]
        if out_fields == self.fields:
            key_coverage = self.key_coverage[sl].copy()
            observed_valid = tpl_obs & finite
            filled = tpl_filled & finite
            field_absent = None if self.field_absent is None else self.field_absent[sl].copy()
        elif all(f in self.fields for f in out_fields):
            idx = [self.fields.index(f) for f in out_fields]
            obs_sel = tpl_obs[..., idx]
            fill_sel = tpl_filled[..., idx]
            abs_sel = tpl_absent[..., idx]
            key_coverage = (~abs_sel).any(axis=-1)
            observed_valid = obs_sel & finite
            filled = fill_sel & finite
            field_absent = None if self.field_absent is None else (abs_sel & key_coverage[..., None])
        else:
            obs_row = tpl_obs.all(axis=-1, keepdims=True)
            fill_row = tpl_filled.any(axis=-1, keepdims=True)
            all_absent = tpl_absent.all(axis=-1)
            key_coverage = ~all_absent
            observed_valid = obs_row & finite
            filled = fill_row & finite
            field_absent = None
        computed = domain[..., None] & finite
        out_name = self.name if out_fields == self.fields else f"{self.name}[{','.join(out_fields)}]"
        out_dates = self.dates[sl] if len(self.dates) == w else self.dates
        out_file_days = self.file_days[sl] if len(self.file_days) == w else self.file_days
        return replace(
            self, name=out_name, fields=out_fields, dates=out_dates, values=vals,
            key_coverage=key_coverage, observed_valid=observed_valid, filled=filled, domain=domain,
            dtype="float64", file_days=out_file_days, raw=np.where(computed, vals, np.nan),
            raw_filled=filled & computed, field_absent=field_absent,
        )

    def xs_demean(self, mask: np.ndarray | None = None) -> AlignedSeries:
        """Cross-sectionally demean over effective_valid (and optional extra mask) cells."""
        return xs_demean(self, mask=mask)

    def xs_rank(self, mask: np.ndarray | None = None) -> AlignedSeries:
        """Cross-sectional average-tie rank in [0, 1] over effective_valid cells."""
        return xs_rank(self, mask=mask)

    def xs_zscore(self, mask: np.ndarray | None = None) -> AlignedSeries:
        """Cross-sectional z-score over effective_valid cells (NaN if std == 0)."""
        return xs_zscore(self, mask=mask)

    def field(self, name: str) -> AlignedSeries:
        """One field as its own series; key coverage becomes that field's own (as if read alone)."""
        if name not in self.fields:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "field": name, "fields": list(self.fields)})
        j = slice(self.fields.index(name), self.fields.index(name) + 1)
        cut = {k: None if getattr(self, k) is None else getattr(self, k)[..., j] for k in ("raw", "raw_filled")}
        return replace(self, fields=(name,), values=self.values[..., j], observed_valid=self.observed_valid[..., j],
                       filled=self.filled[..., j], key_coverage=~self.structural_absent[..., j.start],
                       field_absent=None, **cut)

    def with_sample_policy(self, policy: str) -> AlignedSeries:
        if policy not in SAMPLE_POLICIES:
            raise Refusal(Reason.INVALID_INPUT, {"sample_policy": policy, "allowed": list(SAMPLE_POLICIES)})
        return replace(self, sample_policy=policy)

    def tail(self, lookback: int) -> AlignedSeries:
        """Zero-copy view over the last `lookback` decision rows."""
        w = self.values.shape[0]
        if not isinstance(lookback, int) or lookback < 1 or lookback > w:
            raise Refusal(Reason.INVALID_INPUT, {"series": self.name, "tail": lookback, "window": w})
        if lookback == w:
            return self
        s = slice(w - lookback, w)
        lineage = self.lineage[s] if (self.time_semantics == "daily_exact" and len(self.lineage) == w) else self.lineage
        return replace(
            self,
            dates=self.dates[s],
            values=self.values[s],
            key_coverage=self.key_coverage[s],
            observed_valid=self.observed_valid[s],
            filled=self.filled[s],
            domain=self.domain[s],
            lineage=lineage,
            file_days=self.file_days[s] if len(self.file_days) == w else self.file_days,
            raw=None if self.raw is None else self.raw[s],
            raw_filled=None if self.raw_filled is None else self.raw_filled[s],
            field_absent=None if self.field_absent is None else self.field_absent[s],
        )

    def mark_readonly(self) -> AlignedSeries:
        """Set write=False on every array backing this series so shared caches cannot be mutated."""
        for name in ("values", "key_coverage", "observed_valid", "filled", "domain",
                     "raw", "raw_filled", "field_absent"):
            arr = getattr(self, name)
            if arr is not None:
                arr.setflags(write=False)
        return self

    def _combine(self, other, op, symbol: str) -> AlignedSeries:
        """Cell-wise math; a cell is observed only if every operand is and the result is finite."""
        if isinstance(other, AlignedSeries):
            _same_frame((self, other))
            if len(other.fields) not in (1, len(self.fields)) and len(self.fields) != 1:
                raise Refusal(Reason.INVALID_INPUT, {"fields": [list(self.fields), list(other.fields)]})
            fields = self.fields if len(self.fields) >= len(other.fields) else other.fields
            with np.errstate(all="ignore"):
                values = op(self.values, other.values)
            valid = self.observed_valid & other.observed_valid & np.isfinite(values)
            filled = (self.filled | other.filled) & np.isfinite(values)
            domain = self.domain & other.domain
            computed = domain[..., None] & np.isfinite(values)       # a result is kept by any later align
            absent = self.structural_absent & other.structural_absent   # per cell: no operand had a source key
            cover = (~absent).any(axis=-1) if fields else self.key_coverage | other.key_coverage
            return replace(self, name=f"({self.name}{symbol}{other.name})", fields=fields, values=values,
                           key_coverage=cover, observed_valid=valid,
                           filled=filled, domain=domain, lineage=tuple(dict.fromkeys(self.lineage + other.lineage)),
                           fill=f"{self.fill}{symbol}{other.fill}", raw=np.where(computed, values, np.nan),
                           raw_filled=filled & computed, field_absent=absent & cover[..., None])
        with np.errstate(all="ignore"):
            values = op(self.values, float(other))
        valid = self.observed_valid & np.isfinite(values)
        filled = self.filled & np.isfinite(values)
        computed = self.domain[..., None] & np.isfinite(values)
        return replace(self, name=f"({self.name}{symbol}{other})", values=values, observed_valid=valid,
                       filled=filled, raw=np.where(computed, values, np.nan), raw_filled=filled & computed)

    def __add__(self, other):
        return self._combine(other, np.add, "+")

    def __sub__(self, other):
        return self._combine(other, np.subtract, "-")

    def __mul__(self, other):
        return self._combine(other, np.multiply, "*")

    def __truediv__(self, other):
        return self._combine(other, np.divide, "/")

    __radd__ = __add__
    __rmul__ = __mul__


def _same_frame(series: Sequence[AlignedSeries]) -> None:
    """Refuse position-wise math across different axes or decision rows (never silently by position)."""
    first = series[0]
    for s in series[1:]:
        if s.axis.label != first.axis.label or not np.array_equal(s.axis.ids, first.axis.ids):
            raise Refusal(Reason.INVALID_INPUT, {"anchor_mismatch": [first.axis.label, s.axis.label]})
        if s.dates != first.dates:
            raise Refusal(Reason.INVALID_INPUT, {"dates_mismatch": [first.name, s.name]})


def _fill_for(spec, fields: tuple[str, ...]) -> tuple[list[float | None], str]:
    """Per-field fill values from None | number | {field: None | number}."""
    if spec is None or isinstance(spec, (int, float)) and not isinstance(spec, bool):
        values = [None if spec is None else float(spec)] * len(fields)
    elif isinstance(spec, dict):
        unknown = sorted(set(spec) - set(fields))
        if unknown:
            raise Refusal(Reason.INVALID_INPUT, {"fill_fields_unknown": unknown})
        values = [None if spec.get(f) is None else float(spec[f]) for f in fields]
    else:
        raise Refusal(Reason.INVALID_INPUT, {"fill": repr(spec), "allowed": "None, a number or {field: value}"})
    label = ",".join("keep_nan" if v is None else ("zero" if v == 0 else f"constant={v!r}") for v in values)
    return values, label


def align(*series: AlignedSeries, coverage: str = "intersection", fill_value=None, fill_values=None,
          base: int | None = None, anchor_mask: np.ndarray | None = None,
          sample: str | None = None) -> tuple[AlignedSeries, ...]:
    """Output coverage over N series, then per-source / per-field fill; key matching is not redone.

    intersection/union: AND/OR of key coverage; left/right: first/last input (base=k required for N > 2);
    anchor: the context's declared anchor universe. Fill writes only inside the coverage; the
    observed / structural masks are kept so a filled cell never becomes an observation.
    """
    if not series:
        raise Refusal(Reason.INVALID_INPUT, {"align": "no series"})
    _same_frame(series)
    if coverage not in COVERAGES:
        raise Refusal(Reason.INVALID_INPUT, {"coverage": coverage, "allowed": list(COVERAGES)})
    if coverage in ("intersection", "union"):
        domain = series[0].key_coverage.copy()
        combine = np.logical_and if coverage == "intersection" else np.logical_or
        for s in series[1:]:
            combine(domain, s.key_coverage, out=domain)
    elif coverage in ("left", "right"):
        if len(series) > 2 and base is None:
            raise Refusal(Reason.INVALID_INPUT, {"coverage": coverage, "rule": "N > 2 inputs need an explicit base"})
        k = base if base is not None else (0 if coverage == "left" else len(series) - 1)
        domain = series[k].key_coverage.copy()
    else:
        if anchor_mask is None:
            raise Refusal(Reason.INVALID_INPUT, {"coverage": "anchor", "rule": "the alpha declares no anchor"})
        domain = np.asarray(anchor_mask, dtype=bool)
    if fill_values is not None and fill_value is not None:
        raise Refusal(Reason.INVALID_INPUT, {"fill": "give fill_value or fill_values, not both"})
    specs = list(fill_values) if fill_values is not None else [fill_value] * len(series)
    if len(specs) != len(series):
        raise Refusal(Reason.INVALID_INPUT, {"fill_values": len(specs), "series": len(series)})
    outside = np.nonzero(~domain)
    out = []
    for s, spec in zip(series, specs):
        per_field, label = _fill_for(spec, s.fields)
        raw = s.base
        shared_read = s.raw is s.values and s.raw_filled is None and not raw.flags.writeable
        if shared_read and spec == 0:
            filled = ~s.observed_valid
            values = np.where(filled, float(spec), raw)
        elif shared_read and coverage == "union" and spec is None:
            values, filled = raw, s.filled
        else:
            values = raw.copy(order="C")
            filled = np.zeros(values.shape, dtype=bool)
            if s.raw_filled is not None:
                np.isfinite(values, out=filled)
                filled &= s.raw_filled
            for j, v in enumerate(per_field):
                if v is not None:
                    target = np.isnan(values[..., j])
                    values[..., j][target] = v
                    filled[..., j] |= target
        if outside[0].size and values is not raw:
            values[outside] = np.nan
            filled[outside] = False
        out.append(replace(s, values=values, filled=filled, domain=domain.copy(), fill=label, raw=raw,
                           sample_policy=sample or s.sample_policy))
    if sample is not None and sample not in SAMPLE_POLICIES:
        raise Refusal(Reason.INVALID_INPUT, {"sample_policy": sample, "allowed": list(SAMPLE_POLICIES)})
    return tuple(out)


def _broadcast_xs_mask(mask, shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast a boolean mask onto [N], [N, C], or [W, N, C] values."""
    m = np.asarray(mask, dtype=bool)
    if m.shape == shape:
        return m
    if len(shape) == 2 and m.shape == (shape[0],):
        return m[:, None]
    if len(shape) == 3:
        if m.shape == (shape[0], shape[1]):
            return m[:, :, None]
        if m.shape == (shape[1],):
            return m[None, :, None]
        if m.shape == (shape[1], shape[2]):
            return m[None, :, :]
    raise Refusal(Reason.INVALID_INPUT, {"mask_shape": list(m.shape), "values_shape": list(shape)})


def _xs_prepare(series_or_arr, mask) -> tuple[np.ndarray, np.ndarray, int, AlignedSeries | None]:
    """Normalize input and cross-sectional valid mask for xs_* helpers."""
    if isinstance(series_or_arr, AlignedSeries):
        arr = series_or_arr.values
        valid = series_or_arr.effective_valid
        if mask is not None:
            valid = valid & _broadcast_xs_mask(mask, arr.shape)
        return arr, valid, 1, series_or_arr
    try:
        arr = np.asarray(series_or_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"xs": str(exc)}) from exc
    if arr.ndim not in (1, 2, 3):
        raise Refusal(Reason.INVALID_INPUT, {"values_shape": list(arr.shape),
                                             "rule": "expected 1D [N], 2D [N, C], or 3D [W, N, C]"})
    valid = np.isfinite(arr)
    if mask is not None:
        valid = valid & _broadcast_xs_mask(mask, arr.shape)
    return arr, valid, (0 if arr.ndim <= 2 else 1), None


def _rank_1d(vec: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Average-tie cross-sectional rank normalized to [0, 1] over valid finite cells."""
    out = np.full(vec.shape[0], np.nan, dtype=np.float64)
    idx = np.flatnonzero(valid)
    k = idx.size
    if k == 0:
        return out
    if k == 1:
        out[idx[0]] = 0.5
        return out
    v = vec[idx]
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    diff = np.empty(k, dtype=bool)
    diff[0] = True
    diff[1:] = sv[1:] != sv[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = k
    avg = 0.5 * (starts + ends - 1)
    ranks = np.empty(k, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    out[idx] = ranks / (k - 1)
    return out


def xs_demean(series_or_arr: AlignedSeries | np.ndarray, mask: np.ndarray | None = None):
    """Cross-sectional demean strictly over domain/effective_valid finite cells."""
    arr, valid, xs_axis, series = _xs_prepare(series_or_arr, mask)
    safe = np.where(valid, arr, 0.0)
    cnt = valid.sum(axis=xs_axis, keepdims=True)
    mean = np.divide(safe.sum(axis=xs_axis, keepdims=True), cnt,
                     out=np.full(cnt.shape, np.nan, dtype=np.float64), where=cnt > 0)
    out = np.where(valid, arr - mean, np.nan)
    return series.with_values(out) if series is not None else out


def xs_zscore(series_or_arr: AlignedSeries | np.ndarray, mask: np.ndarray | None = None):
    """Cross-sectional z-score strictly over domain/effective_valid finite cells (NaN if std == 0)."""
    arr, valid, xs_axis, series = _xs_prepare(series_or_arr, mask)
    safe = np.where(valid, arr, 0.0)
    cnt = valid.sum(axis=xs_axis, keepdims=True)
    mean = np.divide(safe.sum(axis=xs_axis, keepdims=True), cnt,
                     out=np.full(cnt.shape, np.nan, dtype=np.float64), where=cnt > 0)
    diff = np.where(valid, arr - mean, 0.0)
    var = np.divide((diff * diff).sum(axis=xs_axis, keepdims=True), cnt,
                    out=np.full(cnt.shape, np.nan, dtype=np.float64), where=cnt > 0)
    sd = np.sqrt(var)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    np.divide(diff, sd, out=out, where=valid & (sd > 0.0))
    return series.with_values(out) if series is not None else out


def xs_rank(series_or_arr: AlignedSeries | np.ndarray, mask: np.ndarray | None = None):
    """Cross-sectional average-tie rank in [0, 1] strictly over domain/effective_valid finite cells."""
    arr, valid, _, series = _xs_prepare(series_or_arr, mask)
    if arr.ndim == 1:
        out = _rank_1d(arr, valid)
    elif arr.ndim == 2:
        out = np.empty(arr.shape, dtype=np.float64)
        for c in range(arr.shape[1]):
            out[:, c] = _rank_1d(arr[:, c], valid[:, c])
    else:
        out = np.empty(arr.shape, dtype=np.float64)
        for t in range(arr.shape[0]):
            for c in range(arr.shape[2]):
                out[t, :, c] = _rank_1d(arr[t, :, c], valid[t, :, c])
    return series.with_values(out) if series is not None else out
