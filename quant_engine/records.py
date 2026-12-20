"""Frozen records shared by every layer: specs, plans, blocks, results, receipts.

Layer 0: imports nothing from quant_engine. Status and provenance live here,
never inside the value columns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Callable, Literal

import numpy as np


class Status(StrEnum):
    FRESH = "FRESH"
    FALLBACK = "FALLBACK"
    UNAVAILABLE = "UNAVAILABLE"
    QUARANTINED = "QUARANTINED"
    EXCLUDED = "EXCLUDED"


class Reason(StrEnum):
    MISSING_PARTITION = "missing_partition"
    NOT_COMMITTED = "not_committed"
    NOT_AVAILABLE_AT_CUTOFF = "not_available_at_cutoff"
    CORRUPT_PARTITION = "corrupt_partition"
    HISTORY_WINDOW_INCOMPLETE = "history_window_incomplete"
    PARENT_DEGRADED = "parent_degraded"
    NO_LEGAL_PREDECESSOR = "no_legal_predecessor"
    FALLBACK_TARGET_NOT_FRESH = "fallback_target_not_fresh"
    INVALID_INPUT = "invalid_input"
    OUTSIDE_CALENDAR = "outside_calendar"
    LABEL_NOT_MATURE = "label_not_mature"
    FEATURE_DEGRADED = "feature_degraded"
    CONTENT_CONFLICT = "content_conflict"
    MODEL_NOT_READY = "model_not_ready"


class Refusal(Exception):
    """Fail-closed business refusal; carries a reason and readable evidence."""

    def __init__(self, reason: Reason, evidence: dict[str, Any] | None = None):
        self.reason = Reason(reason)
        self.evidence = dict(evidence or {})
        super().__init__(f"{self.reason.value}: {self.evidence}")


FULL_SNAPSHOT = "full_snapshot"
SPARSE_EVENT = "sparse_event"
TRAINING_ONLY = "sample_day_training_only"
MULTI_VALUE = "multi_value"   # 0..N records per (day, instrument); planned like a daily window (LTQE-5)
RESERVED_OUTPUT_COLUMNS = frozenset({"use_day", "instrument_id", "segment_pos"})
DECOMP_MODES = ("finite", "nonzero", "padding")


def receipt_key(kind: str, group: str, use_day: str, snapshot: str,
                region: str = "DEFAULT", decomp_mode: str | None = None) -> str:
    """Logical receipt key scoped by kind, region, output group, use_day, snapshot and Barra mode."""
    base = f"{kind}:{region}:{group}:{use_day}:{snapshot}"
    return f"{base}:{decomp_mode}" if decomp_mode else base


@dataclass(frozen=True)
class BarraRegionSpec:
    """Ordered exposures and risk families for one regional Barra model."""
    model_id: str
    factor_count: int
    factors: tuple[str, ...]
    exposure_family: str
    weight_family: str
    basis_family: str
    decomp_mode: str = "finite"
    bundle_mask: str = "per_column"


@dataclass(frozen=True)
class RegionSpec:
    """One market clock, instrument universe and Barra model."""
    region: str
    timezone: str
    barra: BarraRegionSpec
    calendar: str = "calendar.json"
    cutoff_time: str = "08:30:00"
    symbol_master: str = "symbol_master.json"

    @property
    def trace(self) -> dict:
        return {"region": self.region, "model_id": self.barra.model_id, "factor_count": self.barra.factor_count}

    def check_receipt(self, receipt: Receipt) -> None:
        if any(getattr(receipt, key) != value for key, value in self.trace.items()):
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "region binding"})


@dataclass(frozen=True)
class SourceSpec:
    """One family read, shifted from the session before DI independently of parent reads."""
    dataset: str
    columns: tuple[str, ...]
    di_shift_back_days: int
    grain: str
    expected_update: str
    lookback_sessions: int = 0
    purpose: Literal["read", "reference_risk"] = "read"


@dataclass(frozen=True)
class Operator:
    """Kernel slot: fn(block, params) -> (ids int64 [N], values float64 [N, n_outputs][, provenance dict])."""
    name: str
    version: str
    fn: Callable[..., tuple[np.ndarray, np.ndarray]]
    context: Any = None  # AlphaMeta: fn takes an access ctx instead of an AlignedBlock (LT-003)


@dataclass(frozen=True)
class AlphaSpec:
    """One output group: all outputs decide, fall back and commit together."""
    name: str
    level: Literal["L1", "L2", "L3"]
    alpha_offset: int
    sources: tuple[SourceSpec, ...]
    parents: tuple[str, ...]
    outputs: tuple[str, ...]
    operator: Operator
    params: tuple[tuple[str, Any], ...] = ()
    anchor: str | tuple[str, ...] | None = None  # dataset(s) whose ids (union) form the axis
    region: str = "DEFAULT"
    barra: BarraRegionSpec | None = None
    decomp_mode: str | None = None

    @property
    def spec_rev(self) -> str:
        return f"{self.operator.version}:{self.decomp_mode}" if self.decomp_mode else self.operator.version


@dataclass(frozen=True)
class PartitionRef:
    """One manifest line (one dataset, one file_day, one revision)."""
    dataset: str
    file_day: date
    revision_id: str
    status: str
    path: str | None
    available_time: datetime
    row_count: int | None
    snapshot_id: str


@dataclass(frozen=True)
class SourceNeed:
    """Resolved need of one source: physical file days and the chosen versions."""
    spec: SourceSpec
    file_days: tuple[date, ...]
    chosen: tuple[PartitionRef, ...]
    ready: bool
    reason: Reason | None


@dataclass(frozen=True)
class DayPlan:
    """Pure decision for one output group at one requested DI."""
    requested_di: date
    resolved_di: date | None
    status: Status
    alpha: str
    level: str
    data_day: date | None
    cutoff: datetime
    needs: tuple[SourceNeed, ...]
    parents: tuple[DayPlan, ...]
    fallback_depth: int
    fallback_reason: Reason | None
    snapshot: str
    effective: bool = False  # True once input content confirmed the status (Engine planner)

    def source_file_days(self) -> dict[str, list[str]]:
        return {n.spec.dataset: [d.isoformat() for d in n.file_days] for n in self.needs}

    def source_snapshots(self) -> list[str]:
        return [r.snapshot_id for n in self.needs for r in n.chosen]

    def source_windows(self) -> dict[str, dict[str, Any]]:
        """Compact {first, last, count, rev} summary per raw source (replaces flat per-day arrays)."""
        out: dict[str, dict[str, Any]] = {}
        for n in self.needs:
            if n.spec.dataset in out and len(n.chosen) <= out[n.spec.dataset]["count"]:
                continue
            days = [d.isoformat() for d in n.file_days]
            revs = {r.file_day.isoformat(): r.revision_id for r in n.chosen}
            uniq = list(dict.fromkeys(revs.values()))
            if not revs:
                rev: Any = None
            elif len(uniq) == 1:
                rev = uniq[0]
            else:
                mode = max(uniq, key=lambda v: sum(1 for x in revs.values() if x == v))
                rev = {"default": mode, "overrides": {d: r for d, r in revs.items() if r != mode}}
            out[n.spec.dataset] = {"first": days[0] if days else None, "last": days[-1] if days else None,
                                   "count": len(n.chosen), "rev": rev}
        return out


@dataclass(frozen=True)
class AlignedBlock:
    """Dense day block on one sorted anchor axis; NaN = absent, never zero."""
    use_day: date
    ids: np.ndarray                        # int64 [N], sorted, unique
    arrays: dict[str, np.ndarray]          # source -> float64 [W, N, C], W = window sessions
    columns: dict[str, tuple[str, ...]]    # source -> column names (C axis)
    present: dict[str, np.ndarray]         # source -> bool [W, N], row existed in source
    plan: DayPlan
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OperatorResult:
    ids: np.ndarray        # int64 [N]
    values: np.ndarray     # float64 [N, n_outputs]
    outputs: tuple[str, ...]
    status: Status
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Receipt:
    """Committed provenance for one output group and use_day (LT-002 §3)."""
    output_group: str
    use_day: str
    requested_di: str
    resolved_di: str | None
    origin_data_day: str | None
    status: Status
    fallback_depth: int
    fallback_reason: str | None
    source_file_days: dict[str, Any]
    source_snapshots: list[str]
    cutoff: str
    parents: list[str]
    operator_version: str
    model_ref: str | None
    path: str | None
    row_count: int
    commit_seq: int
    snapshot: str
    release_gate: list[str]
    kind: str = "alpha"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    region: str = "DEFAULT"
    model_id: str | None = None
    factor_count: int | None = None
    decomp_mode: str | None = None
    spec_rev: str | None = None

    @property
    def key(self) -> str:
        return receipt_key(self.kind, self.output_group, self.use_day, self.snapshot,
                           self.region, self.decomp_mode)


@dataclass(frozen=True)
class TrainingNeed:
    """Training-only inputs of one sample_data_day as seen at a fit cutoff."""
    sample_data_day: date
    feature_use_day: date
    fit_cutoff: datetime
    label: PartitionRef | None
    weight: PartitionRef | None
    status: Status            # FRESH (usable) or EXCLUDED
    reason: Reason | None

    @property
    def contribution_key(self) -> str:
        """Readable identity of the daily contribution: day + input revisions."""
        lab = self.label.revision_id if self.label else "none"
        wgt = self.weight.revision_id if self.weight else "none"
        return f"{self.sample_data_day.isoformat()}:label={lab}:weight={wgt}"

    @property
    def cutoff_key(self) -> str:
        """A partial selection is only reusable at this exact cutoff on the frozen revisions."""
        return f"{self.contribution_key}@known<={self.fit_cutoff.isoformat()}"
