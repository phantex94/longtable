"""Execute day plans: PIT load -> aligned block -> operator -> validate and commit.

FRESH runs the kernel; FALLBACK carries the resolved day's FRESH output
(read when committed, otherwise rebuilt with that day's own cutoff);
UNAVAILABLE and QUARANTINED commit a receipt with no rows.
"""
from __future__ import annotations

import time
from dataclasses import replace
from datetime import date
from typing import Any, Mapping

import numpy as np
import polars as pl

from .alignment import gather, gather_map, sorted_unique_ids
from .catalog import Catalog
from .planner import Dag, Planner
from .records import (SPARSE_EVENT, AlignedBlock, AlphaSpec, DayPlan, Operator, OperatorResult, Reason, Receipt,
                      Refusal, Status)
from .storage import OutputStore, read_partition
from .temporal import Calendar

GATE_DEPTH_UNSET = "max_fallback_depth_unset"
QUARANTINE_REASONS = frozenset({Reason.INVALID_INPUT})
RUNTIME_FALLBACK_REASONS = frozenset({Reason.PARENT_DEGRADED, Reason.MODEL_NOT_READY})


def _check_finite(values: np.ndarray, label: str) -> None:
    if np.isinf(values).any():
        raise Refusal(Reason.INVALID_INPUT, {"source": label, "inf_values": int(np.isinf(values).sum())})


def _frame_values(frame: pl.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    if not columns:
        return np.zeros((frame.height, 0))
    return frame.select([pl.col(c).cast(pl.Float64) for c in columns]).to_numpy()


def load_aligned_day(plan: DayPlan, alpha: AlphaSpec, catalog: Catalog,
                     parent_frames: Mapping[str, pl.DataFrame] | None = None) -> AlignedBlock:
    """Read each needed partition once (projected, row-level PIT) and align on the anchor ids."""
    if plan.status != Status.FRESH:
        raise Refusal(Reason.INVALID_INPUT, {"load": "only FRESH plans are loaded", "status": plan.status})
    raw: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    columns: dict[str, tuple[str, ...]] = {}
    dropped: dict[str, int] = {}
    if alpha.level == "L1":
        for need in plan.needs:
            name, cols = need.spec.dataset, need.spec.columns
            columns[name] = cols
            frames = []
            for ref in need.chosen:
                frame, late = read_partition(catalog, ref, cols, plan.cutoff)
                dropped[ref.snapshot_id] = late
                frames.append(frame)
            if need.spec.grain == SPARSE_EVENT:
                events = [f for f in frames if f.height]
                for f in events:
                    sorted_unique_ids(f["instrument_id"].to_numpy(), label=name)
                merged = (pl.concat(events).unique("instrument_id", keep="last", maintain_order=True)
                          if events else pl.DataFrame(schema={"instrument_id": pl.Int64, **{c: pl.Float64 for c in cols}}))
                frames = [merged]
            raw[name] = [(f["instrument_id"].to_numpy(), _frame_values(f, cols)) for f in frames]
        anchor = alpha.anchor or next(n.spec.dataset for n in plan.needs if n.spec.grain != SPARSE_EVENT)
    else:
        for parent in alpha.parents:
            frame = parent_frames[parent]
            cols = tuple(c for c in frame.columns if c not in ("use_day", "instrument_id"))
            columns[parent] = cols
            raw[parent] = [(frame["instrument_id"].to_numpy(), _frame_values(frame, cols))]
        anchor = alpha.anchor or alpha.parents[0]
    anchors = (anchor,) if isinstance(anchor, str) else tuple(anchor)
    ids = sorted_unique_ids(raw[anchors[0]][-1][0], label=anchors[0])
    for extra in anchors[1:]:  # union axis: each source is still refused on duplicates
        ids = np.union1d(ids, sorted_unique_ids(raw[extra][-1][0], label=extra))
    arrays, present = {}, {}
    for name, days in raw.items():
        stack, mask = [], []
        for src_ids, values in days:
            _check_finite(values, name)
            gmap = gather_map(ids, src_ids, label=name)
            stack.append(gather(values, gmap))
            mask.append(gmap >= 0)
        arrays[name] = np.stack(stack)       # float64 [W, N, C]
        present[name] = np.stack(mask)       # bool [W, N]
    return AlignedBlock(plan.requested_di, ids, arrays, columns, present, plan,
                        {"late_rows_dropped": dropped})


def run_operator(block: AlignedBlock, operator: Operator, params: Mapping[str, Any]) -> OperatorResult:
    """Run one kernel on one block and check its output contract."""
    ids, values, *extra = operator.fn(block, dict(params))
    provenance = dict(extra[0]) if extra else {}
    ids = sorted_unique_ids(ids, label=f"{operator.name}:output")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != ids.size:
        raise Refusal(Reason.INVALID_INPUT, {"operator": operator.name, "shape": list(values.shape)})
    _check_finite(values, f"{operator.name}:output")
    return OperatorResult(ids, values, (), Status.FRESH, provenance)


def output_frame(use_day: date, ids: np.ndarray, values: np.ndarray, outputs: tuple[str, ...],
                 marks: dict | None = None) -> pl.DataFrame:
    """LongTable rows: use_day, instrument_id, one float64 column per output (+ ctx mask columns, bool)."""
    if values.shape[1] != len(outputs):
        raise Refusal(Reason.INVALID_INPUT, {"outputs": list(outputs), "width": values.shape[1]})
    extra = {name: pl.Series(np.asarray(m, dtype=bool), dtype=pl.Boolean) for name, m in (marks or {}).items()}
    return pl.DataFrame({"use_day": [use_day.isoformat()] * ids.size,
                         "instrument_id": pl.Series(ids, dtype=pl.Int64),
                         **{o: pl.Series(values[:, j], dtype=pl.Float64) for j, o in enumerate(outputs)}, **extra})


def draft_receipt(plan: DayPlan, alpha: AlphaSpec, *, status: Status, source_plan: DayPlan | None,
                  release_gate: list[str], diagnostics: dict | None = None) -> Receipt:
    """Provenance of one output group/day; sources are those of the day actually computed."""
    src = source_plan or plan
    return Receipt(
        output_group=alpha.name, use_day=plan.requested_di.isoformat(), requested_di=plan.requested_di.isoformat(),
        resolved_di=plan.resolved_di.isoformat() if plan.resolved_di and status in (Status.FRESH, Status.FALLBACK) else None,
        origin_data_day=src.data_day.isoformat() if source_plan and src.data_day else None,
        status=status, fallback_depth=plan.fallback_depth,
        fallback_reason=plan.fallback_reason.value if plan.fallback_reason else None,
        source_file_days=src.source_file_days() if source_plan else {},
        source_snapshots=src.source_snapshots() if source_plan else [],
        cutoff=plan.cutoff.isoformat(), parents=[f"{p.alpha}:{p.requested_di.isoformat()}:{p.status.value}" for p in plan.parents],
        operator_version=f"{alpha.operator.name}@{alpha.operator.version}", model_ref=None, path=None,
        row_count=0, commit_seq=0, snapshot=plan.snapshot, release_gate=list(release_gate),
        diagnostics=diagnostics or {})


def validate_and_commit(frame: pl.DataFrame | None, draft: Receipt, store: OutputStore) -> Receipt:
    """Stage, verify and publish one output group/day through the single writer."""
    if draft.status in (Status.FRESH, Status.FALLBACK) and frame is None:
        raise Refusal(Reason.INVALID_INPUT, {"commit": draft.key, "rows": "missing"})
    if draft.status not in (Status.FRESH, Status.FALLBACK) and frame is not None:
        raise Refusal(Reason.INVALID_INPUT, {"commit": draft.key, "rows": "not allowed for status"})
    return store.commit(store.stage(draft, frame))


class Engine:
    """One frozen snapshot, one DAG, one output store; the only path to commit outputs.

    The planner's effective status of a FRESH day comes from its committed receipt
    or, if none, from computing it once (cached until committed); so quarantine
    and runtime parent degradation steer every fallback chain the same way in
    full, incremental, restart and shuffled runs.
    """

    def __init__(self, catalog: Catalog, calendar: Calendar, dag: Dag, store: OutputStore, *,
                 max_fallback_depth: int | None = None, access=None):
        self.catalog, self.calendar, self.dag, self.store = catalog, calendar, dag, store
        self.access = access  # quant_engine.access.DataAccess; built on first ctx operator if None
        self.watch = catalog.watch       # one exclusive-time ledger for catalog, planner, store and data access
        store.watch = self.watch
        self.planner = Planner(catalog, calendar, dag, max_fallback_depth=max_fallback_depth, verify=self._verify,
                               watch=self.watch)
        self.release_gate = [GATE_DEPTH_UNSET] if max_fallback_depth is None else []
        self.kernel_runs: list[tuple[str, str]] = []  # (alpha, day) per kernel execution
        self.stage_ms: list[dict] = []  # per kernel run / commit: wall ms of load, kernel, commit
        self._frames: dict[tuple[str, date], pl.DataFrame] = {}
        self._model_refs: dict[tuple[str, date], str | None] = {}  # operator provenance (L2 model id)
        self._evidence: dict[tuple[str, date], dict] = {}

    def _quarantined(self, plan: DayPlan, evidence: dict) -> DayPlan:
        self._evidence[(plan.alpha, plan.requested_di)] = evidence
        return replace(plan, status=Status.QUARANTINED, resolved_di=None, fallback_reason=Reason.INVALID_INPUT)

    def _degraded(self, plan: DayPlan, reason: Reason) -> DayPlan:
        return self.planner.fallback(self.dag[plan.alpha], plan.requested_di, plan.data_day, plan.cutoff,
                                     plan.needs, plan.parents, reason)

    def _verify(self, plan: DayPlan) -> DayPlan:
        """Effective plan of a FRESH-by-manifest day: FRESH, QUARANTINED or a PARENT_DEGRADED fallback."""
        receipt = self.store.receipt(plan.alpha, plan.requested_di.isoformat(), self.catalog.snapshot)
        if receipt is not None:
            if receipt.status == Status.FRESH:
                return plan
            if receipt.status == Status.QUARANTINED:
                return self._quarantined(plan, receipt.diagnostics)
            if receipt.fallback_reason in RUNTIME_FALLBACK_REASONS:
                return self._degraded(plan, Reason(receipt.fallback_reason))
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "plan": plan.status.value})
        try:
            self._frames[(plan.alpha, plan.requested_di)] = self.compute(plan)
        except Refusal as refusal:
            if refusal.reason in RUNTIME_FALLBACK_REASONS:
                return self._degraded(plan, refusal.reason)
            if refusal.reason in QUARANTINE_REASONS:
                return self._quarantined(plan, {"refusal": refusal.reason.value, "evidence": refusal.evidence})
            raise
        return plan

    def compute(self, plan: DayPlan) -> pl.DataFrame:
        """Kernel output of a FRESH plan; Refusal on invalid input or a non-FRESH parent."""
        alpha = self.dag[plan.alpha]
        parents = {}
        for p in alpha.parents:
            frame = self.materialize(p, plan.requested_di)
            if frame is None:
                raise Refusal(Reason.PARENT_DEGRADED, {"parent": p, "day": plan.requested_di.isoformat()})
            parents[p] = frame
        t0 = time.perf_counter()
        with self.watch.section("align"):
            if alpha.operator.context is not None:
                block = self.data_access().context(plan, alpha, parents)
            else:
                block = load_aligned_day(plan, alpha, self.catalog, parents)
        t1 = time.perf_counter()
        with self.watch.section("kernel"):
            result = run_operator(block, alpha.operator, dict(alpha.params))
        marks = result.diagnostics.pop("marks", None)   # ctx.emit: fill / absence marks committed with the values
        t2 = time.perf_counter()
        self.kernel_runs.append((alpha.name, plan.requested_di.isoformat()))
        self._model_refs[(alpha.name, plan.requested_di)] = result.diagnostics.get("model_ref")
        self.stage_ms.append({"alpha": alpha.name, "day": plan.requested_di.isoformat(), "stage": "compute",
                              "load_ms": (t1 - t0) * 1e3, "kernel_ms": (t2 - t1) * 1e3})
        segments = result.diagnostics.pop("segments", None)   # ctx.emit_segments: multi-value rows (LTQE-5)
        with self.watch.section("frame"):
            if segments is not None:
                return segments.to_frame(plan.requested_di)
            return output_frame(plan.requested_di, result.ids, result.values, alpha.outputs, marks)

    def data_access(self):
        """Shared read path of this engine (one run / shard / worker): rings live and die with it."""
        if self.access is None:
            from .access.context import DataAccess
            self.access = DataAccess(self.catalog, self.calendar)
        return self.access

    def prepare_day(self, di: date) -> None:
        """LT-003 global request: every ctx L1 group of DI shares one fused scan and one axis (speed only)."""
        groups = [a for a in self.dag.alphas.values() if a.level == "L1" and a.operator.context is not None]
        if not groups:
            return
        if getattr(self, "_manifest_planner", None) is None:
            self._manifest_planner = Planner(self.catalog, self.calendar, self.dag, watch=self.watch)
        with self.watch.section("prepare"):
            plans = [self._manifest_planner.resolve(a.name, di) for a in groups]
            self.data_access().share_day_axis(di, plans, metas=[a.operator.context for a in groups])

    def materialize(self, name: str, day: date) -> pl.DataFrame | None:
        """FRESH output of (name, day): committed copy or the cached computation; None if not FRESH."""
        if self.planner.resolve(name, day).status != Status.FRESH:
            return None
        if (name, day) in self._frames:
            return self._frames[(name, day)]
        receipt = self.store.receipt(name, day.isoformat(), self.catalog.snapshot)
        return self.store.read(receipt)

    def carry(self, plan: DayPlan) -> Receipt:
        """Whole-group fallback: copy the resolved day's FRESH rows under the requested use_day."""
        alpha = self.dag[plan.alpha]
        target = self.planner.resolve(alpha.name, plan.resolved_di)
        frame = self.materialize(alpha.name, plan.resolved_di)
        if frame is None:
            raise Refusal(Reason.FALLBACK_TARGET_NOT_FRESH, {"plan": plan.alpha, "target": str(plan.resolved_di)})
        frame = frame.with_columns(pl.lit(plan.requested_di.isoformat()).alias("use_day"))
        draft = draft_receipt(plan, alpha, status=Status.FALLBACK, source_plan=target, release_gate=self.release_gate)
        draft = replace(draft, model_ref=self.model_ref(alpha.name, plan.resolved_di))
        return validate_and_commit(frame, draft, self.store)

    def model_ref(self, name: str, day: date) -> str | None:
        """Model id that produced the FRESH output of (name, day), if its operator declared one."""
        receipt = self.store.receipt(name, day.isoformat(), self.catalog.snapshot)
        return receipt.model_ref if receipt is not None else self._model_refs.get((name, day))

    def run(self, name: str, di: date) -> Receipt:
        """Decide, execute and commit one output group at DI (idempotent; same operator version only)."""
        alpha = self.dag[name]
        version = f"{alpha.operator.name}@{alpha.operator.version}"
        done = self.store.receipt(name, di.isoformat(), self.catalog.snapshot)
        if done is not None:
            if done.operator_version != version:
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": done.key, "committed": done.operator_version,
                                                        "requested": version})
            return done
        plan = self.planner.resolve(name, di)
        if plan.status == Status.FALLBACK:
            return self.carry(plan)
        if plan.status == Status.FRESH:
            frame = self._frames.pop((name, di), None)
            frame = self.compute(plan) if frame is None else frame
            draft = draft_receipt(plan, alpha, status=Status.FRESH, source_plan=plan, release_gate=self.release_gate)
            draft = replace(draft, model_ref=self._model_refs.get((name, di)))
            t0 = time.perf_counter()
            receipt = validate_and_commit(frame, draft, self.store)
            self.stage_ms.append({"alpha": name, "day": di.isoformat(), "stage": "commit",
                                  "commit_ms": (time.perf_counter() - t0) * 1e3})
            return receipt
        if plan.status == Status.QUARANTINED:
            draft = draft_receipt(plan, alpha, status=Status.QUARANTINED, source_plan=plan,
                                  release_gate=self.release_gate, diagnostics=self._evidence.get((name, di), {}))
            return validate_and_commit(None, draft, self.store)
        draft = draft_receipt(plan, alpha, status=Status.UNAVAILABLE, source_plan=None, release_gate=self.release_gate,
                              diagnostics=self._predecessor_note(name, di))
        return validate_and_commit(None, draft, self.store)

    def _predecessor_note(self, name: str, di: date) -> dict:
        """Why no carry was possible: the previous day's effective status."""
        try:
            prev = self.planner.resolve(name, self.calendar.prev_td(di, 1))
        except Refusal:
            return {"predecessor": None, "note": Reason.NO_LEGAL_PREDECESSOR.value}
        note = Reason.FALLBACK_TARGET_NOT_FRESH.value if prev.status == Status.QUARANTINED else \
            Reason.NO_LEGAL_PREDECESSOR.value
        return {"predecessor": f"{name}:{prev.requested_di.isoformat()}:{prev.status.value}", "note": note}


def run_use_day(engine: Engine, di: date) -> dict[str, Receipt]:
    """All output groups of one use_day in topological order L1 -> L2 -> L3 (one shared scan per DI first)."""
    engine.prepare_day(di)
    return {name: engine.run(name, di) for name in engine.dag.order}
