"""Execute day plans: PIT load -> aligned block -> operator -> validate and commit.

FRESH runs the kernel; FALLBACK carries the resolved day's FRESH output
(read when committed, otherwise rebuilt with that day's own cutoff);
UNAVAILABLE and QUARANTINED commit a receipt with no rows.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from .access.context import DEFAULT_RAW_BUDGET_MB, DataAccess
from .access.family import FamilyRegistry
from .alignment import gather, gather_map, sorted_unique_ids
from .catalog import Catalog
from .planner import Dag, Planner
from .records import (RESERVED_OUTPUT_COLUMNS, SPARSE_EVENT, AlignedBlock, AlphaSpec, DayPlan, Operator,
                      OperatorResult, Reason, Receipt, Refusal, RegionSpec, Status, semantic_version)
from .storage import OutputStore, StagedOutput, read_partition
from .temporal import Calendar
from .utils import fallback_logging
from .utils.columns import physical_frame, projected_columns
from .utils.config import resolve_region
from .utils.dictionary import describe
from .utils.specs import semantic_params, spec_ref
from .utils.validation import check_finite

GATE_DEPTH_UNSET = "max_fallback_depth_unset"
QUARANTINE_REASONS = frozenset({Reason.INVALID_INPUT})
RUNTIME_FALLBACK_REASONS = frozenset({Reason.PARENT_DEGRADED, Reason.MODEL_NOT_READY})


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
    if plan.needs:
        for need in plan.needs:
            name, cols = need.spec.dataset, need.spec.columns
            columns[name] = cols
            frames = []
            for ref in need.chosen:
                frame, late = read_partition(catalog, ref, cols, plan.cutoff, purpose=need.spec.purpose)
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
    if alpha.parents:
        for parent in alpha.parents:
            frame = parent_frames[parent]
            cols = tuple(c for c in frame.columns if c not in ("use_day", "instrument_id"))
            columns[parent] = cols
            raw[parent] = [(frame["instrument_id"].to_numpy(), _frame_values(frame, cols))]
        anchor = alpha.anchor or alpha.parents[0]
    else:
        anchor = alpha.anchor or next(n.spec.dataset for n in plan.needs if n.spec.grain != SPARSE_EVENT)
    anchors = (anchor,) if isinstance(anchor, str) else tuple(anchor)
    ids = sorted_unique_ids(raw[anchors[0]][-1][0], label=anchors[0])
    for extra in anchors[1:]:  # union axis: each source is still refused on duplicates
        ids = np.union1d(ids, sorted_unique_ids(raw[extra][-1][0], label=extra))
    arrays, present = {}, {}
    for name, days in raw.items():
        stack, mask = [], []
        for src_ids, values in days:
            check_finite(values, name, columns[name])
            gmap = gather_map(ids, src_ids, label=name)
            stack.append(gather(values, gmap))
            mask.append(gmap >= 0)
        arrays[name] = np.stack(stack)       # float64 [W, N, C]
        present[name] = np.stack(mask)       # bool [W, N]
    return AlignedBlock(plan.requested_di, ids, arrays, columns, present, plan,
                        {"late_rows_dropped": dropped})


def _alpha_binding(alpha: AlphaSpec, dag: Dag, bindings: dict, max_depth: int | None,
                   region_spec: RegionSpec | None = None) -> dict:
    """Capture configuration and transitive operator versions, excluding runtime handles."""
    meta = alpha.operator.context
    params = semantic_params(dict(alpha.params))
    if hasattr(params.get("book"), "model_for"):
        params.pop("book")  # The series policy is explicit. The book only reads pins.
    if alpha.operator.name == "barra_residual":
        params.pop("path", None)
    sources = [asdict(src) for src in alpha.sources]
    for source in sources:
        if source["purpose"] == "read":
            del source["purpose"]  # Keep existing receipt bindings stable.
    spec = {"level": alpha.level, "offset": alpha.alpha_offset, "outputs": alpha.outputs,
            "sources": sources, "parents": alpha.parents,
            "anchor": alpha.anchor, "params": params, "max_fallback_depth": max_depth}
    if alpha.decomp_mode:
        spec["decomp_mode"] = alpha.decomp_mode
    if region_spec:
        spec.update(region_spec.trace, timezone=region_spec.timezone, calendar=region_spec.calendar,
                    cutoff_time=region_spec.cutoff_time, symbol_master=region_spec.symbol_master)
        if alpha.barra:
            spec["barra"] = asdict(alpha.barra)
    if meta is not None:
        spec["context"] = {"reads": [asdict(r) for r in meta.reads], "anchor": meta.anchor,
                           "sample_policy": meta.sample_policy, "params": semantic_params(meta.params)}
        schema = {c.name: {"dtype": c.dtype, "nullable": c.nullable}
                  for c in meta.columns if c.dtype != "float64" or not c.nullable}
        if schema:
            spec["output_schema"] = schema
    try:
        binding = json.loads(json.dumps(spec, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"alpha": alpha.name, "binding": str(exc)}) from exc
    if alpha.parents:
        binding["dependencies"] = {
            p: {"version": dag[p].operator_version, "binding": bindings[p]}
            for p in alpha.parents
        }
    return binding


def alpha_bindings(dag: Dag, max_depth: int | None, region_spec: RegionSpec | None) -> dict[str, dict]:
    """Build the same immutable contracts for a read-only plan and a running engine."""
    bindings = {}
    for name in dag.order:
        bindings[name] = _alpha_binding(dag[name], dag, bindings, max_depth, region_spec)
    return bindings


def _source_versions(plan: DayPlan) -> list[str]:
    """Raw inputs of the computed origin, even if its parents were only materialized in memory."""
    return [v for parent in plan.parents for v in _source_versions(parent)] + plan.source_snapshots()


def run_operator(block: AlignedBlock, operator: Operator, params: Mapping[str, Any],
                 outputs: Sequence[str] | None = None) -> OperatorResult:
    """Run one kernel on one block and check its output contract."""
    ids, values, *extra = operator.fn(block, dict(params))
    provenance = dict(extra[0]) if extra else {}
    raw_ids = np.asarray(ids, dtype=np.int64)
    if raw_ids.ndim != 1:
        raise Refusal(Reason.INVALID_INPUT, {"operator": operator.name, "ids_shape": list(raw_ids.shape)})
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != raw_ids.size:
        raise Refusal(Reason.INVALID_INPUT, {"operator": operator.name, "shape": list(values.shape)})
    sorted_ids = sorted_unique_ids(raw_ids, label=f"{operator.name}:output")
    order = None
    if not np.array_equal(sorted_ids, raw_ids):
        order = np.argsort(raw_ids, kind="stable")
        values = values[order]
    marks = provenance.get("marks")
    if marks is not None:
        checked = {}
        for k, m in marks.items():
            arr = np.asarray(m, dtype=bool)
            if arr.shape != (raw_ids.size,):
                raise Refusal(Reason.INVALID_INPUT, {"operator": operator.name, "mark": k, "shape": list(arr.shape)})
            checked[k] = arr[order] if order is not None else arr
        provenance["marks"] = checked
    col_names = outputs if outputs is not None else getattr(operator.context, "outputs", None)
    check_finite(values, f"{operator.name}:output", columns=col_names)
    return OperatorResult(sorted_ids, values, (), Status.FRESH, provenance)


def output_frame(use_day: date, ids: np.ndarray, values: np.ndarray, outputs: tuple[str, ...],
                 marks: dict | None = None) -> pl.DataFrame:
    """LongTable rows: use_day, instrument_id, one float64 column per output (+ ctx mask columns, bool)."""
    reserved = sorted(set(outputs) & RESERVED_OUTPUT_COLUMNS)
    if reserved:
        raise Refusal(Reason.INVALID_INPUT, {"outputs": list(outputs), "reserved": reserved})
    if len(set(outputs)) != len(outputs):
        raise Refusal(Reason.INVALID_INPUT, {"outputs": list(outputs), "duplicate": True})
    if values.shape[1] != len(outputs):
        raise Refusal(Reason.INVALID_INPUT, {"outputs": list(outputs), "width": values.shape[1]})
    if marks:
        mark_clash = sorted(set(marks) & (RESERVED_OUTPUT_COLUMNS | set(outputs)))
        if mark_clash:
            raise Refusal(Reason.INVALID_INPUT, {"marks": sorted(marks), "reserved_or_output": mark_clash})
    extra = {name: pl.Series(np.asarray(m, dtype=bool), dtype=pl.Boolean) for name, m in (marks or {}).items()}
    return pl.DataFrame({"use_day": pl.Series([use_day.isoformat()] * ids.size, dtype=pl.String),
                         "instrument_id": pl.Series(ids, dtype=pl.Int64),
                         **{o: pl.Series(values[:, j], dtype=pl.Float64) for j, o in enumerate(outputs)}, **extra})


def draft_receipt(plan: DayPlan, alpha: AlphaSpec, *, status: Status, source_plan: DayPlan | None,
                  release_gate: list[str], diagnostics: dict | None = None,
                  region_spec: RegionSpec | None = None) -> Receipt:
    """Provenance of one output group/day; sources are those of the day actually computed."""
    src = source_plan or plan
    model = region_spec.barra if region_spec else alpha.barra
    return Receipt(
        output_group=alpha.name, use_day=plan.requested_di.isoformat(), requested_di=plan.requested_di.isoformat(),
        resolved_di=plan.resolved_di.isoformat() if plan.resolved_di and status in (Status.FRESH, Status.FALLBACK) else None,
        origin_data_day=src.data_day.isoformat() if source_plan and src.data_day else None,
        status=status, fallback_depth=plan.fallback_depth,
        fallback_reason=plan.fallback_reason.value if plan.fallback_reason else None,
        source_file_days=src.source_file_days() if source_plan else {},
        source_snapshots=src.source_snapshots() if source_plan else [],
        cutoff=plan.cutoff.isoformat(), parents=[f"{p.alpha}:{p.requested_di.isoformat()}:{p.status.value}" for p in plan.parents],
        operator_version=alpha.operator_version, model_ref=None, path=None, decomp_mode=alpha.decomp_mode,
        spec_ref=spec_ref(alpha.alpha_id),
        row_count=0, commit_seq=0, snapshot=plan.snapshot, release_gate=list(release_gate),
        diagnostics=diagnostics or {}, region=alpha.region, model_id=model.model_id if model else None,
        factor_count=model.factor_count if model else None)


def partition_blocks(days: Sequence[date], block_days: int | None = None) -> list[tuple[date, ...]]:
    """Group sessions into calendar-month blocks (default) or fixed-size blocks of `block_days` sessions."""
    seq = tuple(days)
    if not seq:
        return []
    if block_days is not None:
        if block_days < 1:
            raise ValueError(f"block_days must be >= 1, got {block_days}")
        return [seq[i:i + block_days] for i in range(0, len(seq), block_days)]
    blocks: list[list[date]] = []
    prev_ym: tuple[int, int] | None = None
    for d in seq:
        ym = (d.year, d.month)
        if ym != prev_ym:
            blocks.append([d])
            prev_ym = ym
        else:
            blocks[-1].append(d)
    return [tuple(b) for b in blocks]


def validate_and_commit(frame: pl.DataFrame | None, draft: Receipt, store: OutputStore) -> Receipt:
    """Stage, verify and publish one output group/day through the single writer."""
    return store.commit(_stage_output(store, draft, frame))


def _stage_output(store: OutputStore, draft: Receipt, frame: pl.DataFrame | None,
                  trigger: dict | None = None, *, fast: bool = False) -> StagedOutput:
    if draft.status in (Status.FRESH, Status.FALLBACK) and frame is None:
        raise Refusal(Reason.INVALID_INPUT, {"commit": draft.key, "rows": "missing"})
    if draft.status not in (Status.FRESH, Status.FALLBACK) and frame is not None:
        raise Refusal(Reason.INVALID_INPUT, {"commit": draft.key, "rows": "not allowed for status"})
    staged = store.stage_fast(draft, frame) if fast else store.stage(draft, frame)
    return replace(staged, fallback_trigger=trigger) if trigger else staged


class Engine:
    """One frozen snapshot, one DAG, one output store; the only path to commit outputs.

    The planner's effective status of a FRESH day comes from its committed receipt
    or, if none, from computing it once (cached until committed); so quarantine
    and runtime parent degradation steer every fallback chain the same way in
    full, incremental, restart and shuffled runs.
    """

    def __init__(self, catalog: Catalog, calendar: Calendar, dag: Dag, store: OutputStore, *,
                 max_fallback_depth: int | None = None, access=None, region: str = "DEFAULT",
                 region_spec: RegionSpec | None = None, raw_budget_mb: float = DEFAULT_RAW_BUDGET_MB):
        self.region_spec = resolve_region(region, region_spec)
        self.region = self.region_spec.region if self.region_spec else "DEFAULT"
        if self.region_spec and not isinstance(catalog.registry, FamilyRegistry):
            raise Refusal(Reason.INVALID_INPUT, {"region": self.region, "registry": "requires a FamilyRegistry"})
        if access is not None and (self.region_spec or access.region_spec):
            if (access.region_spec != self.region_spec or access.catalog is not catalog
                    or access.calendar.sessions != calendar.sessions):
                raise Refusal(Reason.INVALID_INPUT, {"region": self.region, "access": "market or catalog mismatch"})
        for alpha in dag.alphas.values():
            if alpha.region != self.region:
                raise Refusal(Reason.INVALID_INPUT, {"engine_region": self.region, "alpha": alpha.name,
                                                     "alpha_region": alpha.region})
            if alpha.barra:
                matches = alpha.barra == self.region_spec.barra if self.region_spec else alpha.barra.model_id == "DEFAULT"
                if not matches:
                    raise Refusal(Reason.INVALID_INPUT, {"region": self.region, "barra": "model binding mismatch"})
            for source in alpha.sources:
                if isinstance(catalog.registry, FamilyRegistry):
                    catalog.registry.require_region(source.dataset, self.region)
                if access is not None and access.registry is not catalog.registry:
                    access.registry.require_region(source.dataset, self.region)
        store.require_region(self.region)
        calendar = calendar.for_region(self.region_spec)
        self.catalog, self.calendar, self.dag, self.store = catalog, calendar, dag, store
        self.access = access  # quant_engine.access.DataAccess; built on first ctx operator if None
        self.raw_budget_mb = raw_budget_mb
        self.watch = catalog.watch       # one exclusive-time ledger for catalog, planner, store and data access
        store.watch = self.watch
        self.planner = Planner(catalog, calendar, dag, max_fallback_depth=max_fallback_depth, verify=self._verify,
                               committed=self._settled, watch=self.watch)
        self.release_gate = [GATE_DEPTH_UNSET] if max_fallback_depth is None else []
        self.kernel_runs: list[tuple[str, str]] = []  # (alpha, day) per kernel execution
        self.stage_ms: list[dict] = []  # per kernel run / commit: wall ms of load, kernel, commit
        self._frames: dict[tuple[str, date], pl.DataFrame] = {}
        self._day_frames: dict[tuple[str, date], pl.DataFrame] = {}
        self._block_frames: dict[tuple[str, date], pl.DataFrame] = {}
        self._checked_receipts: set[tuple[str, int]] = set()
        self._model_refs: dict[tuple[str, date], str | None] = {}  # operator provenance (L2 model id)
        self._compute_diag: dict[tuple[str, date], dict[str, Any]] = {}  # compute diagnostics (e.g. inf_sanitized)
        self._evidence: dict[tuple[str, date], dict] = {}
        self._manifest_planner = Planner(catalog, calendar, dag, watch=self.watch)
        self._bindings = alpha_bindings(dag, max_fallback_depth, self.region_spec)
        self._descriptions: dict[str, dict] = {}
        self._described: set[str] = set()
        registry = access.registry if access is not None else catalog.registry
        for name in dag.order:
            alpha = dag[name]
            source_types = set()
            if isinstance(registry, FamilyRegistry):
                for source in alpha.sources:
                    tag = registry[source.dataset].data_source_type
                    if tag:
                        source_types.add(tag)
            descriptions = {k: v for p in alpha.parents for k, v in self._descriptions[p].items()}
            descriptions[alpha.alpha_id] = describe(alpha, source_types)
            self._descriptions[name] = descriptions

    def _output_binding(self, origin: DayPlan) -> dict:
        binding = self._bindings[origin.alpha]
        if origin.parents:
            return {**binding, "origin_inputs": _source_versions(origin)}
        return binding

    def _receipt(self, name: str, di: date) -> Receipt | None:
        return self.store.receipt(name, di.isoformat(), self.catalog.snapshot, decomp_mode=self.dag[name].decomp_mode)

    def _check_receipt(self, name: str, di: date, receipt: Receipt) -> None:
        """Verify a committed receipt matches this DAG's operator version, binding and parent receipts."""
        cache_key = (receipt.key, receipt.commit_seq)
        if cache_key in self._checked_receipts:
            return
        alpha = self.dag[name]
        if self.region_spec:
            self.region_spec.check_receipt(receipt)
        version = alpha.operator_version
        if semantic_version(receipt.operator_version) != version or receipt.alpha_id != alpha.alpha_id:
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "committed": receipt.operator_version,
                                                    "requested": version})
        if receipt.cutoff != self.calendar.cutoff(di).isoformat():
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "cutoff"})
        expected = self._bindings[name]
        if receipt.spec_ref and self.store.specs.resolve(receipt) != expected:
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "binding_mismatch"})
        if receipt.resolved_di is not None:
            origin = self._manifest_planner.resolve_one(name, date.fromisoformat(receipt.resolved_di))
            if (origin.status != Status.FRESH or origin.source_snapshots() != receipt.source_snapshots
                    or origin.source_file_days() != receipt.source_file_days):
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "source_snapshots"})
            expected = self._output_binding(origin)
        if receipt.diagnostics.get("binding") != expected:
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "binding_mismatch"})
        for p in alpha.parents:
            p_rec = self._receipt(p, di)
            if p_rec is not None:
                self._check_receipt(p, di, p_rec)
                expected_parent = f"{p}:{di.isoformat()}:{p_rec.status.value}"
                if expected_parent not in receipt.parents:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "parent": p,
                                                            "committed_parents": receipt.parents,
                                                            "actual_parent": expected_parent})
        if receipt.resolved_di is not None and receipt.model_ref is not None:
            params = dict(alpha.params)
            book = params.get("book")
            series = params.get("series")
            if book is not None and series is not None and hasattr(book, "model_for"):
                model = book.model_for(series, date.fromisoformat(receipt.resolved_di))
                if model.model_id != receipt.model_ref:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "committed_model": receipt.model_ref,
                                                            "resolved_model": model.model_id})
        if name not in self._described:
            self.store.refresh_dictionary(self._descriptions[name])
            self._described.add(name)
        self._checked_receipts.add(cache_key)

    def _settled(self, plan: DayPlan) -> DayPlan | None:
        """Stop prefix walk at a verified committed FALLBACK or UNAVAILABLE predecessor receipt."""
        receipt = self._receipt(plan.alpha, plan.requested_di)
        if receipt is None:
            return None
        self._check_receipt(plan.alpha, plan.requested_di, receipt)
        expected_reason = plan.fallback_reason.value if plan.fallback_reason else None
        if receipt.status in (Status.FALLBACK, Status.UNAVAILABLE) and receipt.fallback_reason == expected_reason:
            origin = date.fromisoformat(receipt.resolved_di) if receipt.resolved_di else None
            return replace(plan, status=receipt.status, resolved_di=origin, fallback_depth=receipt.fallback_depth)
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "plan": plan.status.value})

    def _quarantined(self, plan: DayPlan, evidence: dict) -> DayPlan:
        self._evidence[(plan.alpha, plan.requested_di)] = evidence
        return replace(plan, status=Status.QUARANTINED, resolved_di=None, fallback_reason=Reason.INVALID_INPUT)

    def _degraded(self, plan: DayPlan, reason: Reason) -> DayPlan:
        """Signal Planner.resolve to link this runtime-degraded day iteratively to its predecessor."""
        return replace(plan, status=Status.FALLBACK, resolved_di=None, fallback_reason=reason)

    def _verify(self, plan: DayPlan) -> DayPlan:
        """Effective plan of a FRESH-by-manifest day: FRESH, QUARANTINED or a runtime-degraded fallback."""
        receipt = self._receipt(plan.alpha, plan.requested_di)
        if receipt is not None:
            self._check_receipt(plan.alpha, plan.requested_di, receipt)
            if receipt.status == Status.FRESH:
                return plan
            if receipt.status == Status.QUARANTINED:
                return self._quarantined(plan, receipt.diagnostics)
            if receipt.fallback_reason in RUNTIME_FALLBACK_REASONS:
                origin = date.fromisoformat(receipt.resolved_di) if receipt.resolved_di else None
                return replace(plan, status=receipt.status, resolved_di=origin, fallback_depth=receipt.fallback_depth,
                               fallback_reason=Reason(receipt.fallback_reason))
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
        meta = alpha.operator.context
        for p in alpha.parents:
            fields = meta.parent_fields(p) if meta is not None else None
            frame = self._load_parent_frame(p, plan.requested_di, fields)
            if frame is None:
                raise Refusal(Reason.PARENT_DEGRADED, {"parent": p, "day": plan.requested_di.isoformat()})
            parents[p] = frame
        t0 = time.perf_counter()
        with self.watch.section("align"):
            if meta is not None:
                block = self.data_access().context(plan, alpha, parents)
            else:
                block = load_aligned_day(plan, alpha, self.catalog, parents)
        t1 = time.perf_counter()
        with self.watch.section("kernel"):
            result = run_operator(block, alpha.operator, dict(alpha.params), outputs=alpha.outputs)
        marks = result.diagnostics.pop("marks", None)   # ctx.emit: fill / absence marks committed with the values
        t2 = time.perf_counter()
        self.kernel_runs.append((alpha.name, plan.requested_di.isoformat()))
        self._model_refs[(alpha.name, plan.requested_di)] = result.diagnostics.get("model_ref")
        if "inf_sanitized" in result.diagnostics:
            self._compute_diag[(alpha.name, plan.requested_di)] = {
                "inf_sanitized": result.diagnostics["inf_sanitized"],
                "inf_sanitized_total": result.diagnostics["inf_sanitized_total"],
            }
        else:
            self._compute_diag.pop((alpha.name, plan.requested_di), None)
        self.stage_ms.append({"alpha": alpha.name, "day": plan.requested_di.isoformat(), "stage": "compute",
                              "load_ms": (t1 - t0) * 1e3, "kernel_ms": (t2 - t1) * 1e3})
        segments = result.diagnostics.pop("segments", None)   # ctx.emit_segments: multi-value rows (LTQE-5)
        with self.watch.section("frame"):
            if segments is not None:
                frame = segments.to_frame(plan.requested_di)
            else:
                frame = output_frame(plan.requested_di, result.ids, result.values, alpha.outputs, marks)
            return physical_frame(frame, self._bindings[alpha.name])

    def data_access(self):
        """Shared read path of this engine (one run / shard / worker): rings live and die with it."""
        if self.access is None:
            self.access = DataAccess(self.catalog, self.calendar, region_spec=self.region_spec,
                                     raw_budget_mb=self.raw_budget_mb)
        return self.access

    def prepare_day(self, di: date) -> None:
        """LT-003 global request: every ctx L1 group of DI shares one fused scan and one axis (speed only)."""
        groups = [a for a in self.dag.alphas.values() if a.level == "L1" and a.operator.context is not None]
        if not groups:
            return
        with self.watch.section("prepare"):
            plans = [self._manifest_planner.resolve_one(a.name, di) for a in groups]
            self.data_access().share_day_axis(di, plans, metas=[a.operator.context for a in groups])

    def prepare_block(self, days: Sequence[date], names: Sequence[str] | None = None) -> int:
        """Batch-preload raw partitions for all ctx L1 groups over a block of days via Polars scan_parquet."""
        wanted = set(names) if names is not None else None
        groups = [a for a in self.dag.alphas.values()
                  if a.level == "L1" and a.operator.context is not None and (wanted is None or a.name in wanted)]
        if not groups or not days:
            return 0
        with self.watch.section("prepare"):
            plans = [self._manifest_planner.resolve_one(a.name, di) for di in days for a in groups]
            return self.data_access().preload_plans(plans, tolerant=True)

    def release_day(self, di: date) -> None:
        """Drop per-day cached frames and shared day axis once the use_day completes."""
        for k in [k for k in self._day_frames if k[1] == di]:
            del self._day_frames[k]
        for k in [k for k in self._compute_diag if k[1] == di]:
            del self._compute_diag[k]
        if self.access is not None:
            self.access.release_day(di)

    def release_block(self) -> None:
        """Drop in-block and per-day cached frames after the block commits."""
        self._block_frames.clear()
        self._day_frames.clear()
        self._compute_diag.clear()

    def materialize(self, name: str, day: date) -> pl.DataFrame | None:
        """FRESH output of (name, day): committed copy or the cached computation; None if not FRESH."""
        return self._load_parent_frame(name, day, None)

    def _load_parent_frame(self, name: str, day: date, fields: tuple[str, ...] | None) -> pl.DataFrame | None:
        """Project the same fields from a cached frame or the committed same-use-day partition."""
        if self.planner.resolve(name, day).status != Status.FRESH:
            return None
        for cache in (self._frames, self._day_frames, self._block_frames):
            frame = cache.get((name, day))
            if frame is not None:
                if fields is None:
                    return frame
                return frame.select(pl.selectors.by_name(projected_columns(frame.schema, fields)))
        return self.store.read(self._receipt(name, day), columns=fields)

    def _prepare_output(self, name: str, di: date, *, keep_day_frame: bool = False,
                        keep_block_frame: bool = False) -> tuple[Receipt, pl.DataFrame | None, dict | None]:
        """Decide, compute or carry one output group at DI and return the draft, frame and audit context."""
        alpha = self.dag[name]
        plan = self.planner.resolve(name, di)
        if plan.status == Status.FALLBACK:
            return self._carry_output(plan)
        if plan.status == Status.FRESH:
            frame = self._frames.pop((name, di), None)
            frame = self.compute(plan) if frame is None else frame
            if keep_day_frame:
                self._day_frames[(name, di)] = frame
            if keep_block_frame:
                self._block_frames[(name, di)] = frame
            diag = {"binding": self._output_binding(plan), **self._compute_diag.pop((name, di), {})}
            draft = draft_receipt(plan, alpha, status=Status.FRESH, source_plan=plan, release_gate=self.release_gate,
                                  diagnostics=diag, region_spec=self.region_spec)
            draft = replace(draft, model_ref=self._model_refs.get((name, di)))
            return draft, frame, None
        if plan.status == Status.QUARANTINED:
            diag = {**self._evidence.get((name, di), {}), "binding": self._bindings[name]}
            draft = draft_receipt(plan, alpha, status=Status.QUARANTINED, source_plan=plan,
                                  release_gate=self.release_gate, diagnostics=diag, region_spec=self.region_spec)
            return draft, None, None
        diag = {**self._predecessor_note(name, di), "binding": self._bindings[name]}
        draft = draft_receipt(plan, alpha, status=Status.UNAVAILABLE, source_plan=None, release_gate=self.release_gate,
                              diagnostics=diag, region_spec=self.region_spec)
        return draft, None, None

    def stage_group(self, name: str, di: date, *, fast: bool = True,
                    keep_block_frame: bool = False) -> tuple[Receipt | None, StagedOutput | None]:
        """Return (existing_receipt, None) if already committed, else (None, staged_output) ready for commit_batch."""
        done = self._receipt(name, di)
        if done is not None:
            self._check_receipt(name, di, done)
            fallback_logging.reused(self.store.root, done)
            return done, None
        draft, frame, trigger = self._prepare_output(name, di, keep_day_frame=True,
                                                     keep_block_frame=keep_block_frame)
        return None, self._stage(draft, frame, trigger, fast=fast)

    def _stage(self, draft: Receipt, frame: pl.DataFrame | None, trigger: dict | None, *, fast=False) -> StagedOutput:
        staged = _stage_output(self.store, draft, frame, trigger, fast=fast)
        origin = None
        if draft.parents and draft.resolved_di:
            origin = self.planner.resolve(draft.output_group, date.fromisoformat(draft.resolved_di))
        return replace(staged, origin=origin, descriptions=self._descriptions[draft.output_group])

    def carry(self, plan: DayPlan) -> Receipt:
        """Copy the resolved day's FRESH rows under the requested use_day."""
        return self.store.commit(self._stage(*self._carry_output(plan)))

    def _carry_output(self, plan: DayPlan) -> tuple[Receipt, pl.DataFrame, dict]:
        alpha = self.dag[plan.alpha]
        target = self.planner.resolve(alpha.name, plan.resolved_di)
        frame = self.materialize(alpha.name, plan.resolved_di)
        if frame is None:
            raise Refusal(Reason.FALLBACK_TARGET_NOT_FRESH, {"plan": plan.alpha, "target": str(plan.resolved_di)})
        frame = frame.with_columns(pl.lit(plan.requested_di.isoformat()).alias("use_day"))
        draft = draft_receipt(plan, alpha, status=Status.FALLBACK, source_plan=target, release_gate=self.release_gate,
                              diagnostics={"binding": self._output_binding(target)}, region_spec=self.region_spec)
        draft = replace(draft, model_ref=self.model_ref(alpha.name, plan.resolved_di))
        return draft, frame, fallback_logging.trigger(plan)

    def model_ref(self, name: str, day: date) -> str | None:
        """Model id that produced the FRESH output of (name, day), if its operator declared one."""
        receipt = self._receipt(name, day)
        return receipt.model_ref if receipt is not None else self._model_refs.get((name, day))

    def run(self, name: str, di: date) -> Receipt:
        """Decide, execute and commit one output group at DI (idempotent; exact binding and dependencies only)."""
        done = self._receipt(name, di)
        if done is not None:
            self._check_receipt(name, di, done)
            fallback_logging.reused(self.store.root, done)
            return done
        draft, frame, trigger = self._prepare_output(name, di)
        t0 = time.perf_counter()
        receipt = self.store.commit(self._stage(draft, frame, trigger))
        if draft.status == Status.FRESH:
            self.stage_ms.append({"alpha": name, "day": di.isoformat(), "stage": "commit",
                                  "commit_ms": (time.perf_counter() - t0) * 1e3})
        return receipt

    def _predecessor_note(self, name: str, di: date) -> dict:
        """Why no carry was possible: the previous day's effective status."""
        try:
            prev = self.planner.resolve(name, self.calendar.prev_td(di, 1))
        except Refusal as exc:
            if exc.reason != Reason.OUTSIDE_CALENDAR:
                raise
            return {"predecessor": None, "note": Reason.NO_LEGAL_PREDECESSOR.value}
        note = Reason.FALLBACK_TARGET_NOT_FRESH.value if prev.status == Status.QUARANTINED else \
            Reason.NO_LEGAL_PREDECESSOR.value
        return {"predecessor": f"{name}:{prev.requested_di.isoformat()}:{prev.status.value}", "note": note}


@fallback_logging.operation()
def run_use_day(engine: Engine, di: date) -> dict[str, Receipt]:
    """All output groups of one use_day in topological order L1 -> L2 -> L3 (one shared scan + atomic commit_batch)."""
    engine.prepare_day(di)
    out: dict[str, Receipt] = {}
    staged_names: list[str] = []
    staged_items: list[StagedOutput] = []
    try:
        for name in engine.dag.order:
            existing, staged = engine.stage_group(name, di, fast=True)
            if existing is not None:
                out[name] = existing
            elif staged is not None:
                staged_names.append(name)
                staged_items.append(staged)
        if staged_items:
            committed = engine.store.commit_batch(staged_items)
            for name, rec in zip(staged_names, committed):
                out[name] = rec
    finally:
        engine.release_day(di)
    return out
