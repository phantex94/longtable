"""Day plans: FRESH / FALLBACK / UNAVAILABLE decided before any numeric work.

A plan depends only on calendar, manifest, cutoff and input content (never on
execution order or on what is already committed), so full, incremental,
restart and shuffled runs decide identically.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Callable

from .catalog import Catalog
from .profiling import Stopwatch
from .records import (RESERVED_OUTPUT_COLUMNS, SPARSE_EVENT, TRAINING_ONLY, AlphaSpec, DayPlan, Reason, Refusal,
                      SourceNeed, SourceSpec, Status, TrainingNeed)
from .temporal import Calendar


def validate_sources(alpha: AlphaSpec) -> None:
    """Check family permissions for engine runs and standalone interactive contexts."""
    meta_region = getattr(alpha.operator.context, "region", alpha.region)
    if meta_region != alpha.region:
        raise Refusal(Reason.INVALID_INPUT, {"alpha": alpha.name, "region": alpha.region, "meta_region": meta_region})
    for source in alpha.sources:
        if alpha.level == "L1" and source.purpose == "read":
            continue
        if (alpha.level != "L2" or source.purpose != "reference_risk" or source.grain == TRAINING_ONLY
                or source.dataset in alpha.parents):
            raise Refusal(Reason.INVALID_INPUT, {"alpha": alpha.name, "invalid_source": source.dataset,
                                                 "purpose": source.purpose})


class Dag:
    """Output groups in topological order (L1 -> L2 -> L3); parents by name."""

    def __init__(self, alphas: tuple[AlphaSpec, ...]):
        self.alphas = {a.name: a for a in alphas}
        if len(self.alphas) != len(alphas):
            raise Refusal(Reason.INVALID_INPUT, {"dag": "duplicate alpha names"})
        rank = {"L1": 1, "L2": 2, "L3": 3}
        for a in alphas:
            reserved = sorted(set(a.outputs) & RESERVED_OUTPUT_COLUMNS)
            if reserved:
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "reserved_outputs": reserved})
            if len(set(a.outputs)) != len(a.outputs):
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "duplicate_outputs": list(a.outputs)})
            if a.level == "L1" and (a.parents or a.alpha_offset != 1 or not a.sources):
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "rule": "L1 reads raw sources with alpha_offset=1"})
            if a.level != "L1" and (a.alpha_offset != 0 or not a.parents):
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "rule": "L2/L3 read same-use_day parents, no offset"})
            validate_sources(a)
            for p in a.parents:
                if p not in self.alphas or rank[self.alphas[p].level] != rank[a.level] - 1:
                    raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "bad_parent": p})
                if self.alphas[p].region != a.region:
                    raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "region": a.region, "parent": p,
                                                         "parent_region": self.alphas[p].region})
                meta = a.operator.context
                if meta is not None:
                    missing = set(meta.parent_fields(p)) - set(self.alphas[p].outputs)
                    if missing:
                        raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "parent": p,
                                                             "missing_columns": sorted(missing)})
        self.order = tuple(sorted(self.alphas, key=lambda n: (rank[self.alphas[n].level], n)))

    def __getitem__(self, name: str) -> AlphaSpec:
        return self.alphas[name]


class Planner:
    """Memoised resolver for one frozen snapshot.

    `verify` maps a FRESH plan to its effective plan once input content is
    checked (QUARANTINED, or a PARENT_DEGRADED fallback); the Engine supplies it.
    """

    def __init__(self, catalog: Catalog, calendar: Calendar, dag: Dag, *, max_fallback_depth: int | None = None,
                 verify: Callable[[DayPlan], DayPlan] | None = None,
                 committed: Callable[[DayPlan], DayPlan | None] | None = None, watch: Stopwatch | None = None):
        self.catalog, self.calendar, self.dag = catalog, calendar, dag
        self.watch = watch or Stopwatch()
        self.max_fallback_depth = max_fallback_depth
        self.verify = verify
        self.committed = committed
        self._memo: dict[tuple[str, date], DayPlan] = {}
        self._need_memo: dict[tuple, tuple[tuple[date, ...], tuple, bool, Reason | None]] = {}
        self._need_version: int = getattr(catalog, "manifest_version", 0)

    def _source_need(self, spec: SourceSpec, data_day: date, cutoff) -> SourceNeed:
        ver = getattr(self.catalog, "manifest_version", 0)
        if ver != self._need_version:
            self._need_memo.clear()
            self._need_version = ver
        nkey = (spec.dataset, spec.di_shift_back_days, spec.grain, spec.lookback_sessions, data_day, cutoff)
        cached = self._need_memo.get(nkey)
        if cached is not None:
            return SourceNeed(spec, *cached)
        res = self._resolve_source_need(spec, data_day, cutoff)
        if len(self._need_memo) >= 8192:
            self._need_memo.clear()
        self._need_memo[nkey] = res
        return SourceNeed(spec, *res)

    def _resolve_source_need(self, spec: SourceSpec, data_day: date, cutoff):
        try:
            latest = self.calendar.prev_td(data_day, spec.di_shift_back_days)
        except Refusal:
            return (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE
        if spec.grain == SPARSE_EVENT:
            try:   # an as-of window of lookback_sessions rows must lie inside the calendar
                self.calendar.prev_td(latest, spec.lookback_sessions)
            except Refusal:
                return (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE
            chosen, reason = self.catalog.asof_events(spec.dataset, latest, cutoff)
            return tuple(r.file_day for r in chosen), chosen, reason is None, reason
        try:
            days = tuple(self.calendar.prev_td(latest, k) for k in range(spec.lookback_sessions, -1, -1))
        except Refusal:
            return (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE
        chosen = []
        for d in days:
            ref, reason = self.catalog.resolve(spec.dataset, d, cutoff)
            if ref is None:
                why = reason if d == latest else Reason.HISTORY_WINDOW_INCOMPLETE
                return days, tuple(chosen), False, why
            chosen.append(ref)
        return days, tuple(chosen), True, None

    def resolve_one(self, name: str, di: date) -> DayPlan:
        """Single-day manifest plan without walking predecessors (used by preflight and origin checks)."""
        with self.watch.section("plan"):
            return self._resolve_one(name, di)

    def resolve(self, name: str, di: date) -> DayPlan:
        """Walk back only to a settled plan or verified predecessor receipt, then link pending days oldest first."""
        pending: list[DayPlan] = []
        day = di
        while (name, day) not in self._memo:
            with self.watch.section("plan"):
                plan = self._resolve_one(name, day)
            if self.verify is not None:
                if plan.status == Status.FRESH:
                    plan = self.verify(plan)
                elif self.committed is not None:
                    settled = self.committed(plan)
                    if settled is not None:
                        plan = settled
                plan = replace(plan, effective=True)
            if plan.status != Status.FALLBACK or plan.resolved_di is not None:
                self._memo[name, day] = plan
                break
            pending.append(plan)
            try:
                day = self.calendar.prev_td(day, 1)
            except Refusal:
                break
        prev = self._memo.get((name, day))
        for plan in reversed(pending):
            depth = 0
            origin = None
            if prev is not None and prev.status in (Status.FRESH, Status.FALLBACK):
                depth = prev.fallback_depth + 1
                if self.max_fallback_depth is None or depth <= self.max_fallback_depth:
                    origin = prev.resolved_di
            prev = replace(plan, status=Status.FALLBACK if origin else Status.UNAVAILABLE,
                           resolved_di=origin, fallback_depth=depth)
            self._memo[name, plan.requested_di] = prev
        return self._memo[name, di]

    def _resolve_one(self, name: str, di: date) -> DayPlan:
        alpha = self.dag[name]
        parents = tuple(self.resolve(p, di) for p in alpha.parents)
        return self.plan_inputs(alpha, di, parents)

    def plan_inputs(self, alpha: AlphaSpec, di: date, parents: tuple[DayPlan, ...]) -> DayPlan:
        """Resolve the direct family reads alongside already resolved parent outputs."""
        cutoff = self.calendar.cutoff(di)
        reason = None
        needs: tuple[SourceNeed, ...] = ()
        if alpha.sources:
            try:
                data_day = self.calendar.prev_td(di, 1)
            except Refusal:
                return self._plan(alpha, di, None, Status.UNAVAILABLE, None, cutoff, (), parents, 0,
                                  Reason.OUTSIDE_CALENDAR)
            needs = tuple(self._source_need(s, data_day, cutoff) for s in alpha.sources)
            reason = next((n.reason for n in needs if not n.ready), None)
        else:
            data_day = parents[0].data_day
        if any(p.status != Status.FRESH for p in parents):
            reason = Reason.PARENT_DEGRADED
        if reason is None:
            return self._plan(alpha, di, di, Status.FRESH, data_day, cutoff, needs, parents, 0, None)
        return self._plan(alpha, di, None, Status.FALLBACK, data_day, cutoff, needs, parents, 0, reason)

    def _plan(self, alpha, di, resolved, status, data_day, cutoff, needs, parents, depth, reason) -> DayPlan:
        return DayPlan(requested_di=di, resolved_di=resolved, status=status, alpha=alpha.name,
                       level=alpha.level, data_day=data_day, cutoff=cutoff, needs=needs, parents=parents,
                       fallback_depth=depth, fallback_reason=reason, snapshot=self.catalog.snapshot)


def resolve_day(di: date, alpha: AlphaSpec, catalog: Catalog, calendar: Calendar, *,
                dag: Dag | None = None, max_fallback_depth: int | None = None) -> DayPlan:
    """Manifest-level plan of one output group at DI; use Engine.planner for effective (content-checked) plans."""
    return Planner(catalog, calendar, dag or Dag((alpha,)), max_fallback_depth=max_fallback_depth).resolve(alpha.name, di)


def resolve_window(planner: Planner, name: str, start: date, end: date) -> tuple[DayPlan, ...]:
    """Plans of every session in [start, end], resolved in date order (block-level preflight)."""
    return tuple(planner.resolve(name, d) for d in planner.calendar.sessions_between(start, end))


def resolve_training_day(sample_day: date, label_dataset: str, weight_dataset: str, catalog: Catalog,
                         calendar: Calendar, fit_cutoff, *, feature_plans: tuple[DayPlan, ...]) -> TrainingNeed:
    """Training-only label/weight of one sample_data_day, as known at fit_cutoff.

    The features of sample day t are the effective plans of every required L1
    at use_day next_td(t); any non-FRESH one makes the day EXCLUDED, never re-used.
    """
    if not feature_plans or not all(p.effective for p in feature_plans):
        raise Refusal(Reason.INVALID_INPUT, {"training": "effective feature_plans from Engine.planner required"})
    feature_day = calendar.next_td(sample_day, 1)
    label, label_reason = catalog.resolve(label_dataset, sample_day, fit_cutoff)
    weight, weight_reason = catalog.resolve(weight_dataset, sample_day, fit_cutoff)
    status, reason = Status.FRESH, None
    if label is None:
        immature = label_reason == Reason.NOT_AVAILABLE_AT_CUTOFF
        status, reason = Status.EXCLUDED, Reason.LABEL_NOT_MATURE if immature else label_reason
    elif weight is None:
        status, reason = Status.EXCLUDED, weight_reason
    for plan in feature_plans:
        if plan.requested_di != feature_day or plan.level != "L1":
            raise Refusal(Reason.INVALID_INPUT, {"feature_plan": f"{plan.alpha}:{plan.requested_di.isoformat()}",
                                                 "expected_use_day": feature_day.isoformat()})
    if status == Status.FRESH and any(p.status != Status.FRESH for p in feature_plans):
        status, reason = Status.EXCLUDED, Reason.FEATURE_DEGRADED
    return TrainingNeed(sample_day, feature_day, fit_cutoff, label, weight, status, reason)
