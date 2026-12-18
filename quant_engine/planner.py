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
from .records import (SPARSE_EVENT, AlphaSpec, DayPlan, Reason, Refusal, SourceNeed, SourceSpec, Status,
                      TrainingNeed)
from .temporal import Calendar


class Dag:
    """Output groups in topological order (L1 -> L2 -> L3); parents by name."""

    def __init__(self, alphas: tuple[AlphaSpec, ...]):
        self.alphas = {a.name: a for a in alphas}
        if len(self.alphas) != len(alphas):
            raise Refusal(Reason.INVALID_INPUT, {"dag": "duplicate alpha names"})
        rank = {"L1": 1, "L2": 2, "L3": 3}
        for a in alphas:
            if a.level == "L1" and (a.parents or a.alpha_offset != 1 or not a.sources):
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "rule": "L1 reads raw sources with alpha_offset=1"})
            if a.level != "L1" and (a.sources or a.alpha_offset != 0 or not a.parents):
                raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "rule": "L2/L3 read same-use_day parents, no offset"})
            for p in a.parents:
                if p not in self.alphas or rank[self.alphas[p].level] != rank[a.level] - 1:
                    raise Refusal(Reason.INVALID_INPUT, {"alpha": a.name, "bad_parent": p})
        self.order = tuple(sorted(self.alphas, key=lambda n: (rank[self.alphas[n].level], n)))

    def __getitem__(self, name: str) -> AlphaSpec:
        return self.alphas[name]


class Planner:
    """Memoised resolver for one frozen snapshot.

    `verify` maps a FRESH plan to its effective plan once input content is
    checked (QUARANTINED, or a PARENT_DEGRADED fallback); the Engine supplies it.
    """

    def __init__(self, catalog: Catalog, calendar: Calendar, dag: Dag, *, max_fallback_depth: int | None = None,
                 verify: Callable[[DayPlan], DayPlan] | None = None, watch: Stopwatch | None = None):
        self.catalog, self.calendar, self.dag = catalog, calendar, dag
        self.watch = watch or Stopwatch()
        self.max_fallback_depth = max_fallback_depth
        self.verify = verify
        self._memo: dict[tuple[str, date], DayPlan] = {}

    def _source_need(self, spec: SourceSpec, data_day: date, cutoff) -> SourceNeed:
        try:
            latest = self.calendar.prev_td(data_day, spec.di_shift_back_days)
        except Refusal:
            return SourceNeed(spec, (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE)
        if spec.grain == SPARSE_EVENT:
            try:   # an as-of window of lookback_sessions rows must lie inside the calendar
                self.calendar.prev_td(latest, spec.lookback_sessions)
            except Refusal:
                return SourceNeed(spec, (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE)
            chosen, reason = self.catalog.asof_events(spec.dataset, latest, cutoff)
            return SourceNeed(spec, tuple(r.file_day for r in chosen), chosen, reason is None, reason)
        try:
            days = tuple(self.calendar.prev_td(latest, k) for k in range(spec.lookback_sessions, -1, -1))
        except Refusal:
            return SourceNeed(spec, (), (), False, Reason.HISTORY_WINDOW_INCOMPLETE)
        chosen = []
        for d in days:
            ref, reason = self.catalog.resolve(spec.dataset, d, cutoff)
            if ref is None:
                why = reason if d == latest else Reason.HISTORY_WINDOW_INCOMPLETE
                return SourceNeed(spec, days, tuple(chosen), False, why)
            chosen.append(ref)
        return SourceNeed(spec, days, tuple(chosen), True, None)

    def resolve(self, name: str, di: date) -> DayPlan:
        key = (name, di)
        if key not in self._memo:
            with self.watch.section("plan"):
                plan = self._resolve(name, di)
            if self.verify is not None:
                plan = replace(self.verify(plan) if plan.status == Status.FRESH else plan, effective=True)
            self._memo[key] = plan
        return self._memo[key]

    def _resolve(self, name: str, di: date) -> DayPlan:
        alpha = self.dag[name]
        cutoff = self.calendar.cutoff(di)
        parents = tuple(self.resolve(p, di) for p in alpha.parents)
        reason = None
        needs: tuple[SourceNeed, ...] = ()
        if alpha.level == "L1":
            try:
                data_day = self.calendar.prev_td(di, alpha.alpha_offset)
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
        return self.fallback(alpha, di, data_day, cutoff, needs, parents, reason)

    def fallback(self, alpha, di, data_day, cutoff, needs, parents, reason) -> DayPlan:
        """Whole output group falls back to the previous legal committed day."""
        try:
            prev_day = self.calendar.prev_td(di, 1)
        except Refusal:
            prev_day = None
        if prev_day is not None:
            self._warm_chain(alpha.name, prev_day)
        prev = self.resolve(alpha.name, prev_day) if prev_day is not None else None
        if prev is None or prev.status not in (Status.FRESH, Status.FALLBACK):
            return self._plan(alpha, di, None, Status.UNAVAILABLE, data_day, cutoff, needs, parents, 0, reason)
        depth = prev.fallback_depth + 1
        if self.max_fallback_depth is not None and depth > self.max_fallback_depth:
            return self._plan(alpha, di, None, Status.UNAVAILABLE, data_day, cutoff, needs, parents, depth, reason)
        return self._plan(alpha, di, prev.resolved_di, Status.FALLBACK, data_day, cutoff, needs, parents, depth, reason)

    def _warm_chain(self, name: str, day: date) -> None:
        """Resolve unmemoised predecessors oldest-first so long fallback chains never recurse deeply."""
        pending = []
        d = day
        while (name, d) not in self._memo:
            pending.append(d)
            try:
                d = self.calendar.prev_td(d, 1)
            except Refusal:
                break
        for d in reversed(pending[1:]):
            self.resolve(name, d)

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
