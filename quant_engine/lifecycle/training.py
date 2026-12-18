"""Plan training, commit attempts and serve pinned models through the Engine."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from ..access import Alpha, AlphaContext, AlphaMeta, FamilyInput, FrameInput, ReadDecl, load_registry
from ..api import (Calendar, Catalog, Dag, Engine, Operator, OutputStore, Reason, Refusal, SourceNeed,
                   Status, resolve_training_day)
from ..records import TRAINING_ONLY, AlphaSpec
from .schedule import Schedule, Series, TrainingConfig
from .serving import (BLOCKED, FIT, ArtifactKinds, CandidateStore, FitRequest, InferIsolation, ModelBook,
                      Predictor, Trainer)

OPERATOR_VERSION = "1"
USE, EXCLUDE, BLOCK = "use", "excluded", "blocking"
L3 = "l3_combo"


class FitFailure(Refusal):
    """A numerical failure blocks this attempt and is visible at inference."""


class ModelOp(Alpha):
    def __init__(self, meta, op_name):
        super().__init__(meta)
        self.op_name = op_name

    def operator(self) -> Operator:
        return Operator(self.op_name, self.meta.version, self.run, context=self.meta)


class L1Passthrough(ModelOp):
    """L1: the declared raw columns on the source's own key coverage (NaN kept)."""
    def compute(self, ctx) -> None:
        read = self.meta.reads[0]
        ctx.emit_rows(*ctx.read(read.source, fields=read.fields).rows())


class L2Infer(ModelOp):
    def __init__(self, meta, op_name, predictor):
        super().__init__(meta, op_name)
        self.infer = InferIsolation(predictor)

    def compute(self, ctx) -> None:
        params = ctx.params
        model = params["book"].model_for(params["series"], ctx.plan.requested_di)
        groups = tuple(ctx.read(r.source, fields=r.fields) for r in self.meta.reads)
        fields = tuple(field for group in groups for field in group.fields)
        aligned = ctx.align(*groups, coverage="left", base=0) if len(groups) > 1 else groups
        ids, first = aligned[0].rows()
        x = np.concatenate([first, *(group.rows()[1] for group in aligned[1:])], axis=1)
        ctx.emit_rows(ids, self.infer.predict(model, fields, x)[:, None], {"model_ref": model.model_id})


class L3Mean(ModelOp):
    def compute(self, ctx) -> None:
        series = ctx.align(*(ctx.read(r.source, fields=r.fields) for r in self.meta.reads), coverage="left",
                           base=0)
        series = series if isinstance(series, tuple) else (series,)
        ids, _ = series[0].rows()
        ctx.emit_rows(ids, np.concatenate([s.rows()[1] for s in series], axis=1).mean(axis=1)[:, None])


def _meta(name: str, level: str, outputs: tuple[str, ...], reads: tuple[ReadDecl, ...]) -> AlphaMeta:
    return AlphaMeta(name, OPERATOR_VERSION, level, outputs, reads)


@dataclass
class DayInput:
    """Readiness of one sample_data_day at one fit cutoff."""
    day: date
    state: str                  # use | excluded | blocking
    reason: str | None
    key: str | None = None
    contribution: object | None = None


def sample_state(need) -> str:
    if need.status == Status.FRESH:
        return USE
    return EXCLUDE if need.reason == Reason.FEATURE_DEGRADED else BLOCK


@dataclass(frozen=True)
class TrainingRows:
    day: date
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray

    @property
    def n_used(self):
        return len(self.y)


@dataclass
class TrainingLifecycle:
    """A model family shares a schedule, persisted candidates and an inference DAG."""
    cache_daily = False
    fixture: Path
    out: Path
    cfg: TrainingConfig
    series: tuple[Series, ...]
    use_days: tuple[date, ...] = ()
    snapshot: str | None = None
    stop_before_pin: bool = False
    timings: list[dict] = field(default_factory=list)
    extra_l1: Callable | None = None
    read_mode: str = "shared_rings"
    family: str = field(kw_only=True)
    predictor: Predictor = field(kw_only=True)

    def __post_init__(self):
        self.fixture, self.out = Path(self.fixture), Path(self.out)
        self.registry = load_registry(self.cfg.inputs.registry)
        self.calendar = Calendar.from_json(self.fixture / "calendar.json")
        if not self.use_days:
            self.use_days = self.calendar.sessions[1: self.cfg.days + 1]
        self.schedule = Schedule(self.calendar, self.cfg, self.use_days)
        src = self.cfg.inputs
        self.l1_name = f"{self.family}_l1_passthrough"
        self.feature_groups = self.cfg.feature_groups
        self.groups = tuple(g.name for g in self.feature_groups)
        names = [g.family for g in self.feature_groups]
        for name in names:
            self._check_feature_family(name)
        families = [self.registry[name] for name in (*names, src.label, src.weight)]
        self.dependencies = [[f.name, f.di_shift_back_days, f.di_index, f.ii_index, f.known_at,
                              f.instrument_mapping, f.tie_breaker, list(f.key)] for f in families]
        self.policies = {s.name: {**s.policy(self.cfg), "families": self.dependencies,
                                  "anchors": [a.isoformat() for a in self.schedule.anchors],
                                  "start": self.calendar.cutoff(self.schedule.t0).isoformat(),
                                  "l1_version": f"{self.l1_name}@{OPERATOR_VERSION}"} for s in self.series}
        self._completed: set[tuple[str, date]] = set()
        self._fit_done: dict[tuple[str, date], dict] = {}
        self._contributions: dict = {}
        self.store = OutputStore(self.out / self.family)
        self.kinds = ArtifactKinds(f"{self.family}_model", f"{self.family}_pin", f"{self.family}_fit_attempt")

    def _check_feature_family(self, name: str) -> None:
        inputs = self.cfg.inputs
        if name in (inputs.label, inputs.weight) or self.registry[name].grain == TRAINING_ONLY:
            raise Refusal(Reason.INVALID_INPUT, {"family": name, "rule": "fit-only inputs cannot supply L1 features"})

    def dag(self, book: ModelBook | None = None, extra: tuple[AlphaSpec, ...] = ()) -> Dag:
        for alpha in extra:
            for source in alpha.sources:
                self._check_feature_family(source.dataset)
        l1 = []
        reads = []
        for g in self.feature_groups:
            meta = _meta(g.name, "L1", g.fields, (ReadDecl(g.family, g.fields),))
            alpha = L1Passthrough(meta, self.l1_name)
            l1.append(alpha.spec(self.registry, (("source", g.family),)))
            reads.append(ReadDecl(g.name, g.fields, kind="alpha"))
        l2 = tuple(L2Infer(_meta(f"l2_{s.name}", "L2", ("pred",), tuple(reads)),
                           f"{self.family}_l2_infer", self.predictor).spec(
            params=(("series", s.name), ("book", book), ("policy", self.policies[s.name]))) for s in self.series)
        l3_reads = tuple(ReadDecl(a.name, ("pred",), kind="alpha") for a in l2)
        l3 = L3Mean(_meta(L3, "L3", ("final",), l3_reads), f"{self.family}_l3_mean")
        upper = (l3.spec(params=(("parents", tuple(a.name for a in l2)),)),) if l2 else ()
        return Dag((*extra, *l1, *l2, *upper))

    def engine(self, *, _catalog_lines=None, _catalog_integrity=None, _resolved_fits=None) -> Engine:
        catalog = Catalog(self.fixture, self.registry, snapshot=self.snapshot, _lines=_catalog_lines,
                          _integrity=_catalog_integrity)
        book = ModelBook(self.out / self.family, self.schedule, catalog, self.policies, self.kinds)
        if _resolved_fits is not None:
            book._resolved_fit.update(_resolved_fits)
        extra = self.extra_l1(self.registry) if self.extra_l1 else ()
        eng = Engine(catalog, self.calendar, self.dag(book, extra), OutputStore(self.out / "alpha"))
        eng.book = book
        return eng

    def _feature_plans(self, eng: Engine, feature_day: date):
        cache = getattr(eng, "_feature_plans", None)
        if cache is None:
            cache = {}
            eng._feature_plans = cache
        plans = cache.get(feature_day)
        if plans is None:
            plans = tuple(eng.planner.resolve(n, feature_day) for n in self.groups)
            cache[feature_day] = plans
        return plans

    def _training_need(self, eng: Engine, t: date, cutoff):
        cache = getattr(eng, "_training_needs", None)
        if cache is None:
            cache = {}
            eng._training_needs = cache
        ck = (t, cutoff)
        hit = cache.get(ck)
        if hit is None:
            feature_day = self.calendar.next_td(t, 1)
            plans = self._feature_plans(eng, feature_day)
            need = resolve_training_day(t, self.cfg.inputs.label, self.cfg.inputs.weight, eng.catalog, self.calendar,
                                        cutoff, feature_plans=plans)
            hit = (feature_day, need)
            cache[ck] = hit
        return hit

    def training_rows(self, eng: Engine, need, feature_day: date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X (committed L1 at next_td(t)), y and w (as known at the fit cutoff) on the label rows, through ctx."""
        src, t = self.cfg.inputs, need.sample_data_day
        inputs = [FamilyInput(self.registry[name], SourceNeed(self.registry.spec(name, (col,)), (t,), (ref,), True,
                                                              None), purpose)
                  for name, col, ref, purpose in ((src.label, "y", need.label, "train_label"),
                                                  (src.weight, "w", need.weight, "train_weight"))]
        frames = [FrameInput(name, eng.materialize(name, feature_day),
                             f"alpha:{name}:{feature_day.isoformat()}:{eng.catalog.snapshot}") for name in self.groups]
        ctx = AlphaContext(eng.data_access(), inputs, frames, need.fit_cutoff, t)
        y, w = ctx.read(src.label, fields=("y",)), ctx.read(src.weight, fields=("w",))
        if (w.values < 0).any():
            raise Refusal(Reason.INVALID_INPUT, {"negative_weight_rows": int((w.values < 0).sum())})
        features = [ctx.read(g.name, fields=g.fields) for g in self.feature_groups]
        aligned = ctx.align(y, w, *features, coverage="left", base=0,
                            fill_values=[None, None] + [src.feature_fill] * len(features), sample=src.sample_policy)
        cols = [np.where(s.effective_valid[-1], s.values[-1], np.nan)[s.domain[-1]] for s in aligned]
        return np.concatenate(cols[2:], axis=1), cols[0][:, 0], cols[1][:, 0]

    def day_input(self, eng, t, cutoff, *, compute):
        feature_day, need = self._training_need(eng, t, cutoff)
        state = sample_state(need)
        if state != USE:
            return DayInput(t, state, need.reason.value)
        out = DayInput(t, USE, None, need.cutoff_key)
        if compute:
            for name in self.groups:
                receipt = eng.run(name, feature_day)
                if receipt.status != Status.FRESH:
                    return DayInput(t, EXCLUDE, Reason.FEATURE_DEGRADED.value)
            try:
                out.contribution = TrainingRows(t, *self.training_rows(eng, need, feature_day))
            except Refusal as refusal:
                if refusal.reason == Reason.CONTENT_CONFLICT:
                    raise
                return DayInput(t, BLOCK, f"{refusal.reason.value}:{sorted(refusal.evidence)}", out.key)
        return out

    def prepare_batch(self, eng, jobs):
        return [self.day_input(eng, t, cutoff, compute=True) for t, cutoff in jobs]

    def fit(self, samples, request: FitRequest):
        raise NotImplementedError

    def attempt(self, eng: Engine, s: Series, anchor: date, x: date) -> dict:
        """One fit attempt for anchor at DI x: checkpoint -> candidate -> pin -> attempt record (commit marker)."""
        cutoff = self.calendar.cutoff(x)
        key = f"{anchor.isoformat()}@{x.isoformat()}"
        window = self.schedule.window(s.mode, anchor)
        snap = eng.catalog.snapshot
        t0 = time.perf_counter()
        if window is None:
            return self._record(eng, s, key, BLOCKED, reasons=["history_window_incomplete"], anchor=anchor, x=x)
        inputs = [self.day_input(eng, t, cutoff, compute=False) for t in window]
        blocking = [f"{d.day.isoformat()}:{d.reason}" for d in inputs if d.state == BLOCK]
        if blocking:
            return self._record(eng, s, key, BLOCKED, reasons=blocking, anchor=anchor, x=x)
        use_slots = [(i, d.day) for i, d in enumerate(inputs) if d.state == USE]
        if use_slots:
            prepared = self.prepare_batch(eng, [(day, cutoff) for _, day in use_slots])
            for (slot, _), item in zip(use_slots, prepared):
                inputs[slot] = item
        prep_ms = (time.perf_counter() - t0) * 1e3
        blocking = [f"{d.day.isoformat()}:{d.reason}" for d in inputs if d.state == BLOCK]
        if blocking:
            return self._record(eng, s, key, BLOCKED, reasons=blocking, anchor=anchor, x=x)
        used = [d.contribution for d in inputs if d.state == USE]
        if not any(c.n_used for c in used):
            return self._record(eng, s, key, BLOCKED, reasons=["empty_window"], anchor=anchor, x=x)
        excluded = [f"{d.day.isoformat()}:{d.reason}" for d in inputs if d.state == EXCLUDE]
        request = FitRequest(s, anchor, x, snap, excluded, window)
        try:
            candidate = self.fit(used, request)
        except FitFailure as failure:
            return self._record(eng, s, key, BLOCKED, reasons=[f"solve:{failure.reason.value}"],
                                anchor=anchor, x=x, solve_failure=failure.evidence)
        candidates = CandidateStore(self.store, self.kinds, snap, self.policies[s.name])
        model_id = candidates.publish(request, candidate, cutoff, self.stop_before_pin)
        self.timings.append({"series": s.name, "anchor": anchor.isoformat(), "prep_ms": prep_ms,
                             **candidate.timings, "used_days": len(used), "n_used": sum(c.n_used for c in used)})
        if self.stop_before_pin:
            return {"status": "CANDIDATE_ONLY", "model_id": model_id}
        return self._record(eng, s, key, FIT, model_id=model_id, anchor=anchor, x=x,
                            excluded=None if "checkpoint" in candidate.diagnostics else excluded)

    def _record(self, eng, s, key, status, *, anchor, x, reasons=(), model_id=None,
                solve_failure=None, excluded=None) -> dict:
        diag = {"versions": eng.book.versions(s.name, anchor, x),
                "status": status, "reasons": list(reasons), "model_id": model_id, "anchor": anchor.isoformat(),
                "attempt_day": x.isoformat(), "binding": self.policies[s.name]}
        if excluded is not None:
            diag["excluded"] = excluded
        if solve_failure is not None:
            diag["solve_failure"] = solve_failure
        self.store.put_artifact(self.kinds.attempt, s.name, key, pl.DataFrame({"status": [status]}),
                                snapshot=eng.catalog.snapshot, diagnostics=diag)
        return diag

    def fit_day(self, eng: Engine, s: Series, d: date) -> dict | None:
        """Make the fit decision for use_day d: attempts for the anchor in force, from the anchor to d."""
        anchor = self.schedule.anchor_for(d)
        if anchor is None:
            return None
        for prior, following in zip(self.schedule.anchors, self.schedule.anchors[1:]):
            if prior >= anchor:
                break
            if (s.name, prior) not in self._completed:
                self._fit_through(eng, s, prior, self.calendar.prev_td(following, 1))
                self._completed.add((s.name, prior))
        return self._fit_through(eng, s, anchor, d)

    def _fit_through(self, eng, s, anchor, d):
        done = self._fit_done.get((s.name, anchor))
        if done is not None and d >= date.fromisoformat(done["attempt_day"]):
            return done
        snap = eng.catalog.snapshot
        last = None
        for x in self.calendar.sessions_between(anchor, d):
            rec = self.store.receipt(s.name, f"{anchor.isoformat()}@{x.isoformat()}", snap, self.kinds.attempt)
            if rec is not None:
                eng.book.check_attempt(rec, s.name, anchor, x)
            last = rec.diagnostics if rec is not None else self.attempt(eng, s, anchor, x)
            if last["status"] in (FIT, "CANDIDATE_ONLY"):
                if last["status"] == FIT:
                    self._fit_done[(s.name, anchor)] = last
                return last
        return last

    def fit_plan(self, eng: Engine, days: tuple[date, ...]) -> list[tuple[date, object]]:
        """(sample day, fit cutoff) of every contribution the first manifest-ready attempt of each anchor needs."""
        jobs = {}
        seen: dict[tuple[date, object], DayInput] = {}
        last = max(days)
        for s in self.series:
            for a in self.schedule.anchors:
                window = self.schedule.window(s.mode, a)
                if a > last or window is None:
                    continue
                for x in self.calendar.sessions_between(a, last):
                    if self.schedule.anchor_for(x) != a:
                        break
                    cutoff = self.calendar.cutoff(x)
                    inputs = []
                    for t in window:
                        ck = (t, cutoff)
                        d = seen.get(ck)
                        if d is None:
                            d = self.day_input(eng, t, cutoff, compute=False)
                            seen[ck] = d
                        inputs.append(d)
                    if all(d.state != BLOCK for d in inputs):
                        for d in inputs:
                            if d.state == USE:
                                jobs[d.key] = (d.day, cutoff)
                        break
        return sorted(jobs.values(), key=lambda j: j[0])


@dataclass
class Lifecycle(TrainingLifecycle):
    """Train directly on aligned daily rows using a supplied trainer and predictor."""
    trainer: Trainer = field(kw_only=True)

    def fit(self, samples, request: FitRequest):
        return self.trainer.fit(samples, request)
