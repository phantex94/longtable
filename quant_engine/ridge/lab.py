"""Ridge lab: L1 passthrough -> daily J_t -> fit/candidate/pin -> L2 infer -> L3, on the core Engine.

Lanes: L1 (Engine) -> contribution prepare -> fit attempts (per anchor, retried each
DI until it completes) -> L2/L3 infer (reads pins and coefficients only).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from ..access import Alpha, AlphaContext, AlphaMeta, FamilyInput, FrameInput, ReadDecl, load_registry
from ..api import (Calendar, Catalog, Dag, Engine, Operator, OutputStore, Reason, Refusal, SourceNeed,
                   Status, resolve_training_day)
from ..catalog import select_version
from ..records import Receipt
from ..runtime import partition_blocks
from ..temporal import to_ns
from .kernel import Contribution, WindowState, canonical_reduce, daily_gram, gram_close, predict, solve_ridge
from .series import RidgeConfig, Schedule, SeriesSpec

STATS, CHECKPOINT, MODEL, ATTEMPT, PIN, PACK = ("ridge_daily_stats", "ridge_checkpoint", "ridge_model",
                                                "ridge_fit_attempt", "ridge_pin", "ridge_month_pack")
OPERATOR_VERSION = "1"
FIT, BLOCKED = "FIT", "BLOCKED"
USE, EXCLUDE, BLOCK = "use", "excluded", "blocking"
L1_PV, L1_ALT, L3 = "l1_pv", "l1_alt", "l3_combo"
ORDERING_ERROR = "fit lane has not run for this use_day; infer never fits"


class RidgeOp(Alpha):
    """Ridge alphas read through ctx; operator names and versions are those of the S3 operators."""
    op_name = ""

    def operator(self) -> Operator:
        return Operator(self.op_name, self.meta.version, self.run, context=self.meta)


class L1Passthrough(RidgeOp):
    """L1: the declared raw columns on the source's own key coverage (NaN kept)."""
    op_name = "ridge_l1_passthrough"

    def compute(self, ctx) -> None:
        read = self.meta.reads[0]
        ctx.emit_rows(*ctx.read(read.source, fields=read.fields).rows())


class L2Infer(RidgeOp):
    """L2: same-use_day L1 x pinned beta on the l1_pv rows; reads no label, weight or Gram."""
    op_name = "ridge_l2_infer"

    def compute(self, ctx) -> None:
        params = ctx.params
        model = params["book"].model_for(params["series"], ctx.plan.requested_di)
        pv, alt = (ctx.read(r.source, fields=r.fields) for r in self.meta.reads)
        cols = pv.fields + alt.fields
        if cols != model.features:
            raise Refusal(Reason.INVALID_INPUT, {"feature_order": list(cols), "model": list(model.features)})
        pv, alt = ctx.align(pv, alt, coverage="left")
        ids, xp = pv.rows()
        ctx.emit_rows(ids, predict(np.concatenate([xp, alt.rows()[1]], axis=1), model.beta)[:, None],
                      {"model_ref": model.model_id})


class L3Mean(RidgeOp):
    """L3: declared equal-weight mean of the same-use_day L2 signals on the first parent's rows."""
    op_name = "ridge_l3_mean"

    def compute(self, ctx) -> None:
        series = ctx.align(*(ctx.read(r.source, fields=r.fields) for r in self.meta.reads), coverage="left",
                           base=0)
        series = series if isinstance(series, tuple) else (series,)
        ids, _ = series[0].rows()
        ctx.emit_rows(ids, np.concatenate([s.rows()[1] for s in series], axis=1).mean(axis=1)[:, None])


def _meta(name: str, level: str, outputs: tuple[str, ...], reads: tuple[ReadDecl, ...]) -> AlphaMeta:
    return AlphaMeta(name, OPERATOR_VERSION, level, outputs, reads)


@dataclass(frozen=True)
class PinnedModel:
    model_id: str
    features: tuple[str, ...]
    beta: np.ndarray
    effective_use_day: date


@dataclass
class DayInput:
    """Readiness of one sample_data_day at one fit cutoff."""
    day: date
    state: str                  # use | excluded | blocking
    reason: str | None
    key: str | None = None
    contribution: Contribution | None = None


def _frame_one(**cols) -> pl.DataFrame:
    return pl.DataFrame({k: [v] for k, v in cols.items()})


def _stats_frame(c: Contribution, feature_day: date) -> pl.DataFrame:
    return pl.DataFrame({"sample_data_day": [c.day], "contribution_key": [c.key], "feature_use_day":
                         [feature_day.isoformat()], "n_used": [c.n_used], "spec": [c.spec],
                         "j_flat": [c.j.ravel().tolist()]})


def _contribution_from(frame: pl.DataFrame, k: int) -> Contribution:
    row = frame.row(0, named=True)
    return Contribution(row["contribution_key"], row["sample_data_day"], row["spec"], int(row["n_used"]),
                        np.asarray(row["j_flat"], dtype=np.float64).reshape(k + 2, k + 2))


def _check_binding(receipt, expected: dict) -> None:
    if receipt.diagnostics.get("binding") != expected:
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "ridge_binding"})


class ModelBook:
    """Read-only view of fit attempts, pins and coefficients for infer; logs every read by kind."""

    def __init__(self, ridge_root: Path, schedule: Schedule, catalog: Catalog, policies: dict):
        self.store = OutputStore(ridge_root)
        self.schedule, self.snapshot = schedule, catalog.snapshot
        self.catalog = catalog
        self._checked = set()
        self._resolved_fit: dict[tuple[str, date], tuple[date, PinnedModel]] = {}
        self._versions_cache: dict[tuple[str, date, date], list] = {}
        self._feature_versions: dict[date, tuple[str, str]] = {}
        self.policies = policies
        self.reads: list[str] = []

    def _feature_pair(self, t: date) -> tuple[str, str]:
        hit = self._feature_versions.get(t)
        if hit is not None:
            return hit
        cal = self.schedule.calendar
        src = self.schedule.cfg.inputs
        cutoff = cal.cutoff(cal.next_td(t))
        pair = []
        for name in (src.pv, src.alt):
            shift = self.catalog.registry[name].di_shift_back_days
            entries = self.catalog.entries(name, cal.prev_td(t, shift)) if cal.index(t) >= shift else ()
            ref, reason = select_version(entries, cutoff)
            pair.append(ref.snapshot_id if ref else reason.value)
        res = (pair[0], pair[1])
        self._feature_versions[t] = res
        return res

    def versions(self, series: str, anchor: date, attempt: date) -> list:
        """Resolve only the frozen manifest entries, never open training partitions during infer."""
        key = (series, anchor, attempt)
        cached = self._versions_cache.get(key)
        if cached is not None:
            return cached
        cal = self.schedule.calendar
        src = self.schedule.cfg.inputs
        cutoff = cal.cutoff(attempt)
        window = self.schedule.window(self.policies[series]["mode"], anchor)
        versions = []
        for t in window or ():
            pv_v, alt_v = self._feature_pair(t)
            lab_ref, lab_r = select_version(self.catalog.entries(src.label, t), cutoff)
            wgt_ref, wgt_r = select_version(self.catalog.entries(src.weight, t), cutoff)
            versions.append([t.isoformat(), pv_v, alt_v,
                             lab_ref.snapshot_id if lab_ref else lab_r.value,
                             wgt_ref.snapshot_id if wgt_ref else wgt_r.value])
        self._versions_cache[key] = versions
        return versions

    def check_attempt(self, rec, series, anchor, attempt):
        if rec.key not in self._checked:
            _check_binding(rec, self.policies[series])
            if rec.diagnostics["versions"] != self.versions(series, anchor, attempt):
                raise Refusal(Reason.CONTENT_CONFLICT, {"attempt": rec.key, "conflict": "training_versions"})
            self._checked.add(rec.key)

    def _get(self, kind: str, group: str, key: str):
        self.reads.append(kind)
        rec = self.store.receipt(group, key, self.snapshot, kind)
        if rec is not None:
            _check_binding(rec, self.policies[group])
        return rec

    def model_for(self, series: str, use_day: date) -> PinnedModel:
        anchor = self.schedule.anchor_for(use_day)
        if anchor is None:
            raise Refusal(Reason.MODEL_NOT_READY, {"series": series, "use_day": use_day.isoformat(),
                                                   "why": "before_first_anchor_warmup"})
        hit = self._resolved_fit.get((series, anchor))
        if hit is not None and hit[0] <= use_day:
            return hit[1]
        reasons = []
        for x in self.schedule.calendar.sessions_between(anchor, use_day):
            rec = self._get(ATTEMPT, series, f"{anchor.isoformat()}@{x.isoformat()}")
            if rec is None:
                raise RuntimeError(f"{ORDERING_ERROR}: {series} anchor {anchor} attempt {x}")
            self.check_attempt(rec, series, anchor, x)
            if rec.diagnostics["status"] == FIT:
                pin = self._get(PIN, series, x.isoformat())
                model = self._get(MODEL, series, rec.diagnostics["model_id"])
                if pin is None or model is None or pin.diagnostics["model_id"] != rec.diagnostics["model_id"]:
                    raise RuntimeError(f"{ORDERING_ERROR}: pin missing for {series} {x}")
                if (pin.diagnostics["effective_use_day"] != x.isoformat()
                        or model.diagnostics["fit_cutoff"] != self.schedule.calendar.cutoff(x).isoformat()
                        or rec.diagnostics["model_id"] != f"{series}:{anchor}"):
                    raise Refusal(Reason.CONTENT_CONFLICT, {"pin": pin.key, "attempt": rec.key})
                coef = self.store.read(model)
                pinned = PinnedModel(rec.diagnostics["model_id"], tuple(coef["feature"].to_list()),
                                     coef["coef"].to_numpy(), x)
                self._resolved_fit[(series, anchor)] = (x, pinned)
                return pinned
            if x == use_day and "solve_failure" in rec.diagnostics:
                raise Refusal(Reason.INVALID_INPUT, rec.diagnostics["solve_failure"])
            reasons.append(rec.diagnostics["reasons"][:3])
        raise Refusal(Reason.MODEL_NOT_READY, {"series": series, "anchor": anchor.isoformat(),
                                               "why": "refit_pending", "reasons": reasons})


@dataclass
class RidgeLab:
    """One frozen fixture, one output root, one profile; every run mode goes through these methods."""
    fixture: Path
    out: Path
    cfg: RidgeConfig
    series: tuple[SeriesSpec, ...]
    use_days: tuple[date, ...] = ()
    snapshot: str | None = None
    stop_before_pin: bool = False
    timings: list[dict] = field(default_factory=list)
    book: object = None          # quant_engine.book.Book: Barra L1 groups on the same Engine (combined chain)
    read_mode: str = "shared_rings"   # how the L1 groups of a day share reads (quant_engine.book.READ_MODES)

    def __post_init__(self):
        self.fixture, self.out = Path(self.fixture), Path(self.out)
        self.registry = load_registry(self.cfg.inputs.registry)
        self.calendar = Calendar.from_json(self.fixture / "calendar.json")
        if not self.use_days:
            self.use_days = self.calendar.sessions[1: self.cfg.days + 1]
        self.schedule = Schedule(self.calendar, self.cfg, self.use_days)
        src = self.cfg.inputs
        families = [self.registry[name] for name in (src.pv, src.alt, src.label, src.weight)]
        self.dependencies = [[f.name, f.di_shift_back_days, f.di_index, f.ii_index, f.known_at,
                              f.instrument_mapping, f.tie_breaker, list(f.key)] for f in families]
        self.policies = {s.name: {**s.policy(self.cfg), "families": self.dependencies,
                                  "anchors": [a.isoformat() for a in self.schedule.anchors],
                                  "start": self.calendar.cutoff(self.schedule.t0).isoformat(),
                                  "l1_version": f"{L1Passthrough.op_name}@{OPERATOR_VERSION}"} for s in self.series}
        self._completed: set[tuple[str, date]] = set()
        self._fit_done: dict[tuple[str, date], dict] = {}
        self.ridge_store = OutputStore(self.out / "ridge")
        self._contributions: dict = {}      # (store, receipt key, commit_seq) -> Contribution, read once
        self._check_spec()

    def _check_spec(self) -> None:
        """One output root, one J_t spec (features + sample policy): fits of another spec are never reused."""
        spec = self.cfg.spec_id
        other = sorted({r.output_group for r in self.ridge_store.receipts(STATS) if r.output_group != spec} |
                       {r.diagnostics.get("spec") for r in self.ridge_store.receipts(CHECKPOINT)
                        if r.diagnostics.get("spec") != spec})
        if other:
            raise Refusal(Reason.CONTENT_CONFLICT, {"ridge_out": str(self.out), "spec": spec, "already_holds": other,
                                                    "rule": "use a new output root for another sample policy"})
        for receipt in self.ridge_store.receipts():
            if receipt.kind in (ATTEMPT, CHECKPOINT, MODEL, PIN) and receipt.output_group in self.policies:
                _check_binding(receipt, self.policies[receipt.output_group])

    # ------------------------------------------------------------ engine and DAG
    def dag(self, book: ModelBook | None = None, barra: tuple[AlphaSpec, ...] = ()) -> Dag:
        cfg, src = self.cfg, self.cfg.inputs
        pv = L1Passthrough(_meta(L1_PV, "L1", cfg.pv_features, (ReadDecl(src.pv, cfg.pv_features),)))
        alt = L1Passthrough(_meta(L1_ALT, "L1", cfg.alt_features, (ReadDecl(src.alt, cfg.alt_features),)))
        l1 = (pv.spec(self.registry, (("source", src.pv),)), alt.spec(self.registry, (("source", src.alt),)))
        reads = (ReadDecl(L1_PV, cfg.pv_features, kind="alpha"), ReadDecl(L1_ALT, cfg.alt_features, kind="alpha"))
        l2 = tuple(L2Infer(_meta(f"l2_{s.name}", "L2", ("pred",), reads)).spec(
            params=(("series", s.name), ("book", book), ("policy", self.policies[s.name]))) for s in self.series)
        l3_reads = tuple(ReadDecl(a.name, ("pred",), kind="alpha") for a in l2)
        l3 = (L3Mean(_meta(L3, "L3", ("final",), l3_reads)).spec(params=(("parents", tuple(a.name for a in l2)),)),) \
            if l2 else ()
        return Dag((*barra, *l1, *l2, *l3))

    def spec(self) -> tuple:
        """Picklable constructor arguments (Dask workers rebuild the lab from them)."""
        return (self.fixture, self.out, self.cfg, self.series, self.use_days, self.snapshot, self.stop_before_pin,
                [], self.book, self.read_mode)

    def engine(self, *, _catalog_lines=None, _catalog_integrity=None, _resolved_fits=None) -> Engine:
        catalog = Catalog(self.fixture, self.registry, snapshot=self.snapshot, _lines=_catalog_lines,
                          _integrity=_catalog_integrity)
        book = ModelBook(self.out / "ridge", self.schedule, catalog, self.policies)
        if _resolved_fits is not None:
            book._resolved_fit.update(_resolved_fits)
        barra = ()
        if self.book is not None:
            from ..barra.operator import BarraRunner
            from ..book import book_specs
            eng_runner = BarraRunner(path=self.book.path, policy=self.book.policy)
            barra = book_specs(self.book, self.registry, eng_runner)
        eng = Engine(catalog, self.calendar, self.dag(book, barra), OutputStore(self.out / "alpha"))
        eng.book = book
        return eng

    # ------------------------------------------------------------ daily contributions
    def contribution(self, store: OutputStore, receipt) -> Contribution:
        """Committed J_t of one receipt, read once per lab (artifacts are immutable; keyed by store and commit)."""
        key = (str(store.root), receipt.key, receipt.commit_seq)
        if key not in self._contributions:
            self._contributions[key] = _contribution_from(store.read(receipt), self.cfg.k)
        return self._contributions[key]

    def _preload_contributions(self, store: OutputStore, receipts: Sequence[Receipt]) -> None:
        """Batch-load uncached STATS contributions via one Polars scan_parquet call."""
        missing = []
        root_s = str(store.root)
        for rec in receipts:
            ck = (root_s, rec.key, rec.commit_seq)
            if ck not in self._contributions and rec.path is not None:
                missing.append((ck, str(store.root / rec.path)))
        if len(missing) < 2:
            return
        unique_paths = list(dict.fromkeys(p for _, p in missing))
        try:
            combined = pl.scan_parquet(unique_paths, include_file_paths="__qe_path").collect()
            by_path = {}
            k = self.cfg.k
            for row in combined.iter_rows(named=True):
                by_path[row["__qe_path"]] = Contribution(
                    row["contribution_key"], row["sample_data_day"], row["spec"], int(row["n_used"]),
                    np.asarray(row["j_flat"], dtype=np.float64).reshape(k + 2, k + 2),
                )
            for ck, p in missing:
                if p in by_path:
                    self._contributions[ck] = by_path[p]
        except Exception:
            pass

    def _feature_plans(self, eng: Engine, feature_day: date):
        cache = getattr(eng, "_ridge_fplans", None)
        if cache is None:
            cache = {}
            eng._ridge_fplans = cache
        plans = cache.get(feature_day)
        if plans is None:
            plans = tuple(eng.planner.resolve(n, feature_day) for n in (L1_PV, L1_ALT))
            cache[feature_day] = plans
        return plans

    def _training_need(self, eng: Engine, t: date, cutoff):
        cache = getattr(eng, "_ridge_needs", None)
        if cache is None:
            cache = {}
            eng._ridge_needs = cache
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

    def day_input(self, eng: Engine, t: date, cutoff, *, compute: bool, store: OutputStore | None = None
                  ) -> DayInput:
        """Readiness of sample day t at a fit cutoff; with compute, its J_t (cache hit or fresh prepare)."""
        feature_day, need = self._training_need(eng, t, cutoff)
        if need.status != Status.FRESH:
            state = EXCLUDE if need.reason == Reason.FEATURE_DEGRADED else BLOCK
            return DayInput(t, state, need.reason.value)
        out = DayInput(t, USE, None, need.cutoff_key)
        if not compute:
            return out
        store = store or self.ridge_store
        spec, snapshot = self.cfg.spec_id, eng.catalog.snapshot
        features = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
        binding = {"families": self.dependencies,
                   "features": [[r.key, r.operator_version, r.cutoff, r.source_snapshots] for r in features]}
        hit = store.receipt(spec, need.contribution_key, snapshot, STATS)
        if hit is None or hit.diagnostics.get("all_visible_ns", float("inf")) > to_ns(cutoff):
            hit = store.receipt(spec, need.cutoff_key, snapshot, STATS)
        if hit is not None:
            _check_binding(hit, binding)
            if (hit.diagnostics["spec_detail"] != self.cfg.spec_detail or
                    hit.diagnostics["label"] != need.label.snapshot_id or
                    hit.diagnostics["weight"] != need.weight.snapshot_id):
                raise Refusal(Reason.CONTENT_CONFLICT, {"cached_stats": hit.key})
            eng.cache_hits = getattr(eng, "cache_hits", 0) + 1
            return DayInput(t, USE, None, hit.use_day, self.contribution(store, hit))
        try:
            j, n_used, _ = daily_gram(*self.training_rows(eng, need, feature_day))
            known = [eng.data_access().keys(self.registry[r.dataset], r).known for r in (need.label, need.weight)]
        except Refusal as refusal:
            if refusal.reason == Reason.CONTENT_CONFLICT:
                raise
            return DayInput(t, BLOCK, f"{refusal.reason.value}:{sorted(refusal.evidence)}", out.key)
        latest = max(int(times.max(initial=np.iinfo(np.int64).min)) for times in known)
        if latest <= to_ns(cutoff):
            out.key = need.contribution_key
        out.contribution = Contribution(out.key, t.isoformat(), spec, n_used, j)
        store.put_artifact(STATS, spec, out.key, _stats_frame(out.contribution, feature_day), snapshot=snapshot,
                           diagnostics={"spec_detail": self.cfg.spec_detail, "n_used": n_used,
                                        "fit_cutoff": cutoff.isoformat(), "feature_use_day": feature_day.isoformat(),
                                        "label": need.label.snapshot_id, "weight": need.weight.snapshot_id,
                                        "binding": binding, "all_visible_ns": min(to_ns(cutoff), latest)})
        return out

    def prepare_batch(self, eng: Engine, jobs: Sequence[tuple[date, object]], *,
                      store: OutputStore | None = None) -> list[DayInput]:
        """Batch-preload label/weight + L1 frames via Polars scan_parquet, compute J_t day-by-day, commit_batch."""
        store = store or self.ridge_store
        if not jobs:
            return []
        can_batch = type(store).stage is OutputStore.stage
        if not can_batch:
            out_all: list[DayInput] = []
            for start in range(0, len(jobs), 24):
                out_all.extend(self._prepare_chunk_unbatched(eng, jobs[start:start + 24], store))
            return out_all
        spec, snapshot = self.cfg.spec_id, eng.catalog.snapshot
        src = self.cfg.inputs
        results: list[DayInput | None] = [None] * len(jobs)
        misses: list[tuple[int, date, object, date, object, dict]] = []
        raw_reqs = []
        miss_feature_days: list[date] = []
        hit_slots: list[tuple[int, date, Receipt]] = []
        # First pass: resolve needs, check committed J_t cache, collect missing raw + L1 reads.
        store._refresh()
        eng.store._refresh()
        resolved_jobs = [(idx, t, cutoff, *self._training_need(eng, t, cutoff)) for idx, (t, cutoff) in enumerate(jobs)]
        stats_keys: list[str] = []
        alpha_keys: list[str] = []
        for _, _, _, feature_day, need in resolved_jobs:
            if need.status == Status.FRESH:
                stats_keys.append(f"{STATS}:{spec}:{need.contribution_key}:{snapshot}")
                stats_keys.append(f"{STATS}:{spec}:{need.cutoff_key}:{snapshot}")
                fd_iso = feature_day.isoformat()
                alpha_keys.append(f"alpha:{L1_PV}:{fd_iso}:{snapshot}")
                alpha_keys.append(f"alpha:{L1_ALT}:{fd_iso}:{snapshot}")
        store.preload_keys(stats_keys)
        eng.store.preload_keys(alpha_keys)
        missing_l1_days: list[date] = []
        for idx, t, cutoff, feature_day, need in resolved_jobs:
            if need.status != Status.FRESH:
                state = EXCLUDE if need.reason == Reason.FEATURE_DEGRADED else BLOCK
                results[idx] = DayInput(t, state, need.reason.value)
                continue
            hit = store._receipt_loaded(f"{STATS}:{spec}:{need.contribution_key}:{snapshot}")
            if hit is None or hit.diagnostics.get("all_visible_ns", float("inf")) > to_ns(cutoff):
                hit = store._receipt_loaded(f"{STATS}:{spec}:{need.cutoff_key}:{snapshot}")
            l1_recs = []
            fd_iso = feature_day.isoformat()
            for name in (L1_PV, L1_ALT):
                r = eng.store._receipt_loaded(f"alpha:{name}:{fd_iso}:{snapshot}")
                if r is None:
                    missing_l1_days.append(feature_day)
                    l1_recs = None
                    break
                eng._check_receipt(name, feature_day, r)
                l1_recs.append(r)
            if l1_recs is None:
                l1_recs = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
            binding = {"families": self.dependencies,
                       "features": [[r.key, r.operator_version, r.cutoff, r.source_snapshots] for r in l1_recs]}
            if hit is not None:
                _check_binding(hit, binding)
                if (hit.diagnostics["spec_detail"] != self.cfg.spec_detail or
                        hit.diagnostics["label"] != need.label.snapshot_id or
                        hit.diagnostics["weight"] != need.weight.snapshot_id):
                    raise Refusal(Reason.CONTENT_CONFLICT, {"cached_stats": hit.key})
                eng.cache_hits = getattr(eng, "cache_hits", 0) + 1
                hit_slots.append((idx, t, hit))
                continue
            misses.append((idx, t, cutoff, feature_day, need, binding))
            raw_reqs.append((self.registry[src.label], need.label, ("y",), "train_label"))
            raw_reqs.append((self.registry[src.weight], need.weight, ("w",), "train_weight"))
            miss_feature_days.append(feature_day)

        if hit_slots:
            self._preload_contributions(store, [h for _, _, h in hit_slots])
            for idx, t, hit in hit_slots:
                results[idx] = DayInput(t, USE, None, hit.use_day, self.contribution(store, hit))

        if not misses:
            return results  # type: ignore[return-value]

        eng.data_access().preload_refs(raw_reqs, tolerant=True)
        _preload_alpha_frames(eng, (L1_PV, L1_ALT), miss_feature_days)
        staged = []
        staged_meta: list[tuple[int, DayInput]] = []
        try:
            for idx, t, cutoff, feature_day, need, binding in misses:
                out = DayInput(t, USE, None, need.cutoff_key)
                try:
                    j, n_used, _ = daily_gram(*self.training_rows(eng, need, feature_day))
                    known = [eng.data_access().keys(self.registry[r.dataset], r).known for r in (need.label, need.weight)]
                except Refusal as refusal:
                    if refusal.reason == Reason.CONTENT_CONFLICT:
                        raise
                    results[idx] = DayInput(t, BLOCK, f"{refusal.reason.value}:{sorted(refusal.evidence)}", out.key)
                    continue
                latest = max(int(times.max(initial=np.iinfo(np.int64).min)) for times in known)
                if latest <= to_ns(cutoff):
                    out.key = need.contribution_key
                out.contribution = Contribution(out.key, t.isoformat(), spec, n_used, j)
                diag = {"spec_detail": self.cfg.spec_detail, "n_used": n_used,
                        "fit_cutoff": cutoff.isoformat(), "feature_use_day": feature_day.isoformat(),
                        "label": need.label.snapshot_id, "weight": need.weight.snapshot_id,
                        "binding": binding, "all_visible_ns": min(to_ns(cutoff), latest)}
                draft = Receipt(output_group=spec, use_day=out.key, requested_di=out.key, resolved_di=out.key,
                                origin_data_day=None, status=Status.FRESH, fallback_depth=0, fallback_reason=None,
                                source_file_days={}, source_snapshots=[], cutoff="", parents=[],
                                operator_version="", model_ref=None, path=None, row_count=0, commit_seq=0,
                                snapshot=snapshot, release_gate=[], kind=STATS, diagnostics=diag)
                staged.append(store.stage_fast(draft, _stats_frame(out.contribution, feature_day)))
                staged_meta.append((idx, out))
                results[idx] = out
            if staged:
                committed = store.commit_batch(staged, fsync_files=False)
                for (_, out), rec in zip(staged_meta, committed):
                    if out.contribution is not None:
                        self._contributions[(str(store.root), rec.key, rec.commit_seq)] = out.contribution
        finally:
            eng.release_block()
        return results  # type: ignore[return-value]

    def _prepare_chunk_unbatched(self, eng: Engine, chunk: Sequence[tuple[date, object]],
                                 store: OutputStore) -> list[DayInput]:
        """Fallback for test stores subclassing stage(): small-chunk preload + single-pass per-item put_artifact."""
        spec, snapshot = self.cfg.spec_id, eng.catalog.snapshot
        src = self.cfg.inputs
        results: list[DayInput | None] = [None] * len(chunk)
        misses = []
        raw_reqs, feat_days, hit_slots = [], [], []
        store._refresh()
        eng.store._refresh()
        resolved_chunk = [(idx, t, cutoff, *self._training_need(eng, t, cutoff)) for idx, (t, cutoff) in enumerate(chunk)]
        stats_keys, alpha_keys = [], []
        for _, _, _, feature_day, need in resolved_chunk:
            if need.status == Status.FRESH:
                stats_keys.append(f"{STATS}:{spec}:{need.contribution_key}:{snapshot}")
                stats_keys.append(f"{STATS}:{spec}:{need.cutoff_key}:{snapshot}")
                fd_iso = feature_day.isoformat()
                alpha_keys.append(f"alpha:{L1_PV}:{fd_iso}:{snapshot}")
                alpha_keys.append(f"alpha:{L1_ALT}:{fd_iso}:{snapshot}")
        store.preload_keys(stats_keys)
        eng.store.preload_keys(alpha_keys)
        for idx, t, cutoff, feature_day, need in resolved_chunk:
            if need.status != Status.FRESH:
                state = EXCLUDE if need.reason == Reason.FEATURE_DEGRADED else BLOCK
                results[idx] = DayInput(t, state, need.reason.value)
                continue
            hit = store._receipt_loaded(f"{STATS}:{spec}:{need.contribution_key}:{snapshot}")
            if hit is None or hit.diagnostics.get("all_visible_ns", float("inf")) > to_ns(cutoff):
                hit = store._receipt_loaded(f"{STATS}:{spec}:{need.cutoff_key}:{snapshot}")
            l1_recs = []
            fd_iso = feature_day.isoformat()
            for name in (L1_PV, L1_ALT):
                r = eng.store._receipt_loaded(f"alpha:{name}:{fd_iso}:{snapshot}")
                if r is None:
                    l1_recs = None
                    break
                eng._check_receipt(name, feature_day, r)
                l1_recs.append(r)
            if l1_recs is None:
                l1_recs = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
            binding = {"families": self.dependencies,
                       "features": [[r.key, r.operator_version, r.cutoff, r.source_snapshots] for r in l1_recs]}
            if hit is not None:
                _check_binding(hit, binding)
                if (hit.diagnostics["spec_detail"] != self.cfg.spec_detail or
                        hit.diagnostics["label"] != need.label.snapshot_id or
                        hit.diagnostics["weight"] != need.weight.snapshot_id):
                    raise Refusal(Reason.CONTENT_CONFLICT, {"cached_stats": hit.key})
                eng.cache_hits = getattr(eng, "cache_hits", 0) + 1
                hit_slots.append((idx, t, hit))
                continue
            misses.append((idx, t, cutoff, feature_day, need, binding))
            raw_reqs.append((self.registry[src.label], need.label, ("y",), "train_label"))
            raw_reqs.append((self.registry[src.weight], need.weight, ("w",), "train_weight"))
            feat_days.append(feature_day)
        if hit_slots:
            self._preload_contributions(store, [h for _, _, h in hit_slots])
            for idx, t, hit in hit_slots:
                results[idx] = DayInput(t, USE, None, hit.use_day, self.contribution(store, hit))
        if not misses:
            return results  # type: ignore[return-value]
        eng.data_access().preload_refs(raw_reqs, tolerant=True)
        _preload_alpha_frames(eng, (L1_PV, L1_ALT), feat_days)
        try:
            for idx, t, cutoff, feature_day, need, binding in misses:
                out = DayInput(t, USE, None, need.cutoff_key)
                try:
                    j, n_used, _ = daily_gram(*self.training_rows(eng, need, feature_day))
                    known = [eng.data_access().keys(self.registry[r.dataset], r).known for r in (need.label, need.weight)]
                except Refusal as refusal:
                    if refusal.reason == Reason.CONTENT_CONFLICT:
                        raise
                    results[idx] = DayInput(t, BLOCK, f"{refusal.reason.value}:{sorted(refusal.evidence)}", out.key)
                    continue
                latest = max(int(times.max(initial=np.iinfo(np.int64).min)) for times in known)
                if latest <= to_ns(cutoff):
                    out.key = need.contribution_key
                out.contribution = Contribution(out.key, t.isoformat(), spec, n_used, j)
                diag = {"spec_detail": self.cfg.spec_detail, "n_used": n_used,
                        "fit_cutoff": cutoff.isoformat(), "feature_use_day": feature_day.isoformat(),
                        "label": need.label.snapshot_id, "weight": need.weight.snapshot_id,
                        "binding": binding, "all_visible_ns": min(to_ns(cutoff), latest)}
                rec = store.put_artifact(STATS, spec, out.key, _stats_frame(out.contribution, feature_day),
                                         snapshot=snapshot, diagnostics=diag)
                self._contributions[(str(store.root), rec.key, rec.commit_seq)] = out.contribution
                results[idx] = out
        finally:
            eng.release_block()
        return results  # type: ignore[return-value]

    def training_rows(self, eng: Engine, need, feature_day: date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X (committed L1 at next_td(t)), y and w (as known at the fit cutoff) on the label rows, through ctx."""
        src, t = self.cfg.inputs, need.sample_data_day
        inputs = [FamilyInput(self.registry[name], SourceNeed(self.registry.spec(name, (col,)), (t,), (ref,), True,
                                                              None), purpose)
                  for name, col, ref, purpose in ((src.label, "y", need.label, "train_label"),
                                                  (src.weight, "w", need.weight, "train_weight"))]
        frames = [FrameInput(name, eng.materialize(name, feature_day),
                             f"alpha:{name}:{feature_day.isoformat()}:{eng.catalog.snapshot}") for name in (L1_PV, L1_ALT)]
        ctx = AlphaContext(eng.data_access(), inputs, frames, need.fit_cutoff, t)
        y, w = ctx.read(src.label, fields=("y",)), ctx.read(src.weight, fields=("w",))
        if (w.values < 0).any():
            raise Refusal(Reason.INVALID_INPUT, {"negative_weight_rows": int((w.values < 0).sum())})
        pv, alt = ctx.read(L1_PV, fields=self.cfg.pv_features), ctx.read(L1_ALT, fields=self.cfg.alt_features)
        fill = src.feature_fill               # declared sample policy (inputs.sample_policy / feature_fill)
        y, w, pv, alt = ctx.align(y, w, pv, alt, coverage="left", base=0, fill_values=[None, None, fill, fill],
                                  sample=src.sample_policy)
        cols = [np.where(s.effective_valid[-1], s.values[-1], np.nan)[s.domain[-1]] for s in (pv, alt, y, w)]
        return np.concatenate(cols[:2], axis=1), cols[2][:, 0], cols[3][:, 0]

    # ------------------------------------------------------------ fit
    def attempt(self, eng: Engine, s: SeriesSpec, anchor: date, x: date) -> dict:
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
        t1 = time.perf_counter()
        state, prev_id = self._previous_state(s, anchor, snap)
        delta = state.update(used)
        merge_ms = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        canonical = canonical_reduce(used, self.cfg.k, packs=self.packs(snap))
        canonical_ms = (time.perf_counter() - t2) * 1e3
        drift = float(np.max(np.abs(state.s - canonical), initial=0.0))
        if not gram_close(state.s, canonical):
            raise Refusal(Reason.INVALID_INPUT, {"incremental_vs_canonical_drift": drift})
        t3 = time.perf_counter()
        try:
            beta, report = solve_ridge(canonical, s.lam)
        except Refusal as refusal:
            return self._record(eng, s, key, BLOCKED, reasons=[f"solve:{refusal.reason.value}"],
                                anchor=anchor, x=x, solve_failure=refusal.evidence)
        solve_ms = (time.perf_counter() - t3) * 1e3
        model_id = f"{s.name}:{anchor.isoformat()}"
        excluded = [f"{d.day.isoformat()}:{d.reason}" for d in inputs if d.state == EXCLUDE]
        ckpt = pl.DataFrame({"checkpoint_id": [f"{s.name}:{anchor.isoformat()}"],
                             "contribution_keys": [[c.key for c in used]], "sample_days": [[c.day for c in used]],
                             "n_used_days": [[c.n_used for c in used]], "j_flat": [canonical.ravel().tolist()]})
        info = {"binding": self.policies[s.name], "anchor": anchor.isoformat(), "attempt_day": x.isoformat(),
                "window_start": window[0].isoformat(),
                "window_end": window[-1].isoformat(), "calendar_days": len(window), "used_days": len(used),
                "excluded": excluded, "n_used": int(sum(c.n_used for c in used)), "enter": delta["enter"],
                "leave": delta["leave"], "previous_model": prev_id, "incremental_drift_max_abs": drift,
                "spec": self.cfg.spec_id, "reduction": "days_in_month_ascending_then_months_ascending"}
        self.ridge_store.put_artifact(CHECKPOINT, s.name, anchor.isoformat(), ckpt, snapshot=snap, diagnostics=info)
        coef = pl.DataFrame({"feature": list(self.cfg.features), "coef": beta})
        self.ridge_store.put_artifact(MODEL, s.name, model_id, coef, snapshot=snap, diagnostics={
            **report, "binding": self.policies[s.name], "checkpoint": model_id,
            "train_from": window[0].isoformat(),
            "train_to": window[-1].isoformat(), "fit_cutoff": cutoff.isoformat()})
        self.timings.append({"series": s.name, "anchor": anchor.isoformat(), "prep_ms": prep_ms,
                             "merge_ms": merge_ms, "canonical_ms": canonical_ms, "solve_ms": solve_ms,
                             "used_days": len(used), "n_used": info["n_used"]})
        if self.stop_before_pin:
            return {"status": "CANDIDATE_ONLY", "model_id": model_id}
        self.ridge_store.put_artifact(PIN, s.name, x.isoformat(), _frame_one(model_id=model_id), snapshot=snap,
                                      diagnostics={"binding": self.policies[s.name], "model_id": model_id,
                                                   "effective_use_day": x.isoformat(),
                                                   "actual_publish_time": cutoff.isoformat()})
        return self._record(eng, s, key, FIT, model_id=model_id, anchor=anchor, x=x)

    def _record(self, eng, s, key, status, *, anchor, x, reasons=(), model_id=None, solve_failure=None) -> dict:
        diag = {"versions": eng.book.versions(s.name, anchor, x),
                "status": status, "reasons": list(reasons), "model_id": model_id, "anchor": anchor.isoformat(),
                "attempt_day": x.isoformat(), "binding": self.policies[s.name]}
        if solve_failure is not None:
            diag["solve_failure"] = solve_failure
        self.ridge_store.put_artifact(ATTEMPT, s.name, key, _frame_one(status=status), snapshot=eng.catalog.snapshot,
                                      diagnostics=diag)
        return diag

    def _previous_state(self, s: SeriesSpec, anchor: date, snap: str) -> tuple[WindowState, str | None]:
        """Window state of the series' last completed fit before anchor (from its checkpoint)."""
        state = WindowState(self.cfg.k)
        for a in reversed([a for a in self.schedule.anchors if a < anchor]):
            ckpt = self.ridge_store.receipt(s.name, a.isoformat(), snap, CHECKPOINT)
            if ckpt is None:
                continue
            _check_binding(ckpt, self.policies[s.name])
            frame = self.ridge_store.read(ckpt)
            keys = frame["contribution_keys"][0].to_list()
            self.ridge_store._refresh()
            full_keys = [f"{STATS}:{self.cfg.spec_id}:{key}:{snap}" for key in keys]
            self.ridge_store.preload_keys(full_keys)
            recs = [self.ridge_store._receipt_loaded(fk) for fk in full_keys]
            self._preload_contributions(self.ridge_store, [r for r in recs if r is not None])
            members = {key: self.contribution(self.ridge_store, hit) for key, hit in zip(keys, recs)}
            k = self.cfg.k
            state = WindowState(k, ckpt.diagnostics["spec"], members,
                                np.asarray(frame["j_flat"][0].to_list()).reshape(k + 2, k + 2))
            return state, f"{s.name}:{a.isoformat()}"
        return state, None

    def packs(self, snap: str) -> dict:
        """Committed month packs (compaction); each replaces exactly its listed daily keys."""
        k = self.cfg.k
        out = {}
        for r in self.ridge_store.receipts(PACK):
            if r.output_group == self.cfg.spec_id and r.snapshot == snap:
                frame = self.ridge_store.read(r)
                out[r.use_day] = (tuple(frame["contribution_keys"][0].to_list()),
                                  np.asarray(frame["j_flat"][0].to_list()).reshape(k + 2, k + 2))
        return out

    def compact_month(self, month: str, keys: list[str], snap: str):
        """Pack the listed daily contributions of one closed month into one block (date order fold)."""
        items = []
        for key in sorted(keys):
            hit = self.ridge_store.receipt(self.cfg.spec_id, key, snap, STATS)
            items.append(self.contribution(self.ridge_store, hit))
        items.sort(key=lambda c: (c.day, c.key))
        if any(c.day[:7] != month for c in items):
            raise Refusal(Reason.INVALID_INPUT, {"pack_month": month})
        j = canonical_reduce(items, self.cfg.k)
        frame = pl.DataFrame({"month": [month], "contribution_keys": [[c.key for c in items]],
                              "j_flat": [j.ravel().tolist()]})
        return self.ridge_store.put_artifact(PACK, self.cfg.spec_id, month, frame, snapshot=snap,
                                             diagnostics={"days": len(items), "reduction": "days_ascending"})

    def fit_day(self, eng: Engine, s: SeriesSpec, d: date) -> dict | None:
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
        if done is not None:
            return done
        snap = eng.catalog.snapshot
        last = None
        for x in self.calendar.sessions_between(anchor, d):
            rec = self.ridge_store.receipt(s.name, f"{anchor.isoformat()}@{x.isoformat()}", snap, ATTEMPT)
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


# ---------------------------------------------------------------- run modes (one path, different orders)
def io_counts(eng: Engine) -> dict:
    """Measured raw I/O of one engine: partition opens by purpose and logical bytes of the files read."""
    opens: dict[str, int] = {}
    size = 0
    for snapshot_id, purpose in eng.catalog.read_log:
        opens[purpose] = opens.get(purpose, 0) + 1
        if purpose != "integrity":
            dataset, day, revision = snapshot_id.rsplit(":", 2)
            ref = next(r for r in eng.catalog.entries(dataset, date.fromisoformat(day)) if r.revision_id == revision)
            size += eng.catalog.path(ref).stat().st_size
    return {"opens": opens, "logical_bytes": size}


def l1_groups(eng: Engine) -> tuple[str, ...]:
    """Every L1 output group of the DAG (ridge pv/alt and, in the combined chain, the Barra groups)."""
    return tuple(n for n in eng.dag.order if eng.dag[n].level == "L1")


def _preload_alpha_frames(eng: Engine, names: tuple[str, ...], days: Sequence[date]) -> None:
    """Batch-read committed FRESH alpha frames of a block via Polars scan_parquet into eng._block_frames."""
    uniq_days = tuple(dict.fromkeys(days))
    if not uniq_days:
        return
    snap = eng.catalog.snapshot
    for name in names:
        items: list[tuple[date, str]] = []
        for d in uniq_days:
            if (name, d) in eng._block_frames or (name, d) in eng._frames:
                continue
            rec = eng.store.receipt(name, d.isoformat(), snap)
            if rec is None:
                continue
            eng._check_receipt(name, d, rec)
            if rec.status == Status.FRESH and rec.path is not None:
                items.append((d, str(eng.store.root / rec.path)))
        if not items:
            continue
        if len(items) == 1:
            d, path_str = items[0]
            with eng.store.watch.section("output_read"):
                eng._block_frames[(name, d)] = pl.read_parquet(path_str)
            continue
        unique_paths = list(dict.fromkeys(p for _, p in items))
        try:
            with eng.store.watch.section("output_read"):
                combined = pl.scan_parquet(unique_paths, include_file_paths="__qe_path").collect()
                schema = {c: t for c, t in combined.schema.items() if c != "__qe_path"}
                empty = pl.DataFrame(schema=schema)
                parts = (combined.partition_by("__qe_path", as_dict=True, maintain_order=True, include_key=False)
                         if combined.height else {})
            for d, path_str in items:
                eng._block_frames[(name, d)] = parts.get((path_str,), empty)
        except Exception:
            for d, path_str in items:
                with eng.store.watch.section("output_read"):
                    eng._block_frames[(name, d)] = pl.read_parquet(path_str)


def _exec_l1_blocks(lab: RidgeLab, eng: Engine, blocks: Sequence[Sequence[date]], *,
                    single_commit: bool = False) -> None:
    """Execute L1 groups over date blocks with Polars preload and atomic commit_batch."""
    from ..book import _retire_access
    groups = l1_groups(eng)
    if single_commit:
        all_days = [d for blk in blocks for d in blk]
        if lab.read_mode != "independent" and len(all_days) > 1:
            eng.prepare_block(all_days, groups)
        staged_items = []
        try:
            for blk in blocks:
                for d in blk:
                    if lab.read_mode == "shared_day":
                        eng.prepare_day(d)
                    try:
                        for g in groups:
                            if lab.read_mode == "independent":
                                _retire_access(eng)
                            _, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                            if staged is not None:
                                staged_items.append(staged)
                    finally:
                        eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items, fsync_files=False)
        finally:
            eng.release_block()
        return
    for blk in blocks:
        if lab.read_mode != "independent" and len(blk) > 1:
            eng.prepare_block(blk, groups)
        staged_items = []
        try:
            for d in blk:
                if lab.read_mode == "shared_day":
                    eng.prepare_day(d)
                try:
                    for g in groups:
                        if lab.read_mode == "independent":
                            _retire_access(eng)
                        _, staged = eng.stage_group(g, d, fast=True, keep_block_frame=True)
                        if staged is not None:
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items, fsync_files=False)
        finally:
            eng.release_block()


def _exec_infer_blocks(eng: Engine, blocks: Sequence[Sequence[date]], *, single_commit: bool = False) -> None:
    """Execute L2/L3 groups over date blocks with Polars L1 preload and atomic commit_batch."""
    upper = tuple(n for n in eng.dag.order if eng.dag[n].level != "L1")
    if single_commit:
        all_days = [d for blk in blocks for d in blk]
        _preload_alpha_frames(eng, (L1_PV, L1_ALT), all_days)
        staged_items = []
        try:
            for blk in blocks:
                for d in blk:
                    try:
                        for name in upper:
                            _, staged = eng.stage_group(name, d, fast=True, keep_block_frame=True)
                            if staged is not None:
                                staged_items.append(staged)
                    finally:
                        eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items, fsync_files=False)
        finally:
            eng.release_block()
        return
    for blk in blocks:
        _preload_alpha_frames(eng, (L1_PV, L1_ALT), blk)
        staged_items = []
        try:
            for d in blk:
                try:
                    for name in upper:
                        _, staged = eng.stage_group(name, d, fast=True, keep_block_frame=True)
                        if staged is not None:
                            staged_items.append(staged)
                finally:
                    eng.release_day(d)
            if staged_items:
                eng.store.commit_batch(staged_items, fsync_files=False)
        finally:
            eng.release_block()


def run_l1(lab: RidgeLab, days, *, block_days: int | None = None, _catalog_lines=None,
           _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    _exec_l1_blocks(lab, eng, partition_blocks(days, block_days), single_commit=False)
    return io_counts(eng)


def prepare(lab: RidgeLab, jobs, *, _catalog_lines=None, _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    # Chunk into block batches to keep peak memory bounded while batching scan_parquet + commit_batch.
    for i in range(0, len(jobs), 256):
        lab.prepare_batch(eng, jobs[i:i + 256])
    return io_counts(eng)


def run_fits(lab: RidgeLab, days, *, _catalog_lines=None, _catalog_integrity=None, _eng: Engine | None = None) -> dict:
    eng = _eng if _eng is not None else lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    for d in days:
        for s in lab.series:
            lab.fit_day(eng, s, d)
    return {**io_counts(eng), "cache_hits": getattr(eng, "cache_hits", 0)}


def run_infer(lab: RidgeLab, days, *, block_days: int | None = None, _catalog_lines=None,
              _catalog_integrity=None) -> dict:
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity)
    _exec_infer_blocks(eng, partition_blocks(days, block_days), single_commit=False)
    return {"book_reads": list(eng.book.reads), "raw_reads": list(eng.catalog.read_log), **io_counts(eng)}


def run_full(lab: RidgeLab, days=None) -> dict:
    days = tuple(days or lab.use_days)
    cat = Catalog(lab.fixture, lab.registry, snapshot=lab.snapshot)
    kw = {"_catalog_lines": cat._lines, "_catalog_integrity": cat._integrity}
    return {"l1": run_l1(lab, days, **kw), "fit": run_fits(lab, days, **kw), "infer": run_infer(lab, days, **kw)}


def run_incremental(lab: RidgeLab, days=None) -> None:
    """Day by day: L1, fit decision, L2/L3 for the same use_day (one commit_batch on non-fit days)."""
    from ..book import _retire_access, run_groups
    eng = lab.engine()
    l1 = l1_groups(eng)
    upper = tuple(n for n in eng.dag.order if eng.dag[n].level != "L1")
    for d in tuple(days or lab.use_days):
        anchor = lab.schedule.anchor_for(d)
        needs_fit = anchor is not None and any((s.name, anchor) not in lab._fit_done for s in lab.series)
        if needs_fit:
            run_groups(eng, l1, d, read_mode=lab.read_mode, release=False)
            for s in lab.series:
                lab.fit_day(eng, s, d)
            run_upper(eng, d)
        else:
            if lab.read_mode == "shared_day":
                eng.prepare_day(d)
            staged_items = []
            try:
                for g in l1:
                    if lab.read_mode == "independent":
                        _retire_access(eng)
                    _, staged = eng.stage_group(g, d, fast=True)
                    if staged is not None:
                        staged_items.append(staged)
                for name in upper:
                    _, staged = eng.stage_group(name, d, fast=True)
                    if staged is not None:
                        staged_items.append(staged)
                if staged_items:
                    eng.store.commit_batch(staged_items, fsync_files=False)
            finally:
                eng.release_day(d)


def run_upper(eng: Engine, d: date) -> dict:
    """L2 / L3 groups of one use_day after its L1 lane ran (no second day scan); receipts of every group."""
    out: dict[str, Receipt] = {}
    staged_names: list[str] = []
    staged_items = []
    try:
        for name in eng.dag.order:
            existing, staged = eng.stage_group(name, d, fast=True)
            if existing is not None:
                out[name] = existing
            elif staged is not None:
                staged_names.append(name)
                staged_items.append(staged)
        if staged_items:
            for name, rec in zip(staged_names, eng.store.commit_batch(staged_items, fsync_files=False)):
                out[name] = rec
    finally:
        eng.release_day(d)
    return out


def _blocks(days, size, seed):
    blocks = [tuple(days[i:i + size]) for i in range(0, len(days), size)]
    random.Random(seed).shuffle(blocks)
    return blocks


def _run_worker_blocks(lab: RidgeLab, lane: str, block_list: list[tuple[date, ...]], _catalog_lines=None,
                       _catalog_integrity=None, _resolved_fits=None):
    """Run one worker's assigned shuffled blocks sequentially on one Engine (warm ring + block commit_batch)."""
    eng = lab.engine(_catalog_lines=_catalog_lines, _catalog_integrity=_catalog_integrity,
                     _resolved_fits=_resolved_fits)
    if lane == "l1":
        _exec_l1_blocks(lab, eng, block_list, single_commit=True)
        return io_counts(eng)
    _exec_infer_blocks(eng, block_list, single_commit=True)
    return {"book_reads": list(eng.book.reads), "raw_reads": list(eng.catalog.read_log), **io_counts(eng)}


def _task(lane: str, spec: tuple, arg):
    """Dask process/sync task: rebuild the lab from its picklable spec inside the worker, then run one lane."""
    lab = RidgeLab(*spec)
    if lane == "prepare":
        return prepare(lab, arg)
    return _run_worker_blocks(lab, lane, arg)


def _thread_task(lane: str, lab: RidgeLab, catalog_lines, catalog_integrity, arg, resolved_fits=None):
    """Dask thread task: share immutable registry/calendar/catalog lines, keep per-worker Engine and stores."""
    worker_lab = RidgeLab.__new__(RidgeLab)
    worker_lab.fixture = lab.fixture
    worker_lab.out = lab.out
    worker_lab.cfg = lab.cfg
    worker_lab.series = lab.series
    worker_lab.use_days = lab.use_days
    worker_lab.snapshot = lab.snapshot
    worker_lab.stop_before_pin = lab.stop_before_pin
    worker_lab.timings = []
    worker_lab.book = lab.book
    worker_lab.read_mode = lab.read_mode
    worker_lab.registry = lab.registry
    worker_lab.calendar = lab.calendar
    worker_lab.schedule = lab.schedule
    worker_lab.dependencies = lab.dependencies
    worker_lab.policies = lab.policies
    worker_lab._completed = set()
    worker_lab._fit_done = {}
    worker_lab.ridge_store = OutputStore(lab.out / "ridge")
    worker_lab._contributions = {}
    if lane == "prepare":
        io = prepare(worker_lab, arg, _catalog_lines=catalog_lines, _catalog_integrity=catalog_integrity)
        return io, worker_lab._contributions
    return _run_worker_blocks(worker_lab, lane, arg, _catalog_lines=catalog_lines,
                              _catalog_integrity=catalog_integrity, _resolved_fits=resolved_fits)


def run_sharded(lab: RidgeLab, days=None, *, workers: int = 4, shard_days: int = 3, seed: int = 0,
                scheduler: str = "threads") -> dict:
    """Dask date shards in random order: L1 and J_t prepare in parallel, fits in date order, infer in parallel."""
    import dask
    days = tuple(days or lab.use_days)
    blocks = _blocks(days, shard_days, seed)
    opts = {"scheduler": scheduler, "num_workers": workers}
    n_groups = max(1, min(workers, len(blocks)))
    worker_blocks = [blocks[i::n_groups] for i in range(n_groups) if blocks[i::n_groups]]
    spec = lab.spec()
    use_threads = scheduler == "threads"
    cat = Catalog(lab.fixture, lab.registry, snapshot=lab.snapshot) if use_threads else None
    cat_lines = cat._lines if cat is not None else None
    cat_int = cat._integrity if cat is not None else None
    lane_ms, t0 = {}, time.perf_counter()

    def lap(name):
        nonlocal t0
        now = time.perf_counter()
        lane_ms[name] = (now - t0) * 1e3
        t0 = now

    if use_threads:
        dask.compute(*[dask.delayed(_thread_task)("l1", lab, cat_lines, cat_int, wb) for wb in worker_blocks], **opts)
    else:
        dask.compute(*[dask.delayed(_task)("l1", spec, wb) for wb in worker_blocks], **opts)
    lap("l1")
    fit_eng = lab.engine(_catalog_lines=cat_lines, _catalog_integrity=cat_int)
    jobs = lab.fit_plan(fit_eng, days)
    # A retry can precede the next planned cutoff. Only prepare each sample's first use eagerly.
    first = {}
    for t, cutoff in sorted(jobs):
        first.setdefault(t, cutoff)
    shuffled = list(first.items())
    random.Random(seed + 1).shuffle(shuffled)
    chunks = [shuffled[i::workers] for i in range(workers)]
    lap("plan")
    if use_threads:
        prep_res = dask.compute(*[dask.delayed(_thread_task)("prepare", lab, cat_lines, cat_int, c)
                                  for c in chunks if c], **opts)
        for _, contribs in prep_res:
            lab._contributions.update(contribs)
    else:
        dask.compute(*[dask.delayed(_task)("prepare", spec, c) for c in chunks if c], **opts)
    lap("prepare")
    run_fits(lab, days, _eng=fit_eng)
    lap("fit")
    resolved_fits = None
    if use_threads:
        # Pre-resolve immutable pinned models once per anchor so worker threads skip duplicate version checks.
        anchors = lab.schedule.anchors
        last_day = max(days)
        for s in lab.series:
            for i, a in enumerate(anchors):
                if a > last_day:
                    break
                span_end = min(last_day, lab.calendar.prev_td(anchors[i + 1], 1)) if i + 1 < len(anchors) else last_day
                try:
                    fit_eng.book.model_for(s.name, span_end)
                except Refusal as exc:
                    if exc.reason == Reason.CONTENT_CONFLICT:
                        raise
                except RuntimeError:
                    pass
        resolved_fits = dict(fit_eng.book._resolved_fit)
        dask.compute(*[dask.delayed(_thread_task)("infer", lab, cat_lines, cat_int, wb, resolved_fits)
                       for wb in worker_blocks], **opts)
    else:
        dask.compute(*[dask.delayed(_task)("infer", spec, wb) for wb in worker_blocks], **opts)
    lap("infer")
    return {"blocks": [[d.isoformat() for d in b] for b in blocks], "prepared": len(first), "lane_ms": lane_ms,
            **opts}


def lab_from_config(cfg) -> RidgeLab:
    """RidgeLab of one validated RidgePipelineConfig (see config.py)."""
    return RidgeLab(cfg.fixture, cfg.out, cfg.profile, cfg.series, snapshot=cfg.snapshot)


def run_pipeline(cfg) -> dict:
    """Run L1 -> J_t -> fit/pin -> L2 -> L3 over the profile's use days in the configured mode."""
    lab = lab_from_config(cfg)
    started = time.perf_counter()
    detail = {}
    if cfg.run.mode == "full":
        run_full(lab)
    elif cfg.run.mode == "incremental":
        run_incremental(lab)
    else:
        detail = run_sharded(lab, workers=cfg.run.workers, shard_days=cfg.run.shard_days, seed=cfg.run.seed,
                             scheduler=cfg.run.scheduler)
    store = OutputStore(lab.out / "alpha")
    counts: dict[str, int] = {}
    for r in store.receipts():
        counts[f"{r.output_group}:{r.status.value}"] = counts.get(f"{r.output_group}:{r.status.value}", 0) + 1
    fits = [r.diagnostics for r in lab.ridge_store.receipts(ATTEMPT)]
    return {"out": str(lab.out), "elapsed_ms": (time.perf_counter() - started) * 1e3, "status_counts": counts,
            "fits": sum(f["status"] == FIT for f in fits), "blocked_attempts": sum(f["status"] == BLOCKED for f in fits),
            "anchors": [a.isoformat() for a in lab.schedule.anchors], **({"sharding": detail} if detail else {})}
