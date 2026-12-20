"""Ridge daily contributions, checkpoints, fit and prediction."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

import numpy as np
import polars as pl

from ...api import Engine, OutputStore, Reason, Refusal, Status
from ...lifecycle import Candidate, FitFailure, FitRequest, ModelBook
from ...lifecycle.serving import BLOCKED, FIT, _check_binding
from ...lifecycle.training import BLOCK, L3, USE, DayInput, TrainingLifecycle, sample_state
from ...records import Receipt, receipt_key
from ...lifecycle.execution import (_preload_alpha_frames, io_counts, run_backfill, run_fits, run_full, run_incremental,
                                    run_infer, run_l1, run_sharded)
from ...temporal import to_ns
from .kernel import Contribution, WindowState, canonical_reduce, daily_gram, gram_close, predict, solve_ridge
from .series import RidgeConfig, SeriesSpec

STATS, CHECKPOINT, MODEL, ATTEMPT, PIN, PACK = ("ridge_daily_stats", "ridge_checkpoint", "ridge_model",
                                                "ridge_fit_attempt", "ridge_pin", "ridge_month_pack")
L1_PV, L1_ALT = "l1_pv", "l1_alt"


def _stats_frame(c: Contribution, feature_day: date) -> pl.DataFrame:
    return pl.DataFrame({"sample_data_day": [c.day], "contribution_key": [c.key], "feature_use_day":
                         [feature_day.isoformat()], "n_used": [c.n_used], "spec": [c.spec],
                         "j_flat": [c.j.ravel().tolist()]})


def _contribution_from(frame: pl.DataFrame, k: int) -> Contribution:
    row = frame.row(0, named=True)
    return Contribution(row["contribution_key"], row["sample_data_day"], row["spec"], int(row["n_used"]),
                        np.asarray(row["j_flat"], dtype=np.float64).reshape(k + 2, k + 2))


class RidgePredictor:
    def __init__(self, fields):
        self.fields = fields

    def predict(self, features, model):
        if tuple(model["feature"].to_list()) != self.fields:
            raise Refusal(Reason.INVALID_INPUT, {"feature_order": list(self.fields), "model": model["feature"].to_list()})
        return predict(features, model["coef"].to_numpy())


@dataclass
class RidgeLab(TrainingLifecycle):
    cache_daily = True
    cfg: RidgeConfig
    series: tuple[SeriesSpec, ...]
    family: str = field(init=False, default="ridge")
    predictor: RidgePredictor = field(init=False)

    def __post_init__(self):
        self.predictor = RidgePredictor(self.cfg.features)
        super().__post_init__()
        self._check_spec()

    @property
    def ridge_store(self):
        return self.store

    @ridge_store.setter
    def ridge_store(self, store):
        self.store = store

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

    def day_input(self, eng: Engine, t: date, cutoff, *, compute: bool, store: OutputStore | None = None
                  ) -> DayInput:
        """Readiness of sample day t at a fit cutoff; with compute, its J_t (cache hit or fresh prepare)."""
        feature_day, need = self._training_need(eng, t, cutoff)
        if need.status != Status.FRESH:
            state = sample_state(need)
            return DayInput(t, state, need.reason.value)
        out = DayInput(t, USE, None, need.cutoff_key)
        if not compute:
            return out
        store = store or self.ridge_store
        spec, snapshot = self.cfg.spec_id, eng.catalog.snapshot
        features = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
        binding = {"families": self.dependencies,
                   "features": [[r.key, r.operator_version, r.cutoff, r.source_file_days] for r in features]}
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
        sreg, areg = store.region, eng.store.region
        for _, _, _, feature_day, need in resolved_jobs:
            if need.status == Status.FRESH:
                stats_keys.append(receipt_key(STATS, spec, need.contribution_key, snapshot, sreg))
                stats_keys.append(receipt_key(STATS, spec, need.cutoff_key, snapshot, sreg))
                fd_iso = feature_day.isoformat()
                alpha_keys.append(receipt_key("alpha", L1_PV, fd_iso, snapshot, areg))
                alpha_keys.append(receipt_key("alpha", L1_ALT, fd_iso, snapshot, areg))
        store.preload_keys(stats_keys)
        eng.store.preload_keys(alpha_keys)
        missing_l1_days: list[date] = []
        for idx, t, cutoff, feature_day, need in resolved_jobs:
            if need.status != Status.FRESH:
                state = sample_state(need)
                results[idx] = DayInput(t, state, need.reason.value)
                continue
            hit = store._receipt_loaded(receipt_key(STATS, spec, need.contribution_key, snapshot, sreg))
            if hit is None or hit.diagnostics.get("all_visible_ns", float("inf")) > to_ns(cutoff):
                hit = store._receipt_loaded(receipt_key(STATS, spec, need.cutoff_key, snapshot, sreg))
            l1_recs = []
            fd_iso = feature_day.isoformat()
            for name in (L1_PV, L1_ALT):
                r = eng.store._receipt_loaded(receipt_key("alpha", name, fd_iso, snapshot, areg))
                if r is None:
                    missing_l1_days.append(feature_day)
                    l1_recs = None
                    break
                eng._check_receipt(name, feature_day, r)
                l1_recs.append(r)
            if l1_recs is None:
                l1_recs = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
            binding = {"families": self.dependencies,
                       "features": [[r.key, r.operator_version, r.cutoff, r.source_file_days] for r in l1_recs]}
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
                committed = store.commit_batch(staged)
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
        sreg, areg = store.region, eng.store.region
        for _, _, _, feature_day, need in resolved_chunk:
            if need.status == Status.FRESH:
                stats_keys.append(receipt_key(STATS, spec, need.contribution_key, snapshot, sreg))
                stats_keys.append(receipt_key(STATS, spec, need.cutoff_key, snapshot, sreg))
                fd_iso = feature_day.isoformat()
                alpha_keys.append(receipt_key("alpha", L1_PV, fd_iso, snapshot, areg))
                alpha_keys.append(receipt_key("alpha", L1_ALT, fd_iso, snapshot, areg))
        store.preload_keys(stats_keys)
        eng.store.preload_keys(alpha_keys)
        for idx, t, cutoff, feature_day, need in resolved_chunk:
            if need.status != Status.FRESH:
                state = sample_state(need)
                results[idx] = DayInput(t, state, need.reason.value)
                continue
            hit = store._receipt_loaded(receipt_key(STATS, spec, need.contribution_key, snapshot, sreg))
            if hit is None or hit.diagnostics.get("all_visible_ns", float("inf")) > to_ns(cutoff):
                hit = store._receipt_loaded(receipt_key(STATS, spec, need.cutoff_key, snapshot, sreg))
            l1_recs = []
            fd_iso = feature_day.isoformat()
            for name in (L1_PV, L1_ALT):
                r = eng.store._receipt_loaded(receipt_key("alpha", name, fd_iso, snapshot, areg))
                if r is None:
                    l1_recs = None
                    break
                eng._check_receipt(name, feature_day, r)
                l1_recs.append(r)
            if l1_recs is None:
                l1_recs = [eng.run(name, feature_day) for name in (L1_PV, L1_ALT)]
            binding = {"families": self.dependencies,
                       "features": [[r.key, r.operator_version, r.cutoff, r.source_file_days] for r in l1_recs]}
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

    def fit(self, used: list[Contribution], request: FitRequest) -> Candidate:
        s, anchor, x, snap = request.series, request.anchor, request.attempt_day, request.snapshot
        window, excluded = request.window, request.excluded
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
            raise FitFailure(refusal.reason, refusal.evidence) from refusal
        solve_ms = (time.perf_counter() - t3) * 1e3
        model_id = f"{s.name}:{anchor.isoformat()}"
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
        return Candidate(coef, {**report, "checkpoint": model_id},
                         {"merge_ms": merge_ms, "canonical_ms": canonical_ms, "solve_ms": solve_ms})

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
            full_keys = [receipt_key(STATS, self.cfg.spec_id, key, snap, self.ridge_store.region) for key in keys]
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


def lab_from_config(cfg) -> RidgeLab:
    """RidgeLab of one validated RidgePipelineConfig (see config.py)."""
    return RidgeLab(cfg.fixture, cfg.out, cfg.profile, cfg.series, snapshot=cfg.snapshot)


def run_pipeline(cfg) -> dict:
    """Run L1 -> J_t -> fit/pin -> L2 -> L3 over the profile's use days in the configured mode."""
    lab = lab_from_config(cfg)
    started = time.perf_counter()
    detail = {}
    if cfg.run.mode == "full":
        run_full(lab, block_days=cfg.run.block_days)
    elif cfg.run.mode == "incremental":
        run_incremental(lab)
    else:
        detail = run_sharded(lab, workers=cfg.run.workers, shard_days=cfg.run.shard_days, seed=cfg.run.seed,
                             scheduler=cfg.run.scheduler, block_days=cfg.run.block_days)
    store = OutputStore(lab.out / "alpha")
    counts: dict[str, int] = {}
    for r in store.receipts():
        counts[f"{r.output_group}:{r.status.value}"] = counts.get(f"{r.output_group}:{r.status.value}", 0) + 1
    fits = [r.diagnostics for r in lab.ridge_store.receipts(ATTEMPT)]
    return {"out": str(lab.out), "elapsed_ms": (time.perf_counter() - started) * 1e3, "status_counts": counts,
            "fits": sum(f["status"] == FIT for f in fits), "blocked_attempts": sum(f["status"] == BLOCKED for f in fits),
            "anchors": [a.isoformat() for a in lab.schedule.anchors], **({"sharding": detail} if detail else {})}
