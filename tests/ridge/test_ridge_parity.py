"""R11 full / incremental / restart / random Dask shards; R12 Parquet roundtrip, retry, crash, compaction."""
from __future__ import annotations

import shutil
from dataclasses import asdict
from datetime import date

import numpy as np
import pytest

from quant_engine.api import Engine, OutputStore, frames_identical
from quant_engine.models.ridge import RidgeLab, canonical_reduce, daily_gram, load_config
from quant_engine.models.ridge.lab import (
    ATTEMPT,
    PIN,
    STATS,
    _contribution_from,
    run_fits,
    run_incremental,
    run_sharded,
)
from quant_engine.storage import InjectedCrash

from .conftest import PROFILE, make_lab, sample
from .helpers import checkpoints, ckpt_j, ckpt_keys, used_days

VOLATILE = ("commit_seq", "path")
SCENARIOS = {"tiny": ("base", "timing", "invalid"), "dev": ("base", "timing"), "realistic": ("base", "timing")}[PROFILE]
SHARD_DAYS = {"tiny": 3, "dev": 20, "realistic": 60}[PROFILE]


def _state(out) -> dict:
    res = {}
    for sub in ("alpha", "ridge"):
        store = OutputStore(out / sub)
        for r in store.receipts():
            res[f"{sub}:{r.key}"] = ({k: v for k, v in asdict(r).items() if k not in VOLATILE},
                                     store.read(r) if r.path else None)
    return res


def _floats(frame):
    import polars as pl
    cols = [c for c, t in zip(frame.columns, frame.dtypes) if t == pl.Float64]
    if not cols or frame.height == 0:
        return np.zeros((0,))
    return frame.select(cols).to_numpy().ravel()


def _compare(a: dict, b: dict) -> dict:
    keys = a.keys() == b.keys()
    semantic = keys and all(a[k][0] == b[k][0] for k in a)
    masks, max_abs, bitwise = keys, 0.0, keys
    if keys:
        for k in a:
            fa, fb = a[k][1], b[k][1]
            if fa is None or fb is None:
                masks &= fa is None and fb is None
                continue
            if fa.columns != fb.columns or fa.height != fb.height:
                masks = bitwise = False
                continue
            other = [c for c in fa.columns if fa[c].dtype.is_float() is False]
            masks &= fa.select(other).equals(fb.select(other))
            xa, xb = _floats(fa), _floats(fb)
            masks &= bool(np.array_equal(np.isnan(xa), np.isnan(xb)))
            ok = ~np.isnan(xa)
            if ok.any():
                max_abs = max(max_abs, float(np.max(np.abs(xa[ok] - xb[ok]))))
            bitwise &= frames_identical(fa, fb)
    return {"keys_equal": keys, "semantic_exact": semantic, "masks_equal": masks, "max_abs_diff": max_abs,
            "numeric_tolerance_pass": keys and max_abs <= 1e-9, "bitwise_equal": bitwise, "outputs": len(a)}


def _restart(lab_factory):
    first = lab_factory()
    half = len(first.use_days) // 2
    run_incremental(first, first.use_days[:half])
    second = lab_factory()                                  # fresh objects: nothing kept in memory
    run_incremental(second, second.use_days[half:])


MODES = ("incremental", "restart", "dask_threads_w1", "dask_threads_w4", "dask_threads_w8", "dask_processes_w4")
R11_NOTE = ("Fits always solve the canonical month-block reduction, so physical sharding cannot change the summation "
            "order. bitwise_equal is measured on this machine and backend only; it is not a strict production "
            "approval (O2).")


def _run_mode(mode: str, factory) -> None:
    if mode == "incremental":
        run_incremental(factory())
    elif mode == "restart":
        _restart(factory)
    else:
        workers = int(mode.rsplit("_w", 1)[1])
        seed = {"dask_threads_w1": 11, "dask_threads_w4": 12, "dask_threads_w8": 13, "dask_processes_w4": 14}[mode]
        run_sharded(factory(), workers=workers, shard_days=SHARD_DAYS, seed=seed,
                    scheduler="processes" if "processes" in mode else "threads")


@pytest.mark.acceptance("R11")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.slow
def test_r11_full_incremental_restart_shards(scenario, mode, full_run, ridge_src, ridge_cfg, tmp_path, ridge_evidence):
    """Each run mode against the one full run of its scenario (shared, computed once)."""
    reference = full_run(scenario)
    full = _state(reference.out)
    assert any(k.startswith("ridge:ridge_model") for k in full) or scenario == "invalid"
    out = tmp_path / scenario / mode
    _run_mode(mode, lambda: make_lab(ridge_cfg, ridge_src(scenario), out))
    res = _compare(full, _state(out))
    statuses = sorted({v[0]["status"].value if hasattr(v[0]["status"], "value") else v[0]["status"]
                       for k, v in full.items() if k.startswith("alpha:")})
    ridge_evidence(f"r11_parity_{scenario}_{mode}.json", {f"{scenario}:{mode}": res, f"{scenario}:statuses": statuses,
                                                         "note": R11_NOTE})
    assert res["keys_equal"] and res["semantic_exact"] and res["masks_equal"], (scenario, mode)
    assert res["numeric_tolerance_pass"], (scenario, mode)
    if PROFILE == "tiny" and scenario == "timing" and mode == "incremental":
        assert res["bitwise_equal"] and res["max_abs_diff"] == 0.0


class _CrashAt(OutputStore):
    """Ridge store that dies at one point of its n-th commit (test-only fault)."""

    def __init__(self, root, nth: int, point: str):
        super().__init__(root)
        self.nth, self.point, self.seen = nth, point, 0

    def stage(self, draft, frame):
        self.seen += 1
        self.crash_at = self.point if self.seen == self.nth else None
        return super().stage(draft, frame)


class _CrashBeforeMarker(OutputStore):
    """Ridge store that dies when the first FIT attempt record is staged (pin already published)."""

    def __init__(self, root):
        super().__init__(root)
        self.pin_day = None

    def stage(self, draft, frame):
        if draft.kind == ATTEMPT and draft.diagnostics.get("status") == "FIT" and self.pin_day is None:
            self.pin_day, self.series = draft.diagnostics["attempt_day"], draft.output_group
            raise InjectedCrash("before_attempt_marker")
        return super().stage(draft, frame)


@pytest.mark.acceptance("R12")
@pytest.mark.slow
def test_r12_roundtrip_retry_crash_compaction(full_run, ridge_cfg, tmp_path, ridge_evidence):
    shared = full_run("base")
    shutil.copytree(shared.out, tmp_path / "copy")                      # the shared run stays untouched
    lab = make_lab(ridge_cfg, shared.fixture, tmp_path / "copy")
    eng = lab.engine()
    snap = eng.catalog.snapshot
    k = lab.cfg.k
    # roundtrip: a stored J reads back bit-equal to a recomputation from the same frozen rows
    rec = next(r for r in lab.ridge_store.receipts(STATS) if r.diagnostics["n_used"] > 0)
    t = date.fromisoformat(rec.use_day.split(":")[0])
    from datetime import datetime

    from quant_engine.api import resolve_training_day
    fit_cutoff = datetime.fromisoformat(rec.diagnostics["fit_cutoff"])
    feat_day = lab.calendar.next_td(t, 1)
    need = resolve_training_day(t, "ridge/label", "ridge/weight", eng.catalog, lab.calendar, fit_cutoff,
                                feature_plans=tuple(eng.planner.resolve(n, feat_day) for n in ("l1_pv", "l1_alt")))
    j, n, _ = daily_gram(*lab.training_rows(eng, need, feat_day))
    stored = _contribution_from(lab.ridge_store.read(rec), k)
    assert np.array_equal(stored.j, j) and stored.n_used == n
    # retry: the same artifact again is a no-op, nothing is duplicated
    before = len(lab.ridge_store.receipts())
    again = lab.ridge_store.put_artifact(STATS, rec.output_group, rec.use_day, lab.ridge_store.read(rec),
                                         snapshot=rec.snapshot, diagnostics=rec.diagnostics)
    assert again.commit_seq == rec.commit_seq and len(lab.ridge_store.receipts()) == before
    # crash at artifact boundaries of the fit lane, each trial on a fresh store (after staging / after publishing
    # the n-th artifact): nothing half-written becomes visible, and a plain retry converges to the full result
    full_state = {r.key: lab.ridge_store.read(r) for r in lab.ridge_store.receipts()}
    n_artifacts = len(full_state)
    step = 1 if n_artifacts <= 200 else n_artifacts // 10              # every boundary at tiny, sampled at dev
    crashes = 0

    def converges(out) -> None:
        retry = make_lab(ridge_cfg, lab.fixture, out)
        run_fits(retry, retry.use_days)
        got = {r.key: retry.ridge_store.read(r) for r in retry.ridge_store.receipts()}
        assert got.keys() == full_state.keys()
        assert all(frames_identical(got[k], full_state[k]) for k in got)

    for nth in sample(range(1, n_artifacts + 1, step)):              # large profile: reference_sample points
        for point in ("after_stage", "after_publish"):
            out = tmp_path / f"crash_{nth}_{point}"
            shutil.copytree(lab.out / "alpha", out / "alpha")
            crashing = make_lab(ridge_cfg, lab.fixture, out)
            crashing.ridge_store = _CrashAt(out / "ridge", nth, point)
            with pytest.raises(InjectedCrash):
                run_fits(crashing, crashing.use_days)
            crashes += 1
            for r in OutputStore(out / "ridge").receipts():
                assert r.path is not None and (out / "ridge" / r.path).is_file()
            converges(out)
    # the boundary that matters most: pin published, attempt record (commit marker) not yet written
    out = tmp_path / "crash_before_marker"
    shutil.copytree(lab.out / "alpha", out / "alpha")
    marker = make_lab(ridge_cfg, lab.fixture, out)
    marker.ridge_store = _CrashBeforeMarker(out / "ridge")
    with pytest.raises(InjectedCrash):
        run_fits(marker, marker.use_days)
    pin_day = marker.ridge_store.pin_day
    visible = OutputStore(out / "ridge")
    assert any(r.kind == PIN and r.use_day == pin_day for r in visible.receipts())
    assert not any(r.kind == ATTEMPT and r.use_day.endswith("@" + pin_day) for r in visible.receipts())
    with pytest.raises(RuntimeError):                                   # infer refuses, never guesses a model
        make_lab(ridge_cfg, lab.fixture, out).engine().book.model_for(marker.ridge_store.series, date.fromisoformat(pin_day))
    converges(out)
    # compaction: a month pack replaces exactly its daily keys; a stale pack is ignored, never double counted
    ck = checkpoints(lab, "expanding_lam1")[-1]
    keys = ckpt_keys(lab, ck)
    items = [_contribution_from(lab.ridge_store.read(lab.ridge_store.receipt(lab.cfg.spec_id, key, snap, STATS)), k)
             for key in keys]
    month = items[0].day[:7]
    month_keys = [c.key for c in items if c.day[:7] == month]
    plain = canonical_reduce(items, k)
    lab.compact_month(month, month_keys, snap)
    packed = canonical_reduce(items, k, packs=lab.packs(snap))
    stale = canonical_reduce(items, k, packs={month: (tuple(month_keys[:-1]), np.zeros((k + 2, k + 2)))})
    assert np.array_equal(plain, packed) and np.array_equal(plain, stale)
    assert np.array_equal(plain, ckpt_j(lab, ck))
    ridge_evidence("r12_roundtrip.json", {"roundtrip_key": rec.use_day, "retry_receipts": [before, before],
                                          "crash_points": ["after_stage", "after_publish"], "crashes": crashes,
                                          "fit_lane_artifacts": n_artifacts, "boundary_step": step,
                                          "crash_between_pin_and_marker": pin_day, "retry_artifacts_equal": len(full_state),
                                          "pack_month": month,
                                          "pack_days": len(month_keys), "used_days": len(used_days(lab, ck))})


def test_ridge_sharded_respects_shard_and_block_bounds(mock_root, tmp_path, monkeypatch):
    """Ridge Dask workers preload, stage and commit per bounded shard/block rather than flattening all shards."""
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "base")
    lab = RidgeLab(src, tmp_path / "shd", cfg.profile, cfg.series)

    preload_lens: list[int] = []
    alpha_batch_lens: list[int] = []
    orig_prep = Engine.prepare_block
    orig_commit_batch = OutputStore.commit_batch

    def spy_prep(self, days, names=None):
        preload_lens.append(len(days))
        return orig_prep(self, days, names)

    def spy_commit(self, staged_list, *, fsync_files=False):
        if self.root.name == "alpha" and staged_list:
            alpha_batch_lens.append(len(staged_list))
        return orig_commit_batch(self, staged_list, fsync_files=fsync_files)

    monkeypatch.setattr(Engine, "prepare_block", spy_prep)
    monkeypatch.setattr(OutputStore, "commit_batch", spy_commit)

    detail = run_sharded(lab, workers=2, shard_days=2, seed=7, scheduler="threads")
    assert len(detail["blocks"]) == 8
    assert len(preload_lens) == 8 and max(preload_lens) <= 2
    # 2 days x 2 L1 groups = 4 outputs max; 2 days x 3 upper groups = 6 outputs max.
    assert alpha_batch_lens and max(alpha_batch_lens) <= 6
