"""R02..R10, R14 and the ridge variants of T-09 / T-10 / T-14 on real Parquet fixtures."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, replace
from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from quant_engine.api import OutputStore, Reason, Refusal, Status, frames_identical
from quant_engine.models.ridge import RidgeConfig, RidgeLab, SeriesSpec, load_config, run_sharded
from quant_engine.models.ridge.kernel import SOLVE_RESIDUAL_MAX
from quant_engine.models.ridge.lab import (
    ATTEMPT,
    BLOCK,
    BLOCKED,
    CHECKPOINT,
    L1_ALT,
    L1_PV,
    L3,
    MODEL,
    PIN,
    STATS,
    run_fits,
    run_full,
    run_infer,
    run_l1,
)

from .. import fixtures as fx
from ..fixtures import partition_path
from .conftest import SAMPLE, copy_fixture, full, make_lab, sample
from .helpers import (
    attempts,
    checkpoints,
    ckpt_j,
    ckpt_keys,
    index,
    model_beta,
    oracle_of,
    pins,
    rel_err,
    stats,
    used_days,
)
from .oracle import cutoff

EXP, ROLL = "expanding_lam1", "rolling_lam1"
SPEC_DETAIL = RidgeConfig.spec_detail
GRAM_ATOL, GRAM_RTOL, BETA_ATOL, BETA_RTOL = 1e-8, 1e-10, 1e-9, 1e-9


def _alpha(lab):
    return OutputStore(lab.out / "alpha")


def _l2(lab, series):
    return {r.use_day: r for r in _alpha(lab).receipts() if r.output_group == f"l2_{series}"}


# ---------------------------------------------------------------- R02
@pytest.mark.acceptance("R02")
def test_r02_daily_j_vs_independent_raw(full_run, ridge_evidence):
    rows = []
    for scenario in ("base", "timing"):
        lab = full_run(scenario)
        o = oracle_of(lab)
        for r in sample(stats(lab), SAMPLE * 20):
            i = index(lab, r.use_day.split(":")[0])
            fit_at = datetime.fromisoformat(r.diagnostics["fit_cutoff"])
            ref_j, ref_n = o.gram(i, fit_at)
            got = np.asarray(lab.ridge_store.read(r)["j_flat"][0].to_list()).reshape(ref_j.shape)
            abs_err, rel = rel_err(got, ref_j)
            assert r.diagnostics["n_used"] == ref_n
            assert np.allclose(got, ref_j, atol=GRAM_ATOL, rtol=GRAM_RTOL), r.use_day
            rows.append({"scenario": scenario, "key": r.use_day, "n_used": ref_n, "max_abs_err": abs_err,
                         "max_rel_err": rel})
        # every calendar slot of every window has the same state as the oracle decides independently
        for series in (EXP, ROLL):
            for ck in sample(checkpoints(lab, series)):
                fit_at = datetime.fromisoformat(ck.diagnostics["attempt_day"] + "T08:30:00+08:00")
                used = set(used_days(lab, ck))
                excluded = {e.split(":")[0] for e in ck.diagnostics["excluded"]}
                window = lab.calendar.sessions_between(date.fromisoformat(ck.diagnostics["window_start"]),
                                                       date.fromisoformat(ck.diagnostics["window_end"]))
                for d in window:
                    state = o.day(index(lab, d), fit_at)["state"]
                    assert state == ("use" if d.isoformat() in used else "excluded"), (series, ck.use_day, d)
                    assert d.isoformat() in used ^ excluded
    first = full_run("base")
    assert first.calendar.sessions[0].isoformat() not in {r.use_day.split(":")[0] for r in stats(first)}
    assert rows
    ridge_evidence("r02_daily_j.json", {"tolerance": {"atol": GRAM_ATOL, "rtol": GRAM_RTOL}, "rows": rows,
                                        "reference_sample": SAMPLE or "all",
                                        "max_abs_err": max(r["max_abs_err"] for r in rows),
                                        "max_rel_err": max(r["max_rel_err"] for r in rows)})


# ---------------------------------------------------------------- R03
@pytest.mark.acceptance("R03")
def test_r03_full_raw_ridge_vs_cached_three_lambdas(full_run, ridge_cfg, tmp_path, ridge_evidence):
    base = full_run("base")
    o = oracle_of(base)
    n_stats = len(stats(base))
    sweep = tuple(SeriesSpec("expanding", lam) for lam in (0.1, 1.0, 10.0)) + (SeriesSpec("rolling", 0.1),)
    shutil.copytree(base.out, tmp_path / "sweep")                       # copy: the shared run stays untouched
    lab = make_lab(ridge_cfg, base.fixture, tmp_path / "sweep", series=sweep)   # same J cache must be reused
    run_fits(lab, lab.use_days)
    assert len(stats(lab)) == n_stats                                   # lambda never creates a new J
    rows = []
    for s in sweep:
        for ck in sample(checkpoints(lab, s.name)):
            fit_at = cutoff(date.fromisoformat(ck.diagnostics["attempt_day"]))
            days = [index(lab, d) for d in used_days(lab, ck)]
            ref = o.ridge(days, fit_at, s.lam)
            beta = model_beta(lab, f"{s.name}:{ck.use_day}")
            abs_err, rel = rel_err(beta, ref)
            j = ckpt_j(lab, ck)
            k = lab.cfg.k
            resid = np.linalg.norm((j[:k, :k] + s.lam * np.eye(k)) @ beta - j[:k, k + 1]) / max(
                np.linalg.norm(j[:k, k + 1]), 1.0)
            assert np.allclose(beta, ref, atol=BETA_ATOL, rtol=BETA_RTOL), (s.name, ck.use_day)
            assert resid <= SOLVE_RESIDUAL_MAX
            rows.append({"series": s.name, "anchor": ck.use_day, "beta_max_abs_err": abs_err, "beta_max_rel_err": rel,
                         "solve_relative_residual": float(resid), "train_days": len(days)})
    # predictions: L2 FRESH values vs oracle features x reference beta (provisional 1e-9, O1)
    pred_rows, ref_betas = [], {}
    for series in (EXP, ROLL):
        served = [(d, r) for d, r in _l2(base, series).items() if r.status == Status.FRESH and r.row_count > 0]
        models = sample(sorted({r.model_ref for _, r in served}))
        for day, rec in [x for m in models for x in sample([y for y in served if y[1].model_ref == m], 2)]:
            anchor = rec.model_ref.split(":")[1]
            if rec.model_ref not in ref_betas:
                ck = next(c for c in checkpoints(base, series) if c.use_day == anchor)
                ref_betas[rec.model_ref] = o.ridge([index(base, d) for d in used_days(base, ck)],
                                                   cutoff(date.fromisoformat(ck.diagnostics["attempt_day"])), 1.0)
            ref_beta = ref_betas[rec.model_ref]
            ref = o.prediction(index(base, day), ref_beta)
            got = _alpha(base).read(rec).sort("instrument_id")
            assert got["instrument_id"].to_list() == ref["instrument_id"].to_list()
            g, r = got["pred"].to_numpy(), ref["pred"].to_numpy()
            assert np.array_equal(np.isnan(g), np.isnan(r))
            ok = ~np.isnan(g)
            assert np.allclose(g[ok], r[ok], atol=1e-9, rtol=1e-9)
            pred_rows.append({"series": series, "use_day": day, "max_abs_err": float(np.max(np.abs(g[ok] - r[ok]),
                                                                                            initial=0.0))})
    assert rows and pred_rows
    ridge_evidence("r03_beta_vs_raw.json", {"tolerance": {"beta_atol": BETA_ATOL, "beta_rtol": BETA_RTOL,
                                                          "infer_atol_rtol_provisional": 1e-9},
                                            "stats_before_after_sweep": [n_stats, len(stats(lab))],
                                            "fits": rows, "predictions": pred_rows,
                                            "reference_sample": SAMPLE or "all",
                                            "max_beta_abs_err": max(r["beta_max_abs_err"] for r in rows),
                                            "max_pred_abs_err": max(r["max_abs_err"] for r in pred_rows)})


# ---------------------------------------------------------------- R04 / R05
def _window_report(lab, series):
    out, prev = [], None
    for ck in checkpoints(lab, series):
        used = used_days(lab, ck)
        d = ck.diagnostics
        assert len(used) == len(set(used))
        window = lab.calendar.sessions_between(date.fromisoformat(d["window_start"]), date.fromisoformat(d["window_end"]))
        assert len(used) + len(d["excluded"]) == len(window) == d["calendar_days"]
        keys = ckpt_keys(lab, ck)
        if prev is not None:
            assert sorted(set(keys) - set(prev)) == d["enter"] and sorted(set(prev) - set(keys)) == d["leave"]
        assert d["incremental_drift_max_abs"] <= 1e-8
        out.append({"anchor": ck.use_day, "attempt_day": d["attempt_day"], "window": [d["window_start"], d["window_end"]],
                    "used_days": used, "excluded": d["excluded"], "n_used": d["n_used"], "enter": d["enter"],
                    "leave": d["leave"], "drift": d["incremental_drift_max_abs"]})
        prev = keys
    return out


@pytest.mark.acceptance("R04")
def test_r04_expanding_enter_leave(full_run, ridge_evidence):
    report = {}
    for scenario in ("base", "timing"):
        lab = full_run(scenario)
        rep = _window_report(lab, EXP)
        assert len(rep) >= 2
        for a, b in zip(rep, rep[1:]):
            assert b["window"][0] == a["window"][0] == lab.calendar.sessions[0].isoformat()
            assert b["leave"] == []                                      # expanding never drops a day
            newly = [d for d in b["used_days"] if d > a["window"][1]]
            assert set(newly) <= {k.split(":")[0] for k in b["enter"]}   # previously immature days enter
            c, e = lab.schedule.label_clock(date.fromisoformat(b["anchor"]))
            assert b["window"][1] == e.isoformat() and lab.calendar.index(c) - lab.calendar.index(e) == lab.cfg.gap
        report[scenario] = rep
    ridge_evidence("r04_expanding_windows.json", report)


@pytest.mark.acceptance("R05")
def test_r05_rolling_fifo_and_jump(full_run, ridge_cfg, tmp_path, ridge_evidence):
    lab = full_run("base")
    rep = _window_report(lab, ROLL)
    assert len(rep) >= 2
    L = lab.cfg.rolling_l
    o = oracle_of(lab)
    for r in rep:
        assert lab.calendar.index(date.fromisoformat(r["window"][1])) - lab.calendar.index(
            date.fromisoformat(r["window"][0])) == L - 1
    for r in sample(rep):
        n_ref = sum(o.gram(index(lab, d), cutoff(date.fromisoformat(r["attempt_day"])))[1] for d in r["used_days"])
        assert r["n_used"] == n_ref
    # jump: skip the second rolling anchor; enter/leave by set difference, same beta bits as the full run
    anchors = [date.fromisoformat(r["anchor"]) for r in rep]
    jump = make_lab(ridge_cfg, lab.fixture, tmp_path / "jump", series=(SeriesSpec("rolling", 1.0),))
    run_l1(jump, jump.use_days)
    eng = jump.engine()
    s = jump.series[0]
    for a in (anchors[0], anchors[2] if len(anchors) > 2 else anchors[1]):
        jump.attempt(eng, s, a, a)
    jrep = _window_report(jump, ROLL)
    last = jrep[-1]
    full_last = next(r for r in rep if r["anchor"] == last["anchor"])
    assert last["used_days"] == full_last["used_days"]
    assert np.array_equal(model_beta(jump, f"{ROLL}:{last['anchor']}"), model_beta(lab, f"{ROLL}:{last['anchor']}"))
    ridge_evidence("r05_rolling_windows.json", {"L": L, "full": rep, "jump": jrep})


# ---------------------------------------------------------------- R06 / T-10 model
def _perturb_from(root, first_day: date) -> int:
    """Scale every float of partitions with file_day >= first_day or known after cutoff(first_day)."""
    touched = 0
    limit = cutoff(first_day)
    for line in fx.manifest(root):
        late = datetime.fromisoformat(line["available_time"]) > limit
        if line["status"] == "committed" and (date.fromisoformat(line["file_day"]) >= first_day or late):
            path = root / line["path"]
            frame = pl.read_parquet(path)
            floats = [c for c, t in zip(frame.columns, frame.dtypes) if t.is_float()]
            frame.with_columns([pl.col(c) * 3.0 + 100.0 for c in floats]).write_parquet(path)
            touched += 1
    return touched


def _state_upto(lab, last: date) -> dict:
    out = {}
    for sub in ("alpha", "ridge"):
        store = OutputStore(lab.out / sub)
        for r in store.receipts():
            day = r.diagnostics.get("attempt_day") or r.diagnostics.get("effective_use_day") or r.use_day.split(":")[-1]
            if r.kind in (STATS,):
                day = r.diagnostics["fit_cutoff"][:10]
            if day <= last.isoformat():
                sem = {k: v for k, v in asdict(r).items() if k not in ("commit_seq", "path")}
                out[r.key] = (sem, store.read(r) if r.path else None)
    return out


@pytest.mark.acceptance("R06")
def test_r06_maturity_shift_and_future_perturbation(ridge_src, ridge_cfg, tmp_path, ridge_evidence):
    src = ridge_src("base")
    S = fx.sessions(src)
    probe = make_lab(ridge_cfg, src, tmp_path / "probe")
    anchors = probe.schedule.anchors
    a = anchors[1]
    c, e = probe.schedule.label_clock(a)
    # (1) label of e arrives one minute after cutoff(a): no fit at a, fit on the next DI, pin from then
    late = copy_fixture(src, tmp_path / "late")
    when = cutoff(a).replace(minute=31).isoformat()
    fx.edit_line(late, "ridge/label", e, available_time=when)
    lab = make_lab(ridge_cfg, late, tmp_path / "late_out")
    full(lab)
    att = [x for x in attempts(lab, EXP) if x["anchor"] == a.isoformat()]
    nxt = lab.calendar.next_td(a, 1)
    assert att[0]["status"] == "BLOCKED" and f"{e.isoformat()}:label_not_mature" in att[0]["reasons"]
    assert att[1]["status"] == "FIT" and att[1]["attempt_day"] == nxt.isoformat()
    assert pins(lab, EXP)[nxt.isoformat()] == f"{EXP}:{a.isoformat()}" and a.isoformat() not in pins(lab, EXP)
    l2 = _l2(lab, EXP)
    assert l2[a.isoformat()].status == Status.FALLBACK and l2[a.isoformat()].fallback_reason == "model_not_ready"
    assert l2[a.isoformat()].model_ref == f"{EXP}:{anchors[0].isoformat()}"
    assert l2[nxt.isoformat()].model_ref == f"{EXP}:{a.isoformat()}"
    # boundary: exactly at the cutoff is available (<=)
    edge = copy_fixture(src, tmp_path / "edge")
    fx.edit_line(edge, "ridge/label", e, available_time=cutoff(a).isoformat())
    lab_edge = make_lab(ridge_cfg, edge, tmp_path / "edge_out")
    full(lab_edge)
    assert [x for x in attempts(lab_edge, EXP) if x["anchor"] == a.isoformat()][0]["status"] == "FIT"
    # (2) DI shift: features of sample t come from L1 at next_td(t): pv file t, alt file prev_td(t)
    st = next(r for r in stats(lab_edge) if r.diagnostics["n_used"] > 0)
    t = date.fromisoformat(st.use_day.split(":")[0])
    assert st.diagnostics["feature_use_day"] == lab_edge.calendar.next_td(t, 1).isoformat()
    alt_rec = _alpha(lab_edge).receipt(L1_ALT, st.diagnostics["feature_use_day"], lab_edge.engine().catalog.snapshot)
    alt_day = lab_edge.calendar.prev_td(t, 1).isoformat()
    assert alt_rec.source_file_days["ridge/raw/alt"] == {"first": alt_day, "last": alt_day, "count": 1, "rev": "r0"}
    # (3) future perturbation: raw/label/weight from file day a on, plus a revision known after cutoff(a)
    clean = make_lab(ridge_cfg, copy_fixture(src, tmp_path / "c"), tmp_path / "c_out")
    dirty_root = copy_fixture(src, tmp_path / "d")
    touched = _perturb_from(dirty_root, a)
    old = S[2]
    lab_old = fx.read_raw(dirty_root, "ridge/label", old)
    fx.write_partition(dirty_root, "ridge/label", old, {"instrument_id": lab_old["instrument_id"].to_list(),
                                                       "y": (lab_old["y"] * 5).to_list()},
                       cutoff(a).replace(hour=9).isoformat(), revision="r9", sample_day=True)
    dirty = make_lab(ridge_cfg, dirty_root, tmp_path / "d_out")
    for x in (clean, dirty):
        full(x)
    sa, sb = _state_upto(clean, a), _state_upto(dirty, a)
    assert sa.keys() == sb.keys() and len(sa) > 0
    for k in sa:
        assert sa[k][0] == sb[k][0], k
        if sa[k][1] is not None:
            assert frames_identical(sa[k][1], sb[k][1]), k
    later = [k for k in _state_upto(dirty, S[-1]) if k not in sb]
    ridge_evidence("r06_maturity_perturbation.json", {
        "anchor": a.isoformat(), "label_clock": {"c": c.isoformat(), "e": e.isoformat(), "gap": lab.cfg.gap},
        "late_label_attempts": att[:2], "pin_effective": nxt.isoformat(), "perturbed_partitions": touched,
        "unchanged_artifacts_upto_anchor": len(sa), "changed_or_new_after_anchor": len(later)})


@pytest.mark.acceptance("T-10", variant="model")
def test_t10_model_pin_unchanged(ridge_src, ridge_cfg, tmp_path):
    src = ridge_src("base")
    probe = make_lab(ridge_cfg, src, tmp_path / "p")
    a = probe.schedule.anchors[1]
    clean = make_lab(ridge_cfg, copy_fixture(src, tmp_path / "c"), tmp_path / "c_out")
    dirty_root = copy_fixture(src, tmp_path / "d")
    assert _perturb_from(dirty_root, a) > 0
    dirty = make_lab(ridge_cfg, dirty_root, tmp_path / "d_out")
    for x in (clean, dirty):
        full(x)
    for kind in (MODEL, PIN, CHECKPOINT):
        ra = {r.key: r for r in clean.ridge_store.receipts(kind)}
        rb = {r.key: r for r in dirty.ridge_store.receipts(kind)}
        early = [k for k, r in ra.items() if (r.diagnostics.get("fit_cutoff") or r.diagnostics.get(
            "actual_publish_time") or r.diagnostics.get("attempt_day"))[:10] <= a.isoformat()]
        assert early
        for k in early:
            assert frames_identical(clean.ridge_store.read(ra[k]), dirty.ridge_store.read(rb[k]))


# ---------------------------------------------------------------- R07
@pytest.mark.acceptance("R07")
def test_r07_same_use_day_and_infer_isolation(full_run, ridge_cfg, tmp_path, ridge_evidence):
    base = full_run("base")
    lab = make_lab(ridge_cfg, base.fixture, tmp_path / "iso")
    run_l1(lab, lab.use_days)
    run_fits(lab, lab.use_days)
    t0 = time.perf_counter()
    io = run_infer(lab, lab.use_days)
    infer_ms = (time.perf_counter() - t0) * 1e3
    datasets = {snap.split(":")[0] for snap, _ in io["raw_reads"]}
    assert not datasets & {"ridge/label", "ridge/weight"}               # infer reads no label or weight
    assert set(io["book_reads"]) <= {ATTEMPT, PIN, MODEL}               # ... and no Gram or checkpoint
    snap = lab.engine().catalog.snapshot
    alpha = _alpha(lab)
    checked = 0
    for day, rec in _l2(lab, EXP).items():
        assert rec.parents == [f"{L1_PV}:{day}:FRESH", f"{L1_ALT}:{day}:FRESH"] or rec.status != Status.FRESH
        l3 = alpha.receipt(L3, day, snap)
        assert all(p.split(":")[1] == day for p in l3.parents)
        assert rec.source_file_days == {} and l3.source_file_days == {}
        if rec.status == Status.FRESH and rec.row_count:
            pv = alpha.read(alpha.receipt(L1_PV, day, snap))
            alt = alpha.read(alpha.receipt(L1_ALT, day, snap))
            pv_day = lab.calendar.prev_td(date.fromisoformat(day), 1).isoformat()
            assert alpha.receipt(L1_PV, day, snap).source_file_days["ridge/raw/pv"] == {
                "first": pv_day, "last": pv_day, "count": 1, "rev": "r0"}   # offset applied once, in L1
            x = pv.join(alt, on="instrument_id", how="left").sort("instrument_id")
            xx = x.select(list(lab.cfg.features)).fill_null(np.nan).to_numpy()
            pred = np.where(np.isfinite(xx).all(axis=1), np.nan_to_num(xx) @ model_beta(lab, rec.model_ref), np.nan)
            got = alpha.read(rec).sort("instrument_id")["pred"].to_numpy()
            assert np.array_equal(np.isnan(got), np.isnan(pred)) and np.allclose(got, pred, equal_nan=True,
                                                                                 atol=1e-12)
            checked += 1
    assert checked
    ridge_evidence("r07_infer_isolation.json", {"infer_raw_datasets_read": sorted(datasets),
                                                "infer_label_weight_reads": 0, "book_reads": sorted(set(io["book_reads"])),
                                                "infer_days": len(lab.use_days), "infer_ms_total": infer_ms,
                                                "l2_days_recomputed": checked})


# ---------------------------------------------------------------- R08 / T-09 model
@pytest.mark.acceptance("R08")
def test_r08_fallback_excluded_from_training(full_run, ridge_evidence):
    lab = full_run("timing")
    S = lab.calendar.sessions
    degraded = {S[i].isoformat() for i in (2, 3, 5)}       # pv missing at 2,3 and late at 5: L1 falls back next day
    seen = {}
    for series in (EXP, ROLL):
        for ck in checkpoints(lab, series):
            used = used_days(lab, ck)
            excluded = {e.split(":")[0]: e.split(":", 1)[1] for e in ck.diagnostics["excluded"]}
            assert not degraded & set(used)
            for d in degraded & set(excluded):
                assert excluded[d] == Reason.FEATURE_DEGRADED.value
            seen[f"{series}:{ck.use_day}"] = {"used": used, "excluded": excluded}
    days = [r.use_day.split(":")[0] for r in stats(lab)]
    revs = [r.use_day for r in stats(lab)]
    assert len(revs) == len(set(revs)) and not degraded & set(days)
    alpha = _alpha(lab)
    pv = {r.use_day: r for r in alpha.receipts() if r.output_group == L1_PV}
    l3 = {r.use_day: r for r in alpha.receipts() if r.output_group == L3}
    l2 = _l2(lab, EXP)
    for i in (3, 4, 6):
        d = S[i].isoformat()
        assert pv[d].status == Status.FALLBACK
        assert l2[d].status in (Status.FALLBACK, Status.UNAVAILABLE) and l2[d].fallback_reason == "parent_degraded"
        assert l3[d].status in (Status.FALLBACK, Status.UNAVAILABLE)
    assert pv[S[7].isoformat()].status == Status.FRESH                   # recovery is fresh
    ridge_evidence("r08_fallback_training.json", {"degraded_sample_days": sorted(degraded), "windows": seen,
                                                  "l2_expanding": {d: [r.status.value, r.fallback_reason,
                                                                       r.fallback_depth, r.resolved_di]
                                                                   for d, r in sorted(l2.items())}})


@pytest.mark.acceptance("T-09", variant="model")
def test_t09_model_training_exclusion(full_run):
    lab = full_run("timing")
    S = lab.calendar.sessions
    used = [d for s in (EXP, ROLL) for ck in checkpoints(lab, s) for d in used_days(lab, ck)]
    assert not {S[2].isoformat(), S[3].isoformat()} & set(used)
    for s in (EXP, ROLL):
        for ck in checkpoints(lab, s):
            days = used_days(lab, ck)
            assert len(days) == len(set(days))


# ---------------------------------------------------------------- R09
@pytest.mark.acceptance("R09")
def test_r09_candidate_vs_pin_and_as_served(full_run, ridge_cfg, tmp_path, ridge_evidence):
    lab = full_run("timing")
    anchors = lab.schedule.anchors
    att = attempts(lab, EXP)
    by_anchor = {}
    for x in att:
        by_anchor.setdefault(x["anchor"], []).append(x)
    report = {}
    for a, xs in by_anchor.items():
        fit = [x for x in xs if x["status"] == "FIT"]
        assert len(fit) <= 1 and all(x["status"] == "BLOCKED" for x in xs[: len(xs) - len(fit)])
        if fit:
            assert pins(lab, EXP)[fit[0]["attempt_day"]] == fit[0]["model_id"]
        report[a] = xs
    l2 = _l2(lab, EXP)
    for a, xs in by_anchor.items():                         # pending days never serve the new candidate
        for x in xs:
            rec = l2[x["attempt_day"]]
            if x["status"] == "BLOCKED":
                assert rec.model_ref != f"{EXP}:{a}"
                assert rec.status != Status.FRESH or rec.model_ref is None
    # as-served replay: a second run over the same store publishes nothing new and changes nothing
    before = [json.dumps(asdict(r), default=str) for r in _alpha(lab).receipts()]
    replay = make_lab(ridge_cfg, lab.fixture, lab.out)
    full(replay)
    assert [json.dumps(asdict(r), default=str) for r in _alpha(lab).receipts()] == before
    # a candidate without a pin is never used: infer fails loudly instead of serving it
    cand = make_lab(ridge_cfg, full_run("base").fixture, tmp_path / "cand", stop_before_pin=True)
    run_l1(cand, cand.use_days)
    eng = cand.engine()
    first = cand.schedule.anchors[0]
    rec = cand.fit_day(eng, cand.series[0], first)
    assert rec["status"] == "CANDIDATE_ONLY"
    assert any(r.use_day == rec["model_id"] for r in cand.ridge_store.receipts(MODEL))
    assert not cand.ridge_store.receipts(PIN)
    with pytest.raises(RuntimeError):
        cand.engine().run(f"l2_{EXP}", first)
    ridge_evidence("r09_candidate_pin.json", {"attempts": report, "pins": pins(lab, EXP),
                                              "l2_model_refs": {d: [r.status.value, r.model_ref] for d, r in
                                                                sorted(l2.items())},
                                              "candidate_without_pin": rec})


# ---------------------------------------------------------------- R10 / T-14 gram
@pytest.mark.acceptance("R10")
def test_r10_revision_feature_order_and_lambda(ridge_src, ridge_cfg, tmp_path, ridge_evidence, monkeypatch):
    src = ridge_src("base")
    root = copy_fixture(src, tmp_path / "rev")
    probe = make_lab(ridge_cfg, root, tmp_path / "probe")
    a1, a2 = probe.schedule.anchors[:2]
    t = probe.schedule.label_clock(a1)[1]                              # in both anchors' windows
    old = fx.read_raw(root, "ridge/label", t)
    known = cutoff(a1).replace(hour=12).isoformat()                    # after a1's fit, before a2's
    fx.write_partition(root, "ridge/label", t, {"instrument_id": old["instrument_id"].to_list(),
                                               "y": (old["y"] + 1.0).to_list()}, known, revision="r1",
                       sample_day=True)
    lab = make_lab(ridge_cfg, root, tmp_path / "out")
    full(lab)
    keys = {r.use_day for r in stats(lab)}
    k_old, k_new = f"{t.isoformat()}:label=r0:weight=r0", f"{t.isoformat()}:label=r1:weight=r0"
    assert {k_old, k_new} <= keys                                       # old version kept, new one added
    ck = {c.use_day: c for c in checkpoints(lab, EXP)}
    d2 = ck[a2.isoformat()].diagnostics
    assert k_new in d2["enter"] and k_old in d2["leave"]                # leave uses the version that entered
    assert d2["incremental_drift_max_abs"] <= 1e-8
    days = [k.split(":")[0] for k in ckpt_keys(lab, ck[a2.isoformat()])]
    assert len(days) == len(set(days))
    # a cached contribution whose feature order differs is refused, never mixed
    hit = stats(lab)[0]
    reordered = property(lambda self: {**SPEC_DETAIL.fget(self), "features": list(reversed(self.features))})
    monkeypatch.setattr(RidgeConfig, "spec_detail", reordered)
    with pytest.raises(Refusal):
        lab.day_input(lab.engine(), date.fromisoformat(hit.use_day.split(":")[0]),
                      datetime.fromisoformat(hit.diagnostics["fit_cutoff"]), compute=True)
    ridge_evidence("r10_versions.json", {"revised_day": t.isoformat(), "revision_known": known,
                                         "anchor2_enter": d2["enter"], "anchor2_leave": d2["leave"],
                                         "drift": d2["incremental_drift_max_abs"]})


@pytest.mark.acceptance("T-14", variant="gram")
def test_t14_gram_enter_leave(ridge_src, ridge_cfg, tmp_path):
    src = ridge_src("base")
    root = copy_fixture(src, tmp_path / "late")
    probe = make_lab(ridge_cfg, root, tmp_path / "probe")
    a1, a2 = probe.schedule.anchors[:2]
    _, e1 = probe.schedule.label_clock(a1)
    fx.edit_line(root, "ridge/label", e1, available_time=cutoff(a2).replace(hour=7).isoformat())
    lab = make_lab(ridge_cfg, root, tmp_path / "out")
    full(lab)
    exp = attempts(lab, EXP)
    first = [x for x in exp if x["anchor"] == a1.isoformat()]
    assert all(x["status"] == "BLOCKED" for x in first)                # immature label never enters
    ck = {c.use_day: c for c in checkpoints(lab, EXP)}
    assert e1.isoformat() in used_days(lab, ck[a2.isoformat()])
    keys = [r.use_day for r in stats(lab)]
    assert len(keys) == len(set(keys))


# ---------------------------------------------------------------- R14
@pytest.mark.acceptance("R14")
def test_r14_read_counts_and_diagnostics(full_run, ridge_cfg, tmp_path, ridge_evidence):
    base = full_run("base")
    o = oracle_of(base)
    rows = []
    for ck in sample(checkpoints(base, EXP)) + sample(checkpoints(base, ROLL)):   # oracle re-reads: sampled at scale
        fit_at = cutoff(date.fromisoformat(ck.diagnostics["attempt_day"]))
        used = used_days(base, ck)
        parts = [o.day(index(base, d), fit_at) for d in used]
        wsum = sum(float(np.sum(p["w"][np.isfinite(p["x"]).all(axis=1) & np.isfinite(p["y"]) & (p["w"] > 0)]))
                   for p in parts)
        j = ckpt_j(base, ck)
        k = base.cfg.k
        assert abs(j[k, k] - wsum) <= 1e-8 * max(1.0, wsum)
        assert ck.diagnostics["n_used"] == sum(o.gram(index(base, d), fit_at)[1] for d in used)
        rows.append({"series": ck.output_group, "anchor": ck.use_day, "train_dates": len(used),
                     "n_used": ck.diagnostics["n_used"], "weight_sum": float(j[k, k])})
    # cold: each label/weight partition of a used day is read once; warm refit: zero raw reads, all cache hits
    cold = make_lab(ridge_cfg, base.fixture, tmp_path / "cold")
    run_l1(cold, cold.use_days)
    eng = cold.engine()
    for d in cold.use_days:
        for s in cold.series:
            cold.fit_day(eng, s, d)
    reads = [snap for snap, purpose in eng.catalog.read_log if purpose in ("train_label", "train_weight")]
    assert len(reads) == len(set(reads)) == 2 * len(stats(cold))
    warm_out = tmp_path / "warm"
    shutil.copytree(cold.out / "alpha", warm_out / "alpha")
    warm_store = OutputStore(warm_out / "ridge")
    for r in stats(cold):                                               # copy only the daily J cache
        warm_store.put_artifact(STATS, r.output_group, r.use_day, cold.ridge_store.read(r), snapshot=r.snapshot,
                                diagnostics=r.diagnostics)
    warm = make_lab(ridge_cfg, base.fixture, warm_out)
    weng = warm.engine()
    t0 = time.perf_counter()
    for d in warm.use_days:
        for s in warm.series:
            warm.fit_day(weng, s, d)
    warm_ms = (time.perf_counter() - t0) * 1e3
    warm_reads = [p for _, p in weng.catalog.read_log if p in ("train_label", "train_weight")]
    used_total = sum(len(used_days(warm, ck)) for s in (EXP, ROLL) for ck in checkpoints(warm, s))
    assert warm_reads == [] and weng.cache_hits == used_total
    for kind in (MODEL,):
        for r in cold.ridge_store.receipts(kind):
            w = warm.ridge_store.receipt(r.output_group, r.use_day, r.snapshot, kind)
            assert frames_identical(cold.ridge_store.read(r), warm.ridge_store.read(w))
    ridge_evidence("r14_diagnostics.json", {"fits": rows, "cold_label_weight_reads": len(reads),
                                            "daily_stats": len(stats(cold)), "warm_raw_reads": 0,
                                            "warm_cache_hits": weng.cache_hits, "warm_fit_ms_all_anchors": warm_ms,
                                            "fit_timings_cold": cold.timings})


def test_ridge_fit_day_cache_respects_requested_day(mock_root, tmp_path):
    """Cached _fit_done must not return a future FIT attempt when fit_day is queried for an earlier BLOCKED day."""
    from quant_engine.models.ridge.lab import ATTEMPT, BLOCKED, FIT
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "timing")
    lab = RidgeLab(src, tmp_path / "out", cfg.profile, cfg.series)
    run_full(lab)
    eng = lab.engine()

    # Find a (series, anchor) that was BLOCKED on an earlier day and FIT on a later day.
    found = None
    for s in lab.series:
        atts = [r.diagnostics for r in lab.ridge_store.receipts(ATTEMPT) if r.output_group == s.name]
        by_anchor: dict[str, list[dict]] = {}
        for a in atts:
            by_anchor.setdefault(a["anchor"], []).append(a)
        for anchor, rows in by_anchor.items():
            blocked = [r for r in rows if r["status"] == BLOCKED]
            fit = [r for r in rows if r["status"] == FIT]
            if blocked and fit:
                found = (s, date.fromisoformat(blocked[0]["attempt_day"]), date.fromisoformat(fit[0]["attempt_day"]))
                break
        if found:
            break
    assert found is not None
    s, early_day, fit_day_later = found
    same_lab_early = lab.fit_day(eng, s, early_day)
    fresh_lab = RidgeLab(src, tmp_path / "out", cfg.profile, cfg.series)
    fresh_early = fresh_lab.fit_day(fresh_lab.engine(), s, early_day)
    assert same_lab_early["status"] == BLOCKED == fresh_early["status"]
    assert same_lab_early["attempt_day"] == early_day.isoformat()
    assert lab.fit_day(eng, s, fit_day_later)["status"] == FIT


def test_day_frames_not_retained_across_standalone_run_or_ridge_fit(mock_root, tmp_path):
    """Standalone Engine.run and on-demand Ridge fitting must not retain finished frames in _day_frames."""
    from quant_engine.models.ridge.lab import L1_PV, run_fits
    cfg = load_config("configs/ridge/tiny.yaml")
    src = mock_root("ridge", "base")

    # 1. Fitting from an empty store with one shared Engine leaves _day_frames and _block_frames empty.
    lab = RidgeLab(src, tmp_path / "fit_only", cfg.profile, cfg.series)
    eng = lab.engine()
    run_fits(lab, lab.use_days, _eng=eng)
    assert len(eng._day_frames) == 0 and len(eng._block_frames) == 0

    # 2. Direct Engine.run across all timing days leaves _day_frames empty.
    src_t = mock_root("ridge", "timing")
    lab_t = RidgeLab(src_t, tmp_path / "direct", cfg.profile, cfg.series)
    eng_t = lab_t.engine()
    for d in lab_t.use_days:
        eng_t.run(L1_PV, d)
    assert len(eng_t._day_frames) == 0 and len(eng_t._block_frames) == 0


@pytest.fixture
def lab(mock_root, tmp_path):
    cfg = load_config("configs/ridge/tiny.yaml")
    fixture = fx.copy_fixture(mock_root("ridge", "base"), tmp_path / "base")
    return RidgeLab(fixture, tmp_path / "out", cfg.profile, cfg.series)


def delay_rows(lab, dataset, sample, until):
    path = partition_path(lab.fixture, dataset, sample)
    when = lab.calendar.cutoff(until).isoformat()
    pl.read_parquet(path).with_columns(pl.lit(when).alias("available_time")).write_parquet(path)


@pytest.mark.parametrize("dataset", ["ridge/label", "ridge/weight"])
@pytest.mark.parametrize("reverse", [False, True])
def test_daily_gram_tracks_visible_rows_in_either_order(lab, dataset, reverse):
    a, b = lab.schedule.anchors[:2]
    t = lab.calendar.sessions[1]
    delay_rows(lab, dataset, t, b)
    days = (b, a) if reverse else (a, b)
    jobs = lab.fit_plan(lab.engine(), (a, b))
    contributions = [lab.day_input(lab.engine(), t, lab.calendar.cutoff(d), compute=True).contribution
                     for d in days]
    assert [c.n_used for c in contributions] == ([4, 0] if reverse else [0, 4])
    assert contributions[0].key != contributions[1].key
    assert {cutoff for sample, cutoff in jobs if sample == t} == {lab.calendar.cutoff(d) for d in days}


def test_empty_windows_block_and_retry_without_publishing(lab):
    first, prior, anchor = lab.schedule.anchors[:3]
    delay_rows(lab, "ridge/label", lab.calendar.sessions[1], prior)
    retry = lab.calendar.next_td(anchor, 1)
    for t in lab.schedule.window("rolling", anchor):
        delay_rows(lab, "ridge/label", t, retry)
    run_full(lab)
    exp, roll = (s.name for s in lab.series)
    assert attempts(lab, exp)[0]["status"] == BLOCKED
    assert str(first) not in pins(lab, exp)
    assert all(r.diagnostics["weight_sum"] > 0 for r in lab.ridge_store.receipts(MODEL))
    assert any(r.diagnostics["n_used"] == 0 for r in lab.ridge_store.receipts(STATS))
    engine = lab.engine()
    assert engine.store.receipt(f"l2_{exp}", str(first), "base").status == Status.UNAVAILABLE
    carried = engine.store.receipt(f"l2_{roll}", str(anchor), "base")
    assert carried.status == Status.FALLBACK and carried.model_ref == pins(lab, roll)[str(prior)]
    assert str(anchor) not in pins(lab, roll)
    assert pins(lab, roll)[str(retry)] == f"{roll}:{anchor}"


def test_window_change_rejects_attempt_and_output_reuse(lab, tmp_path):
    run_full(lab)
    anchor = lab.schedule.anchors[1]
    roll = lab.series[1].name
    short = replace(lab.cfg, rolling_l=2)
    clean = replace(lab, cfg=short, out=tmp_path / "clean")
    run_full(clean)
    counts = [next(r.diagnostics["n_used"] for r in checkpoints(run, roll) if r.use_day == str(anchor))
              for run in (lab, clean)]
    assert counts == [13, 7]
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        run_full(replace(lab, cfg=short))
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        replace(lab, cfg=short).engine().run(f"l2_{roll}", anchor)


def test_single_day_shard_resolves_prior_fallback_origin(lab, mock_root, tmp_path):
    full = replace(lab, fixture=mock_root("ridge", "timing"), snapshot="timing")
    single = replace(full, out=tmp_path / "single")
    day = full.schedule.anchors[1]
    run_full(full)
    run_sharded(single, [day], scheduler="sync", workers=1)
    stores = [x.engine().store for x in (full, single)]
    expected, actual = [s.receipt("l2_expanding_lam1", str(day), "timing") for s in stores]
    assert expected.status == actual.status == Status.FALLBACK
    assert expected.resolved_di == actual.resolved_di == str(lab.calendar.prev_td(day, 1))
    assert expected.model_ref == actual.model_ref
    assert expected.fallback_depth == actual.fallback_depth
    assert frames_identical(stores[0].read(expected), stores[1].read(actual))


def test_unsafe_fit_quarantines_prediction_without_pin(lab):
    alt_day, sample = lab.calendar.sessions[:2]
    for dataset, day, fields in (("ridge/raw/pv", sample, lab.cfg.pv_features),
                                 ("ridge/raw/alt", alt_day, lab.cfg.alt_features),
                                 ("ridge/label", sample, ("y",))):
        path = partition_path(lab.fixture, dataset, day)
        pl.read_parquet(path).with_columns(pl.lit(1e5).alias(f) for f in fields).write_parquet(path)
    anchor = lab.schedule.anchors[0]
    run_full(lab, [d for d in lab.use_days if d <= anchor])
    series = lab.series[0].name
    assert attempts(lab, series)[0]["status"] == BLOCKED
    assert not pins(lab, series)
    receipt = lab.engine().store.receipt(f"l2_{series}", str(anchor), "base")
    assert receipt.status == Status.QUARANTINED and receipt.model_ref is None


def test_negative_visible_weight_without_label_blocks_training(lab):
    t = lab.calendar.sessions[1]
    path = partition_path(lab.fixture, "ridge/weight", t)
    weights = pl.read_parquet(path)
    bad = weights.head(1).with_columns(pl.lit(999, dtype=pl.Int64).alias("instrument_id"), pl.lit(-1.).alias("w"))
    pl.concat([bad, weights.slice(1)]).write_parquet(path)
    day = lab.day_input(lab.engine(), t, lab.calendar.cutoff(lab.schedule.anchors[0]), compute=True)
    assert day.state == BLOCK and "negative_weight" in day.reason
    assert not lab.ridge_store.receipts(STATS)


def test_replay_refuses_changed_training_revision(lab):
    from ..fixtures import write_partition
    anchor = lab.schedule.anchors[0]
    sample = lab.calendar.sessions[1]
    run_full(lab, [anchor])
    write_partition(lab.fixture, "ridge/label", sample, {"instrument_id": [1], "y": [42.]},
                    lab.calendar.cutoff(anchor).isoformat(), revision="r9", sample_day=True)
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        lab.engine().book.model_for(lab.series[0].name, anchor)
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        run_full(lab, [anchor])


def test_retry_keeps_earliest_visible_cutoff_in_shards(lab, tmp_path):
    from quant_engine.eval.access.parity import compare_store

    anchor = lab.schedule.anchors[0]
    retry = lab.calendar.next_td(anchor)
    sample = lab.calendar.sessions[1]
    delay_rows(lab, "ridge/label", sample, retry)
    shard = replace(lab, out=tmp_path / "shard")
    run_full(lab)
    run_sharded(shard, workers=2)
    assert str(retry) in pins(shard, lab.series[0].name)
    assert compare_store(lab.ridge_store.root, shard.ridge_store.root)["bitwise_equal"]
