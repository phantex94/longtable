"""T-10..T-14: future perturbation, calendars/timezones, full/incremental parity, commit safety, labels."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from quant_engine.api import (AlphaSpec, Calendar, Catalog, Dag, OutputStore, Reason, Refusal, Status,
                              frames_identical, read_partition, resolve_training_day, run_use_day)
from quant_engine.storage import InjectedCrash

from .. import fixtures as fx
from ..toy_ops import COPY, LINCOMB, barra_l1, engine, registry, ridge_dag

VOLATILE = ("commit_seq", "path")


def _features(eng, use_day):
    return tuple(eng.planner.resolve(n, use_day) for n in ("l1_pv", "l1_alt"))


def _semantic(receipt) -> dict:
    return {k: v for k, v in asdict(receipt).items() if k not in VOLATILE}


def _store_state(store: OutputStore) -> dict:
    return {r.key: r for r in store.receipts()}


# ---------------------------------------------------------------- T-10
def _perturb_from(root, first_day: date) -> int:
    """Shift every float value of partitions with file_day >= first_day (DI day and future)."""
    touched = 0
    for line in fx.manifest(root):
        if line["status"] == "committed" and date.fromisoformat(line["file_day"]) >= first_day:
            path = root / line["path"]
            frame = pl.read_parquet(path)
            floats = [c for c, t in zip(frame.columns, frame.dtypes) if t.is_float()]
            frame.with_columns([pl.col(c) + 100.0 for c in floats]).write_parquet(path)
            touched += 1
    return touched


@pytest.mark.acceptance("T-10")
def test_t10_future_and_revision_perturbation(mock_root, tmp_path):
    src = mock_root("ridge", "base")
    S = fx.sessions(src)
    di = S[5]
    clean = fx.copy_fixture(src, tmp_path / "a" / "fx")
    dirty = fx.copy_fixture(src, tmp_path / "b" / "fx")   # same folder name -> same snapshot label
    assert _perturb_from(dirty, di) > 0
    pv3 = fx.read_raw(dirty, "ridge/raw/pv", S[3])
    fx.write_partition(dirty, "ridge/raw/pv", S[3], {"instrument_id": pv3["instrument_id"].to_list(),
                                                    "alpha_000": (pv3["alpha_000"] + 50).to_list()},
                       f"{S[6].isoformat()}T12:00:00+08:00", revision="r9")
    lab1 = fx.read_raw(dirty, "ridge/label", S[1])
    fx.write_partition(dirty, "ridge/label", S[1], {"instrument_id": lab1["instrument_id"].to_list(),
                                                   "y": (lab1["y"] * 3).to_list()},
                       f"{S[6].isoformat()}T18:00:00+08:00", revision="r9", sample_day=True)
    outs = []
    for root in (clean, dirty):
        eng = engine(root, root.parent / "out", ridge_dag(registry()))
        for d in S[1:6]:
            run_use_day(eng, d)
        cut = eng.calendar.cutoff(di)
        needs = [resolve_training_day(S[t], "ridge/label", "ridge/weight", eng.catalog, eng.calendar, cut,
                                      feature_plans=_features(eng, S[t + 1])) for t in range(1, 4)]
        outs.append((eng, needs))
    (ea, na), (eb, nb) = outs
    sa, sb = _store_state(ea.store), _store_state(eb.store)
    assert sa.keys() == sb.keys() and len(sa) == 5 * 5
    for key in sa:
        assert _semantic(sa[key]) == _semantic(sb[key])
        if sa[key].path:
            assert frames_identical(ea.store.read(sa[key]), eb.store.read(sb[key]))
    assert [(n.status, n.label and n.label.snapshot_id) for n in na] == \
        [(n.status, n.label and n.label.snapshot_id) for n in nb]



# ---------------------------------------------------------------- T-11
@pytest.mark.acceptance("T-11")
def test_t11_holiday_year_and_timezone(mock_root, tmp_path):
    days = [date(2020, 12, 28), date(2020, 12, 29), date(2020, 12, 30), date(2020, 12, 31),
            date(2021, 1, 4), date(2021, 1, 5)]            # 2021-01-01 declared holiday, weekend skipped
    reg = registry()
    spec = AlphaSpec("w", "L1", 1, (reg.spec("barra/weight", ("w",)),), (), ("w",), COPY,
                     (("source", "barra/weight"), ("width", 1)))
    results = {}
    for label, stamp in (("utc_before", "2021-01-04T00:20:00+00:00"), ("jst_after", "2021-01-04T09:40:00+09:00")):
        root = tmp_path / label
        fx.custom_calendar(root, days)
        for d in days:
            avail = stamp if d == date(2020, 12, 31) else f"{d.isoformat()}T18:00:00+08:00"
            fx.write_partition(root, "barra/weight", d, {"instrument_id": [1, 2, 3], "w": [1.0, 2.0, d.day]}, avail)
        eng = engine(root, root / "out", Dag((spec,)))
        results[label] = eng.run("w", date(2021, 1, 4))
        plan = eng.planner.resolve("w", date(2021, 1, 4))
        assert plan.data_day == date(2020, 12, 31)                       # not 2021-01-03 or 2021-01-01
        assert plan.cutoff.isoformat() == "2021-01-04T08:30:00+08:00"
        assert eng.calendar.next_td(date(2020, 12, 31)) == date(2021, 1, 4)
    assert results["utc_before"].status == Status.FRESH                  # 08:20 +08:00 <= cutoff
    assert results["jst_after"].status == Status.FALLBACK                # 08:40 +08:00 > cutoff
    assert results["jst_after"].fallback_reason == Reason.NOT_AVAILABLE_AT_CUTOFF.value
    # synthetic holiday 2020-01-20 in the mock calendar
    src = mock_root("barra", "base")
    cal = Calendar.from_json(src / "calendar.json")
    assert cal.prev_td(date(2020, 1, 21), 1) == date(2020, 1, 17)
    with pytest.raises(Refusal):
        cal.cutoff(date(2020, 1, 20))
    from quant_engine.api import parse_time
    with pytest.raises(Refusal):
        parse_time("2020-01-02T18:00:00")


# ---------------------------------------------------------------- T-12
def _dags():
    reg = registry()
    l2 = AlphaSpec("barra_l2", "L2", 0, (), ("barra_l1",), ("s",), LINCOMB,
                   (("parents", ("barra_l1",)), ("coef", (1.0, 1.0))))
    return {("barra", "timing"): Dag((barra_l1(reg), barra_l1(reg, name="barra_roll", lookback=2))),
            ("ridge", "timing"): ridge_dag(reg),
            ("barra", "invalid"): Dag((barra_l1(reg), l2))}


def _run_full(src, store, dag, days):
    eng = engine(src, store, dag)
    for d in days:
        run_use_day(eng, d)
    return eng.store


def _run_incremental(src, store, dag, days):
    for d in days:
        run_use_day(engine(src, store, dag), d)
    return OutputStore(store)


def _run_restart(src, store, dag, days):
    k = len(days) // 2
    eng = engine(src, store, dag)
    for d in days[:k]:
        run_use_day(eng, d)
    with pytest.raises(InjectedCrash):
        run_use_day(engine(src, store, dag, crash_at="after_stage"), days[k])
    eng = engine(src, store, dag)
    for d in days:
        run_use_day(eng, d)
    return eng.store


def _run_shuffled(src, store, dag, days):
    blocks = [days[i:i + 3] for i in range(0, len(days), 3)]
    random.Random(20261217).shuffle(blocks)
    for block in blocks:
        eng = engine(src, store, dag)
        for d in reversed(block):
            run_use_day(eng, d)
    return OutputStore(store)


@pytest.mark.acceptance("T-12")
def test_t12_full_incremental_restart_shuffled(mock_root, tmp_path, evidence):
    report = {}
    for (case, scenario), dag in _dags().items():
        src = mock_root(case, scenario)
        case = f"{case}_{scenario}"
        days = fx.sessions(src)[0:17 if case.startswith("ridge") else 9]
        full = _state_frames(_run_full(src, tmp_path / case / "full", dag, days))
        for mode, runner in (("incremental", _run_incremental), ("restart", _run_restart),
                             ("shuffled", _run_shuffled)):
            other = _state_frames(runner(src, tmp_path / case / mode, dag, days))
            keys_equal = full.keys() == other.keys()
            semantic = keys_equal and all(_semantic(full[k][0]) == _semantic(other[k][0]) for k in full)
            masks = keys_equal and all(_mask(full[k][1]) == _mask(other[k][1]) for k in full)
            max_abs = max([_max_abs(full[k][1], other[k][1]) for k in full] or [0.0]) if keys_equal else None
            bitwise = keys_equal and all(_bits(full[k][1], other[k][1]) for k in full)
            report[f"{case}:{mode}"] = {"outputs": len(full), "keys_equal": keys_equal, "semantic_exact": semantic,
                                        "masks_equal": masks, "max_abs_diff": max_abs,
                                        "numeric_tolerance_pass": max_abs is not None and max_abs <= 1e-12,
                                        "bitwise_equal": bitwise}
            assert keys_equal and semantic and masks
            assert np.isfinite(max_abs) and max_abs <= 1e-12
        statuses = sorted({r.status.value for r, _ in full.values()})
        report[f"{case}:statuses"] = statuses
        assert "FALLBACK" in statuses  # the parity covers degraded days, not only fresh ones
        if scenario == "invalid":
            assert "QUARANTINED" in statuses
    report["note"] = ("bitwise_equal is measured on the toy operator path only; it is not a strict "
                      "production bitwise approval for Barra/Ridge kernels (O2).")
    (evidence / "parity.json").write_text(json.dumps(report, indent=2))


def _state_frames(store: OutputStore) -> dict:
    receipts = store.receipts()
    events = [json.loads(line) for line in (store.root / "fallback.jsonl").read_text().splitlines()]
    assert [(e["commit_seq"], e["output_group"], e["requested_di"], e["snapshot"]) for e in events] == [
        (r.commit_seq, r.output_group, r.requested_di, r.snapshot) for r in receipts if r.status == Status.FALLBACK]
    return {r.key: (r, store.read(r) if r.path else None) for r in receipts}


def _mask(frame):
    if frame is None:
        return None
    return (frame["instrument_id"].to_list(),
            {c: frame[c].is_nan().to_list() for c in frame.columns if frame[c].dtype == pl.Float64})


def _max_abs(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    cols = [c for c in a.columns if a[c].dtype == pl.Float64]
    if not cols or a.height == 0:
        return 0.0
    x, y = a.select(cols).to_numpy(), b.select(cols).to_numpy()
    both = ~np.isnan(x) & ~np.isnan(y)
    return float(np.max(np.abs(x[both] - y[both]), initial=0.0))


def _bits(a, b):
    return (a is None and b is None) or (a is not None and b is not None and frames_identical(a, b))


# ---------------------------------------------------------------- T-13
@pytest.mark.acceptance("T-13")
def test_t13_half_write_retry_and_cache_eviction(mock_root, tmp_path):
    src = mock_root("barra", "timing")
    S = fx.sessions(src)
    dag = Dag((barra_l1(registry()),))
    store = tmp_path / "out"
    with pytest.raises(InjectedCrash):
        engine(src, store, dag, crash_at="after_stage").run("barra_l1", S[2])
    assert OutputStore(store).receipts() == [] and list((store / "_staging").iterdir())
    with pytest.raises(InjectedCrash):
        engine(src, store, dag, crash_at="after_publish").run("barra_l1", S[2])
    orphan = next(store.rglob("commit*.parquet"))
    orphan_bytes = orphan.read_bytes()
    assert OutputStore(store).receipts() == []                     # published file without receipt is invisible
    eng = engine(src, store, dag)
    first = eng.run("barra_l1", S[2])
    assert first.status == Status.FRESH and first.path != orphan.relative_to(store).as_posix()
    assert orphan.read_bytes() == orphan_bytes                     # orphan never overwritten
    lines = len(eng.store.receipts())
    again = engine(src, store, dag).run("barra_l1", S[2])
    assert again == first and len(eng.store.receipts()) == lines   # idempotent retry, no duplicate
    # a different payload under the same key is refused; the committed version stays
    frame = eng.store.read(first).with_columns(pl.col("a0") + 1.0)
    with pytest.raises(Refusal) as err:
        eng.store.commit(eng.store.stage(first, frame))
    assert err.value.reason == Reason.CONTENT_CONFLICT
    assert frames_identical(eng.store.read(first), eng.store.read(eng.store.receipt("barra_l1", S[2].isoformat(), first.snapshot)))
    # cache eviction: a fresh catalog (integrity memo cleared) in a new store gives identical outputs
    eng2 = engine(src, tmp_path / "out2", dag)
    second = eng2.run("barra_l1", S[2])
    assert _semantic(second) == _semantic(first)
    assert frames_identical(eng2.store.read(second), eng.store.read(first))
    # a changed operator version never reuses the old receipt silently
    newer = Dag((replace(barra_l1(registry()), operator=replace(COPY, version="2")),))
    with pytest.raises(Refusal) as err:
        engine(src, store, newer).run("barra_l1", S[2])
    assert err.value.reason == Reason.CONTENT_CONFLICT
    # a writer that died mid-append leaves a torn line: invisible, and the next commit starts clean
    with (store / "receipts.jsonl").open("a") as handle:
        handle.write('{"output_group": "barra_l1", "use_d')
    assert [r.key for r in OutputStore(store).receipts()] == [first.key]
    third = engine(src, store, dag).run("barra_l1", S[5])
    assert third.status == Status.FRESH
    assert [r.key for r in OutputStore(store).receipts()] == [first.key, third.key]


# ---------------------------------------------------------------- T-14
def _contribution(catalog, need, cutoff) -> pl.DataFrame:
    """Toy daily contribution (sum w*y over common valid rows); stands in for J_t."""
    y, _ = read_partition(catalog, need.label, ("y",), cutoff)
    w, _ = read_partition(catalog, need.weight, ("w",), cutoff)
    both = y.join(w, on="instrument_id", how="inner").filter(pl.col("y").is_not_nan() & (pl.col("w") > 0))
    return pl.DataFrame({"n_used": [both.height], "wy": [float((both["w"] * both["y"]).sum())]})


@pytest.mark.acceptance("T-14")
def test_t14_label_maturity_and_revision(mock_root, tmp_path):
    root = fx.copy_fixture(mock_root("ridge", "base"), tmp_path / "fx")
    S = fx.sessions(root)
    # label of sample S[5] is scheduled S[7] 18:00 (gap 2) but actually arrives S[9] 18:00
    fx.edit_line(root, "ridge/label", S[5], available_time=f"{S[9].isoformat()}T18:00:00+08:00")
    lab3 = fx.read_raw(root, "ridge/label", S[3])
    fx.write_partition(root, "ridge/label", S[3], {"instrument_id": lab3["instrument_id"].to_list(),
                                                  "y": (lab3["y"] + 1).to_list()},
                       f"{S[9].isoformat()}T18:00:00+08:00", revision="r1", sample_day=True)
    eng = engine(root, tmp_path / "l1", ridge_dag(registry()))
    catalog, cal = eng.catalog, eng.calendar
    store = OutputStore(tmp_path / "out")
    windows = {}
    for fit_di in (S[8], S[10], S[10]):                  # the repeat is a retry of the same fit
        cut = cal.cutoff(fit_di)
        needs = [resolve_training_day(S[t], "ridge/label", "ridge/weight", catalog, cal, cut,
                                      feature_plans=_features(eng, S[t + 1])) for t in range(1, 8)]
        for need in needs:
            if need.status == Status.FRESH:
                store.put_artifact("daily_contribution", "toy_series", need.contribution_key,
                                   _contribution(catalog, need, cut), snapshot=catalog.snapshot)
        windows[fit_di] = {n.sample_data_day: n for n in needs}
    at8, at10 = windows[S[8]], windows[S[10]]
    # tiny gap=2: label t known S[t+2] 18:00; sample S[5] actually arrives S[9] 18:00 (late)
    assert at8[S[5]].status == Status.EXCLUDED and at8[S[5]].reason == Reason.LABEL_NOT_MATURE
    assert at8[S[4]].status == Status.FRESH and at8[S[6]].status == Status.EXCLUDED
    assert at10[S[5]].status == Status.FRESH
    assert at8[S[3]].label.revision_id == "r0" and at10[S[3]].label.revision_id == "r1"
    ledger = store.receipts("daily_contribution")
    keys = [r.use_day for r in ledger]
    assert len(keys) == len(set(keys))                                # retry added nothing
    assert f"{S[3].isoformat()}:label=r0:weight=r0" in keys           # old version kept
    used = [n.contribution_key for n in at10.values() if n.status == Status.FRESH]
    days = [k.split(":")[0] for k in used]
    assert len(days) == len(set(days))                                # each sample day counted once
    assert f"{S[3].isoformat()}:label=r1:weight=r0" in used
    # a missing label is a data fault with its own reason, not "not mature"
    fx.mark_missing(root, "ridge/label", S[2])
    eng2 = engine(root, tmp_path / "l1b", ridge_dag(registry()))
    gone = resolve_training_day(S[2], "ridge/label", "ridge/weight", eng2.catalog, eng2.calendar,
                                eng2.calendar.cutoff(S[10]), feature_plans=_features(eng2, S[3]))
    assert (gone.status, gone.reason) == (Status.EXCLUDED, Reason.MISSING_PARTITION)
    # plans that were not confirmed by an Engine cannot open the training gate
    from quant_engine.api import resolve_day
    bare = resolve_day(S[3], eng2.dag["l1_pv"], eng2.catalog, eng2.calendar)
    with pytest.raises(Refusal):
        resolve_training_day(S[2], "ridge/label", "ridge/weight", eng2.catalog, eng2.calendar,
                             eng2.calendar.cutoff(S[10]), feature_plans=(bare,))
