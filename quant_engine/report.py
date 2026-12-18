"""Merge every profile's case evidence into results/{correctness.csv, timings.csv, run_manifest.json, REPORT.md}.

Only reads evidence files written by the case runs; every number in REPORT.md comes
from them. Profiles absent on disk are reported as not run, never filled in.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .book import READ_MODE_TEXT
from .config import DEFAULT_MODE, ROOT

PROFILES = ("tiny", "dev", "realistic")
ORDER = {"FAIL": 0, "QUARANTINED": 1, "NOT_RUN": 2, "PASS": 3}
CHAIN_NUMERIC_TOL = 1e-9   # Ridge infer tolerance (provisional O1)
STAGE_TEXT = {
    "open": "engine open: registry, manifest parse, calendar, DAG",
    "prepare": "global day request (Engine.prepare_day): one fused scan and one axis for every L1 group of the day",
    "plan": "planner: calendar walk, manifest version choice, fallback decision",
    "preflight": "integrity preflight: Parquet footer row count vs manifest, once per partition",
    "read": "physical partition reads: projected Parquet scans (access layer) and core reads",
    "align": "context build: layouts, key maps, coverage / fill, gathers of each group's block",
    "kernel": "Barra kernel: basis (cached per day), residualize, numeric certificates",
    "frame": "output LongTable frame build",
    "write": "staging Parquet write",
    "verify": "staging read-back and bitwise comparison (publication check)",
    "commit": "single-writer commit: lock, receipt lookup, log line count, rename",
    "fsync": "fsync of staged file, directory and receipts log",
    "receipt_index": "receipts.jsonl incremental parse / lookup",
    "output_read": "reads of committed outputs (parents, carries)",
}
UNMET_GATES = (
    "Strict bitwise production approval: NOT GIVEN (O2). Bitwise equality is measured on this Mac backend "
    "(1 BLAS thread) for full / incremental / restart / Dask runs; cross-machine or multi-thread BLAS bitwise is "
    "not proven.",
    "max_fallback_depth is null in config/lab.json: every receipt carries release_gate "
    "['max_fallback_depth_unset'] (D1); no output is release-approved until a business number is set.",
    "Barra certificates are research-grade (sqrt(n) rounding model, not interval arithmetic; DECISIONS B6/B7); "
    "near-threshold bases above the 80-digit size cap quarantine.",
    "Ridge infer tolerance atol = rtol = 1e-9 is provisional (O1), pending business units.",
    "The prior-design targets (warm quarter merge < 500 ms, ridge solve < 50 ms) are expectations, not SLAs; "
    "the measured values are in the ridge tables.",
)
SWEEP_REPS_NOTE = ("fewer than the 5 of ACCEPTANCE §C: 3 K x 13 cells of a whole L1 -> J_t -> fit -> L2/L3 pipeline "
                   "(machine time); every run is a row of sweep_runs.csv")
BACKFILL_REPS_NOTE = ("fewer than the 5 of ACCEPTANCE §C because each cell rebuilds a whole store and the grid "
                      "has workers x shard sizes cells (machine time); every run is a row in the CSV")
MODEL_NOTE = ("The DevKit asks for GPT-6.3 Astra. This S4 stage (and S0-S3) was built by claude-opus-5-5, "
              "the model the host session declares (O4); no other model was used.")


def _csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _matrix() -> list[dict]:
    return _csv(ROOT / "acceptance" / "test_matrix.csv")


def _template(name: str) -> list[str]:
    with (ROOT / "acceptance" / name).open() as handle:
        return next(csv.reader(handle))


# ----------------------------------------------------------------------------- correctness
def _chain_rows(profile: str, s4: Path) -> list[dict]:
    """Correctness rows of the combined chain (variant chain) and the alpha-book Dask parity (variant book)."""
    rows = []
    ch = _json(s4 / "chain.json")
    snap = f"S4 chain fixture {ch.get('fixture', '')}"
    ev = f"results/s4/{profile}/chain.json"
    if ch:
        par = list(ch["parity"].values()) + [ch["timing_parity"]]
        sem_ok = bool(ch.get("parity_semantic_pass"))
        num_ok = bool(par) and all(
            p.get("max_abs_diff") is not None and p["max_abs_diff"] <= CHAIN_NUMERIC_TOL
            and p.get("numeric_tolerance_pass", True) for p in par
        )
        bit_ok = bool(ch.get("parity_bitwise")) and sem_ok and num_ok
        items = [("T-08", ch["same_planner"]["pass"] and ch.get("ridge_unchanged", {"pass": True})["pass"],
                  "Barra L1 groups + Ridge L1->L2->L3 on one planner/store; parents same use_day; ridge outputs "
                  "bitwise equal to a ridge-only run", None, "", ""),
                 ("T-12", sem_ok and num_ok, "full / incremental / sharded (base) and full / incremental "
                  "(timing) on the combined chain", sem_ok, str(num_ok).lower(), str(bit_ok).lower()),
                 ("T-03", ch["faults"]["pass"] if ch["faults"]["pass"] is not None else "NOT_RUN", "timing scenario: each Barra group FRESH iff its latest alpha "
                  "partition is legal at the cutoff (manifest check independent of the planner); whole group "
                  f"degraded on {ch['faults'].get('degraded_days')} days, empty snapshot FRESH with 0 rows on "
                  f"{ch['faults'].get('empty_fresh_days')} day(s)", None, "", "")]
        for test_id, ok, note, sem_flag, numeric, bitwise in items:
            status = ok if ok == "NOT_RUN" else ("PASS" if ok else "FAIL")
            sem_val = "" if ok == "NOT_RUN" else str(bool(ok if sem_flag is None else sem_flag)).lower()
            rows.append({"test_id": test_id, "variant": "chain", "actual_status": status,
                         "semantic_pass": sem_val, "numeric_pass": numeric, "bitwise_pass": bitwise,
                         "input_snapshot": snap, "evidence": ev, "notes": note})
    par = _json(s4 / "parity.json")
    modes = {k: v for k, v in par.items() if "semantic_exact" in v}
    if modes:
        ok = all(v["semantic_exact"] and v["mask_exact"] and v["receipts"] > 0 for v in modes.values())
        numeric = all(v.get("max_rel_raw") is not None and v["max_rel_raw"] <= 1e-8 and v["max_rel_weighted"] <= 1e-8
                      for v in modes.values())   # ACCEPTANCE §A input-normalised forward errors, as parity_ok
        rows.append({"test_id": "B11", "variant": "book", "actual_status": "PASS" if ok and numeric else "FAIL",
                     "semantic_pass": str(ok).lower(),
                     "numeric_pass": str(numeric).lower(),
                     "bitwise_pass": str(all(v["bitwise_equal"] for k, v in modes.items()
                                             if k.startswith(("daily_", "backfill_")))).lower(),
                     "input_snapshot": "S4 scale fixture (benchmark)", "evidence": f"results/s4/{profile}/parity.json",
                     "notes": f"{len(modes)} comparisons: read modes, Dask daily, fresh process and Dask backfill shards "
                              f"(same kernel path and layout: bitwise column), cross-layout and B0 reference "
                              f"(tolerance only); numeric = ACCEPTANCE §A relative errors <= 1e-8; not a strict "
                              f"approval (O2)"})
    return rows


def _source_manifest_rev(folder: Path, case: str) -> str | None:
    """Git revision recorded in a case evidence folder's manifest (None if absent or unrecorded)."""
    names = ("acceptance_run.json", "bench_manifest.json", "chain.json") if case == "s4" else ("run_manifest.json", "bench_manifest.json")
    for name in names:
        man = _json(folder / name)
        if man.get("git_revision"):
            return str(man["git_revision"])
    return None


def _is_fresh_source(folder: Path, case: str, profile: str, active_sources: set[tuple[str, str]] | None,
                     expected_revision: str | None) -> tuple[bool, str]:
    """True when a case folder belongs to the current run or has a manifest matching `expected_revision`."""
    if active_sources is not None:
        if len(active_sources) == 0:
            return False, "no acceptance steps executed in this run"
        if (case, profile) in active_sources:
            return True, "current_run"
    rev = _source_manifest_rev(folder, case)
    if rev is None:
        return False, "missing manifest git_revision"
    if expected_revision and rev != expected_revision:
        return False, f"manifest revision {rev[:12]} != {expected_revision[:12]}"
    return True, "revision_matched"


def _collect_correctness(results: Path, *, active_sources: set[tuple[str, str]] | None = None,
                         expected_revision: str | None = None) -> tuple[list[dict], list[dict]]:
    """Split on-disk evidence into current-run/verified rows and excluded historical/stale summaries."""
    fields = ["profile", *_template("correctness_template.csv")]
    rows: list[dict] = []
    historical: list[dict] = []

    def add(folder: Path, case: str, profile: str, items: list[dict]) -> None:
        if not items:
            return
        fresh_ok, reason = _is_fresh_source(folder, case, profile, active_sources, expected_revision)
        if fresh_ok:
            rows.extend(items)
        else:
            historical.append({"case": case, "profile": profile, "rows": len(items), "reason": reason,
                               "manifest_revision": _source_manifest_rev(folder, case)})

    for case in ("core", "access"):
        folder = results / case
        add(folder, case, "tiny", [{"profile": "tiny", **r} for r in _csv(folder / "correctness.csv")])
    for case in ("barra", "ridge", "multivalue"):
        for p in PROFILES:
            folder = results / case / p
            add(folder, case, p, [{"profile": p, **r} for r in _csv(folder / "correctness.csv")])
    for p in PROFILES:
        s4 = results / "s4" / p
        add(s4, "s4", p, [{"profile": p, **r} for r in _chain_rows(p, s4)])
        folder = results / "barra" / p
        bm = _json(folder / "bench_manifest.json")
        if bm and not (folder / "correctness.csv").is_file():
            ok = bm.get("numeric_tolerance_pass")
            add(folder, "barra", p, [{"profile": p, "test_id": "B01", "variant": "scale_evidence",
                                      "actual_status": "PASS" if ok else "FAIL", "numeric_pass": str(bool(ok)).lower(),
                                      "relative_weighted_err": f"{bm['max_weighted_err_q_svd']:.3e}",
                                      "relative_raw_err": f"{bm['max_raw_err_q_svd']:.3e}",
                                      "evidence": f"results/barra/{p}/errors_summary.csv ; bench_manifest.json",
                                      "notes": f"evidence run only (no B test suite at this scale): "
                                               f"{bm['columns_published']} published columns vs stored-Q_I SVD and raw WLS"}])
    return [{f: r.get(f, "") for f in fields} for r in rows], historical


def correctness(results: Path, *, active_sources: set[tuple[str, str]] | None = None,
                expected_revision: str | None = None) -> list[dict]:
    rows, _ = _collect_correctness(results, active_sources=active_sources, expected_revision=expected_revision)
    return rows


def _effective_status(row: dict) -> str:
    """A numeric tolerance miss forces FAIL even if semantic/pytest status said PASS."""
    if row.get("numeric_pass") == "false":
        return "FAIL"
    return row["actual_status"]


def mandatory_status(rows: list[dict]) -> list[dict]:
    """One line per test_matrix id: worst status over all variants and profiles."""
    out = []
    for item in _matrix():
        found = [r for r in rows if r["test_id"] == item["id"]]
        status = min((_effective_status(r) for r in found), key=lambda s: ORDER.get(s, 0)) if found else "NOT_RUN"
        out.append({"id": item["id"], "case": item["case"], "status": status, "rows": len(found),
                    "profiles": sorted({r["profile"] for r in found}),
                    "variants": sorted({r["variant"] for r in found})})
    return out


# ----------------------------------------------------------------------------- timings
def _bench_shape(results: Path, profile: str) -> dict:
    text = _json(results / "s4" / profile / "bench_manifest.json").get("config_text", "")
    cfg = yaml.safe_load(text) if text else {}
    lab = json.loads((ROOT / "config" / "lab.json").read_text())
    return {**lab["barra"]["profiles"].get(cfg.get("barra_profile", ""), {}), "seed": lab["barra"]["seed"],
            "threads": cfg.get("threads", "")}


def timings(results: Path) -> list[dict]:
    fields = _template("timings_template.csv") + ["source"]
    rows = []
    for case in ("barra", "ridge"):
        for p in PROFILES:
            for row in _csv(results / case / p / "timings.csv"):
                rows.append({**row, "profile": row.get("profile") or p,
                             "source": f"results/{case}/{p}/timings.csv"})
    for p in PROFILES:
        shape = _bench_shape(results, p)
        for r in _csv(results / "s4" / p / "daily_latency.csv"):
            stages = {k.removesuffix("_ms"): r[k] for k in r if k.endswith("_ms") and r[k] not in ("", "0.0")}
            rows.append({
                "case": "engine_daily_update", "path": f"daily_{r['mode']}", "profile": p, "scenario": "base",
                "repeat": r["repeat"], "seed": shape.get("seed", ""), "n": shape.get("n", ""),
                "r_or_k": shape.get("p", ""), "m": r["alphas"], "coverage": shape.get("coverage", ""),
                "unique_masks": shape.get("mask_groups", ""), "mode": r["mode"], "workers": r["workers"],
                "threads_per_worker": r["threads"], "cold_warm": "new_interpreter" if r["mode"] == "fresh_process"
                else "fresh_engine_os_cache_warm", "basis_prepared": "once_per_day_shared_by_groups",
                "dates": 1, "raw_day_reads": r["partition_reads"],
                "parquet_opens": f"{r['partition_reads']} reads + {r['integrity_checks']} footer checks",
                "scan_ms": r["read_ms"], "align_ms": r["align_ms"],
                "verify_ms": r["verify_ms"], "write_ms": r["write_ms"], "elapsed_ms": r["wall_ms"],
                "logical_bytes_read": r.get("bytes_read", ""),
                "bytes_method": "bytes read through the access layer's counting file object (projected column "
                                "chunks; OS page cache not separated); summed over workers for Dask rows"
                                if r.get("bytes_read") not in ("", None) else "not returned by this mode",
                "peak_rss_per_worker_mb": r.get("worker_peak_rss_mb") or r.get("child_peak_rss_mb") or r.get("peak_rss_mb", ""),
                "peak_rss_aggregate_mb": r.get("aggregate_rss_mb", ""),
                "fallback_count": r["not_fresh"], "output_ref": "work_dir copy (deleted)",
                "snapshot_id": f"scale fixture {r['layout']} history {r['history_days']}",
                "notes": f"groups={r['groups']} layout={r['layout']} history_days={r['history_days']} "
                         f"tasks={r['tasks']} read_mode={r['read_mode']} scheduling_ms={r['scheduling_ms']} "
                         f"driver_peak_rss_mb={r.get('driver_peak_rss_mb', '')} "
                         f"child_peak_rss_mb={r.get('child_peak_rss_mb', '')} stages={json.dumps(stages)}",
                "source": f"results/s4/{p}/daily_latency.csv"})
        for r in _csv(results / "s4" / p / "backfill_scaling.csv"):
            rows.append({"case": "engine_backfill", "path": f"backfill_{r['mode']}", "profile": p,
                         "scenario": "base", "repeat": r["repeat"], "seed": shape.get("seed", ""),
                         "n": shape.get("n", ""), "r_or_k": shape.get("p", ""), "mode": r["mode"],
                         "workers": r["workers"], "threads_per_worker": shape.get("threads", ""),
                         "shard_days": r["shard_days"], "dates": r["days"], "elapsed_ms": r["wall_ms"],
                         "cold_warm": "cold_store_os_cache_warm",
                         "peak_rss_per_worker_mb": r.get("worker_peak_rss_mb", ""),
                         "peak_rss_aggregate_mb": r.get("aggregate_rss_mb", ""),
                         "fallback_count": r["not_fresh"],
                         "parity_pass": r["parity_semantic"], "snapshot_id": f"scale fixture {r['layout']}",
                         "notes": f"groups={r['groups']} group_days={r['group_days']} cluster_start_ms="
                                  f"{r['cluster_start_ms']} driver_peak_rss_mb={r.get('driver_peak_rss_mb', '')} "
                                  f"bitwise={r['parity_bitwise']}",
                         "source": f"results/s4/{p}/backfill_scaling.csv"})
    for p in PROFILES:
        for r in _csv(results / "multivalue" / p / "daily_latency.csv"):
            stages = {k.removesuffix("_ms"): r[k] for k in r if k.endswith("_ms") and r[k] not in ("", "0.0")}
            rows.append({"case": "multivalue_daily_update", "path": f"daily_{r['mode']}", "profile": p,
                         "scenario": "base", "repeat": r["repeat"], "n": r["instruments"], "r_or_k": r["lookback"],
                         "m": r["groups"], "mode": r["mode"], "workers": 1, "threads_per_worker": r["threads"],
                         "cold_warm": "new_interpreter" if r["mode"] == "fresh_process" else "fresh_engine_os_cache_warm",
                         "valid_rows": r["active_rows"], "dates": 1, "raw_day_reads": r["partition_reads"],
                         "parquet_opens": f"{r['partition_reads']} reads + {r['integrity_checks']} footer checks",
                         "logical_bytes_read": r["bytes_read"], "scan_ms": r["read_ms"], "align_ms": r["align_ms"],
                         "verify_ms": r["verify_ms"], "write_ms": r["write_ms"], "elapsed_ms": r["wall_ms"],
                         "peak_rss_per_worker_mb": r["peak_rss_mb"], "fallback_count": r["not_fresh"],
                         "snapshot_id": f"mock/tc04.py {p}, history {r['history_days']} use days",
                         "notes": f"day={r['day']} staleness_days={r['staleness_days']} stages={json.dumps(stages)}",
                         "source": f"results/multivalue/{p}/daily_latency.csv"})
    for p in PROFILES:
        for r in _csv(results / "ridge_sweep" / p / "sweep_runs.csv"):
            is_proc = r["scheduler"] == "processes"
            worker_rss = r.get("peak_rss_children_mb", "") if is_proc else r.get("peak_rss_mb", "")
            agg_rss = "" if is_proc else r.get("peak_rss_mb", "")
            sem_s, num_s = r.get("parity_semantic", ""), r.get("parity_numeric", "")
            par_pass = "" if sem_s == "" else str(sem_s == "True" and num_s in ("", "True")).lower()
            rows.append({"case": "ridge_k_sweep", "path": f"sweep_{r['scheduler']}", "profile": p, "scenario": "base",
                         "repeat": r["repeat"], "n": r["n"], "r_or_k": r["k"], "mode": r["scheduler"],
                         "workers": r["workers"], "threads_per_worker": r["polars_threads"],
                         "shard_days": r["shard_days"], "dates": r["days"], "elapsed_ms": r["wall_ms"],
                         "scan_ms": r["l1_ms"], "gram_ms": r["prepare_ms"], "solve_ms": r["fit_ms"],
                         "infer_ms": r["infer_ms"], "cold_warm": "cold_store_os_cache_warm",
                         "peak_rss_per_worker_mb": worker_rss, "peak_rss_aggregate_mb": agg_rss,
                         "parity_pass": par_pass,
                         "notes": f"lanes: l1 {r['l1_ms']} plan {r['plan_ms']} prepare {r['prepare_ms']} fit {r['fit_ms']} "
                                  f"infer {r['infer_ms']} ms; fits {r['fits']}; statuses {r['statuses']}; blas {r['blas']}; "
                                  f"driver_peak_rss_mb={r['peak_rss_mb']}; children_peak_rss_mb={r['peak_rss_children_mb']}; "
                                  f"numeric={num_s}; bitwise={r['parity_bitwise']}",
                         "source": f"results/ridge_sweep/{p}/sweep_runs.csv"})
    return [{f: r.get(f, "") for f in fields} for r in rows]


# ----------------------------------------------------------------------------- manifest
def _git() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() or None


def manifest(results: Path, rows: list[dict], status: list[dict]) -> dict:
    from .utils.environment import environment
    out = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    lab = json.loads((ROOT / "config" / "lab.json").read_text())
    runs = {p: _json(results / "s4" / p / "acceptance_run.json") for p in PROFILES}
    runs = {p: r for p, r in runs.items() if r}
    case_manifests = {f"{c}/{p}": _json(results / c / p / "run_manifest.json")
                      for c in ("core", "barra", "ridge") for p in ("",) + PROFILES
                      if (results / c / p / "run_manifest.json").is_file()}
    chains = {p: _json(results / "s4" / p / "chain.json") for p in PROFILES}
    benches = {p: _json(results / "s4" / p / "bench_manifest.json") for p in PROFILES}
    semantic = all(r["actual_status"] == "PASS" for r in rows if r["actual_status"] != "NOT_RUN") and \
        all(s["status"] == "PASS" for s in status)
    numeric = [r["numeric_pass"] for r in rows if r["numeric_pass"]]
    bitwise = [r["bitwise_pass"] for r in rows if r["bitwise_pass"]]
    now = datetime.now(timezone.utc)
    out.update(
        run_id=f"acceptance-merge-{now.strftime('%Y%m%dT%H%M%SZ')}", timestamp=now.isoformat(),
        model_used_if_host_verified="claude-opus-5-5 (declared by the host session; DevKit requested GPT-6.3 Astra)",
        git_revision=_git(), environment={**environment(), "worker_threads": 1,
                                          "thread_env": {k: os.environ.get(k) for k in
                                                         ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS")}},
        seed={"barra": lab["barra"]["seed"], "ridge": lab["ridge"]["seed"]},
        scenario=["base", "timing", "invalid", "barra mask cases and coverage sweep (configs/barra)"],
        profile=sorted(runs), config_ref=sorted({r["config"] for r in runs.values()}),
        input_snapshot_ref="mock/generate.py fixtures and quant_engine/scale.py scale fixtures (seeds unchanged), "
                           "rebuilt under data/ (gitignored)",
        commands=[r["command"] for r in runs.values()],
        correctness_csv="results/correctness.csv", timings_csv="results/timings.csv",
        semantic_exact="PASS" if semantic else "FAIL",
        numeric_tolerance="PASS" if numeric and all(v == "true" for v in numeric) else "FAIL",
        bitwise_strict=("NOT_APPROVED (measured bitwise equal on this backend in "
                        f"{bitwise.count('true')}/{len(bitwise)} rows; O2)"),
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] not in ("PASS",)],
        performance_target_comparison="see REPORT.md (measured; prior-design targets are not SLAs)",
        stop_reason=_stop_reason(runs), notes=MODEL_NOTE)
    out["profiles"] = runs
    out["case_manifests"] = {k: {f: v.get(f) for f in ("run_id", "commands", "semantic_exact", "numeric_tolerance",
                                                        "bitwise_strict", "stop_reason")}
                             for k, v in case_manifests.items()}
    out["fallbacks_and_statuses"] = {p: {"chain_base": c.get("status_counts"), "chain_timing":
                                         c.get("timing_status_counts")} for p, c in chains.items() if c}
    out["cache_state"] = {"daily_update": "fresh engine per run (process caches cold), OS page cache warm; "
                                          "fresh_process rows add a new interpreter",
                          "barra_ridge_cases": "see case manifests"}
    out["scale"] = {p: {"fixture_days": b.get("fixture_days"), "headline_layout": b.get("headline_layout"),
                        "skipped": b.get("skipped")} for p, b in benches.items() if b}
    return out


def _stop_reason(runs: dict) -> str:
    missing = [p for p in PROFILES if p not in runs]
    text = "full_scale (2520 days x 3000 x 400 Barra) not run: see REPORT.md 'Scale reached'."
    return text + (f" Profiles without an acceptance run: {missing}." if missing else "")


# ----------------------------------------------------------------------------- report
def _table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_no measured rows_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n" for r in rows)


def _f(v, digits=1) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _headline(results: Path) -> str:
    out = []
    for p in reversed(PROFILES):     # largest scale first
        summary = _csv(results / "s4" / p / "daily_summary.csv")
        bench = _json(results / "s4" / p / "bench_manifest.json")
        if not summary:
            continue
        head = bench["headline_layout"]
        cfg = yaml.safe_load(bench["config_text"])
        shape = _bench_shape(results, p)
        rows = [s for s in summary if s["layout"] == head]
        alphas = int(head.split("x")[0]) * int(head.split("x")[1])
        out.append(f"\n### {p}: {head.split('x')[0]} output groups x {head.split('x')[1]} alphas = {alphas} alphas, "
                   f"Barra `{cfg['barra_profile']}` density (N={shape.get('n')}, p={shape.get('p')}, "
                   f"{shape.get('mask_groups')} masks, coverage {shape.get('coverage')}), path {cfg['path']}, "
                   f"{cfg['threads']} BLAS thread(s)\n\n")
        table = []
        for s in rows:
            how = {"single": "single process", "fresh_process": "single process, new interpreter (CLI)",
                   "dask": f"Dask {s['workers']} workers, {s['tasks']} tasks"}[s["mode"]]
            if s["mode"] == "single":
                how += f", read mode `{s['read_mode']}`"
            table.append({"configuration": how, "history days": s["history_days"],
                          "P50 ms": _f(s["wall_ms_p50"]), "P95 ms": _f(s["wall_ms_p95"]),
                          "ms per group": _f(s["per_group_ms_p50"], 2), "reps": s["repetitions"],
                          "scheduling ms (P50)": _f(s["scheduling_ms_p50"]) if s["scheduling_ms_p50"] else "",
                          "cluster start ms": _f(s["cluster_start_ms"], 0) if s["cluster_start_ms"] else ""})
        out.append(_table(table, ["configuration", "history days", "P50 ms", "P95 ms", "ms per group", "reps",
                                  "scheduling ms (P50)", "cluster start ms"]))
        h0 = str(cfg["history_days"][0])        # Dask and fresh-process rows run at this history
        base = next((s for s in rows if s["mode"] == "single" and s["read_mode"] == DEFAULT_MODE
                     and s["history_days"] == h0), None)
        baseline, control = _per_alpha(summary, h0, "independent"), _per_alpha(summary, h0, DEFAULT_MODE)
        if baseline:
            parity = _json(results / "s4" / p / "parity.json")
            label = f"{baseline['layout']}-h{h0}"
            out.append(f"\nPer-alpha independent baseline: layout {baseline['layout']} (one alpha per output group, "
                       f"same {alphas} alphas), read mode `independent` (every alpha reads and key-matches its own "
                       f"sources): P50 {_f(baseline['wall_ms_p50'])} ms, P95 {_f(baseline['wall_ms_p95'])} ms, "
                       f"{baseline['partition_reads']} partition opens, {baseline['commits']} commits, history {h0} "
                       f"({_parity_text(parity, f'daily_{label}_single-independent')} vs the same layout with "
                       f"`{DEFAULT_MODE}`)."
                       + (f" Matched control, same layout and commits with `{DEFAULT_MODE}`: P50 "
                          f"{_f(control['wall_ms_p50'])} ms, {control['partition_reads']} opens (isolates the read "
                          f"mode)." if control else "")
                       + (f" Headline layout {head} with `{DEFAULT_MODE}`: P50 {_f(base['wall_ms_p50'])} ms, "
                          f"{base['partition_reads']} opens, {base['commits']} commits. Per-alpha values of the two "
                          f"layouts: {_parity_text(parity, _layout_key(parity, baseline['layout'], head))}."
                          if base and baseline["layout"] != head else "") + "\n")
            ref = parity.get(f"reference_B0_vs_{head}-h{h0}_single-{DEFAULT_MODE}")
            if ref:
                out.append(f"\nIndependent reference (B0, raw SX_I SVD per alpha, same day): max column relative error "
                           f"raw {ref['max_rel_raw']:.2g}, weighted {ref['max_rel_weighted']:.2g} (budget 1e-8), keys "
                           f"and masks exact: {ref['semantic_exact'] and ref['mask_exact']}.\n")
        if base:
            wall = float(base["wall_ms_p50"])
            stages = [(k.removesuffix("_ms_p50"), float(base[k])) for k in base
                      if k.endswith("_ms_p50") and k not in ("wall_ms_p50", "scheduling_ms_p50", "per_group_ms_p50") and base[k]]
            stages.sort(key=lambda x: -x[1])
            out.append(f"\nPer-stage breakdown (single process, default read mode, history {base['history_days']}, "
                       f"P50 of {base['repetitions']} runs, exclusive time; wall P50 {wall:.1f} ms):\n\n")
            out.append(_table([{"stage": k, "ms": _f(v), "share": f"{100 * v / wall:.1f}%",
                                "what it is": STAGE_TEXT.get(k, "untimed glue (wall minus timed stages)")}
                               for k, v in stages], ["stage", "ms", "share", "what it is"]))
            groups = int(base["groups"])
            out.append(f"\nPer day: {base['partition_reads']} partition opens (access-layer scans + core reads) "
                       f"and {base['commits']} commits for {groups} groups.\n")
        for mode, fc in bench.get("fixed_costs", {}).items():
            if "per_group_ms" in fc:
                out.append(f"\nFixed-cost fit, read mode `{mode}` (same {alphas} alphas, different group sizes; "
                           f"{fc['method']}): **{fc['per_group_ms']} ms per output group** + {fc['per_day_ms']} ms "
                           f"per day. Points (groups, P50 ms): {fc['points_groups_wall_ms']}.\n")
    return "".join(out) or "_No daily-update benchmark has been run yet._\n"


def _per_alpha(summary: list[dict], history: str, mode: str) -> dict | None:
    """Single-process run of the one-alpha-per-group layout (same alpha count: checked by the config loader)."""
    return next((s for s in summary if s["mode"] == "single" and s["read_mode"] == mode
                 and s["layout"].endswith("x1") and s["history_days"] == history), None)


def _layout_key(parity: dict, a: str, b: str) -> str:
    """Parity key of the cross-layout comparison of layouts a and b (either orientation)."""
    return next((k for k in parity if k.startswith("layout_") and (
        (f"_{a}-h" in k and k.endswith(f"_vs_{b}")) or (f"_{b}-h" in k and k.endswith(f"_vs_{a}")))), "")


def _parity_text(parity: dict, key: str) -> str:
    v = parity.get(key)
    if not v or "bitwise_equal" not in v:
        return "parity not measured"
    if v["bitwise_equal"] and v["receipts"] > 0:
        return "outputs bitwise equal"
    if v["semantic_exact"] and v["mask_exact"] and v.get("max_rel_raw") is not None:
        return (f"keys and masks exact, max column relative diff raw {v['max_rel_raw']:.2g} / weighted "
                f"{v['max_rel_weighted']:.2g} (budget 1e-8), not bitwise")
    return "outputs NOT equal (see parity.json)"


def _overhead_text(results: Path) -> str:
    """Named sources of fixed overhead, ranked from the dev (else tiny) headline breakdown."""
    for p in ("realistic", "dev", "tiny"):
        summary = _csv(results / "s4" / p / "daily_summary.csv")
        if not summary:
            continue
        bench = _json(results / "s4" / p / "bench_manifest.json")
        cfg = yaml.safe_load(bench["config_text"])
        default, h0 = DEFAULT_MODE, str(cfg["history_days"][0])
        rows = [s for s in summary if s["layout"] == bench["headline_layout"]]
        single = [s for s in rows if s["mode"] == "single"]
        base = next(s for s in single if s["read_mode"] == default and s["history_days"] == h0)
        others = [s for s in single if s["read_mode"] != default and s["history_days"] == h0]
        hist = sorted((s for s in single if s["read_mode"] == default), key=lambda s: int(s["history_days"]))
        base_label = f"{bench['headline_layout']}-h{h0}"
        parity = _json(results / "s4" / p / "parity.json")
        raw = [r for r in _csv(results / "s4" / p / "daily_latency.csv") if r["mode"] == "single"
               and r["layout"] == base["layout"] and r["history_days"] == h0 and r["read_mode"] == default]
        builds = sorted({r["basis_builds"] for r in raw})
        wall = float(base["wall_ms_p50"])
        kernel = float(base["kernel_ms_p50"] or 0)
        io = sum(float(base[f"{k}_ms_p50"] or 0) for k in ("read", "preflight", "align"))
        pub = sum(float(base[f"{k}_ms_p50"] or 0) for k in ("frame", "write", "verify", "commit", "fsync",
                                                             "receipt_index"))
        lines = [f"Measured on `{p}` ({bench['headline_layout']}):",
                 f"- **Source reads and alignment: {io:.0f} ms ({100 * io / wall:.0f}%)**: footer checks once per "
                 f"partition, projected scans through the access rings, and each group's context (key match, "
                 f"gather of its block) with read mode `{default}` ({READ_MODE_TEXT[default]}). Paired read modes "
                 f"at the same history: " + "; ".join(
                     f"`{o['read_mode']}` P50 {float(o['wall_ms_p50']):.0f} ms with {o['partition_reads']} partition "
                     f"opens ({_parity_text(parity, f'daily_{base_label}_single-' + o['read_mode'])})" for o in others)
                 + f" vs {wall:.0f} ms with {base['partition_reads']} opens.",
                 f"- **Per-output publication: {pub:.0f} ms ({100 * pub / wall:.0f}%)**: frame, staging write, "
                 f"read-back verification, commit and fsync are paid once per group per day (contract, kept).",
                 f"- **Kernel: {kernel:.0f} ms ({100 * kernel / wall:.0f}%)**: the math is "
                 f"{'a minority' if kernel < wall / 2 else 'the majority'} of the daily cost; basis builds per "
                 f"update: {', '.join(builds)} for {base['groups']} groups."]
        if len(hist) > 1:
            lines.append(f"- **History growth**: P50 {float(hist[0]['wall_ms_p50']):.0f} ms at "
                         f"{hist[0]['history_days']} committed days vs {float(hist[-1]['wall_ms_p50']):.0f} ms at "
                         f"{hist[-1]['history_days']} (commit + receipt index: "
                         f"{float(hist[0]['commit_ms_p50'] or 0) + float(hist[0]['receipt_index_ms_p50'] or 0):.0f}"
                         f" -> {float(hist[-1]['commit_ms_p50'] or 0) + float(hist[-1]['receipt_index_ms_p50'] or 0):.0f}"
                         f" ms): the receipts log is re-read on each commit and parsed in full by a new process.")
        dask = [s for s in rows if s["mode"] == "dask" and s["history_days"] == h0 and s["read_mode"] == default]
        if dask:
            best = min(dask, key=lambda s: float(s["wall_ms_p50"]))
            lines.append(f"- **Dask for one day**: best {float(best['wall_ms_p50']):.0f} ms ({best['workers']} "
                         f"workers, {best['tasks']}) vs {wall:.0f} ms single process; scheduling P50 "
                         f"{_f(best['scheduling_ms_p50'])} ms per update plus cluster start "
                         f"{_f(best['cluster_start_ms'], 0)} ms (not in the update wall). "
                         + ("Dask did not beat one warm process for a single day, so daily updates stay "
                            "single-process; Dask is for backfill date shards (table in section 3)."
                            if float(best['wall_ms_p50']) >= wall else
                            f"Dask beat one process by {wall - float(best['wall_ms_p50']):.0f} ms for one day, "
                            f"before the cluster start cost."))
        fresh = next((s for s in rows if s["mode"] == "fresh_process" and s["history_days"] == h0
                      and s["read_mode"] == default), None)
        baseline, control = _per_alpha(summary, h0, "independent"), _per_alpha(summary, h0, default)
        if baseline and control:
            fewer = int(base["commits"] or 0) < int(control["commits"] or 0)
            lines.append(f"- **Per-alpha independent baseline** ({baseline['layout']}): `independent` P50 "
                         f"{float(baseline['wall_ms_p50']):.0f} ms / {baseline['partition_reads']} opens vs `{default}` "
                         f"{float(control['wall_ms_p50']):.0f} ms / {control['partition_reads']} opens on the same "
                         f"layout and commits (the read-mode effect)"
                         + (f"; the headline layout ({base['layout']}) takes {wall:.0f} ms with {base['commits']} "
                            f"instead of {control['commits']} commits (the group-size effect)." if fewer else "."))
        if fresh:
            lines.append(f"- **New process per update**: {float(fresh['wall_ms_p50']):.0f} ms P50 for the `daily` "
                         f"CLI (interpreter start, imports, YAML, fixture check) vs {wall:.0f} ms in a warm process.")
        return "\n".join(lines) + "\n"
    return "_not measured_\n"


def _status_section(rows: list[dict], status: list[dict]) -> str:
    out = ["| case | semantic | tolerance numerical | bitwise (measured) | strict production |\n|---|---|---|---|---|\n"]
    case_of = {m["id"]: m["case"] for m in _matrix()}
    for case in ("Temporal", "Barra", "Ridge", "Access", "Multivalue"):
        rs = [r for r in rows if case_of.get(r["test_id"]) == case]
        sem = "PASS" if rs and all(r["actual_status"] == "PASS" for r in rs) else "FAIL / NOT_RUN present"
        num = [r["numeric_pass"] for r in rs if r["numeric_pass"]]
        bit = [r["bitwise_pass"] for r in rs if r["bitwise_pass"]]
        out.append(f"| {case} | {sem} ({len(rs)} rows) | "
                   f"{'PASS' if num and all(v == 'true' for v in num) else 'FAIL' if num else 'n/a'} ({len(num)} rows) | "
                   f"{'equal' if bit and all(v == 'true' for v in bit) else 'NOT equal in some rows' if bit else 'n/a'}"
                   f" ({len(bit)} rows) | NOT APPROVED (O2) |\n")
    out.append("\n")
    out.append(_table([{"id": s["id"], "case": s["case"], "status": s["status"], "rows": s["rows"],
                        "profiles": ",".join(s["profiles"]), "variants": ",".join(s["variants"])}
                       for s in status], ["id", "case", "status", "rows", "profiles", "variants"]))
    return "".join(out)


def _bench_tables(results: Path) -> str:
    out = []
    for p in PROFILES:
        rows = _csv(results / "barra" / p / "timings_summary.csv")
        if rows:
            out.append(f"\n**Barra {p}** (`results/barra/{p}/timings_summary.csv`, P50/P95 ms over timed repetitions):\n\n")
            out.append(_table([{k: r[k] for k in ("path", "mode", "workers", "shard_days", "repetitions",
                                                  "elapsed_ms_p50", "elapsed_ms_p95", "scan_ms_p50", "solve_ms_p50",
                                                  "verify_ms_p50", "write_ms_p50", "peak_rss_aggregate_mb_max")}
                               for r in rows], ["path", "mode", "workers", "shard_days", "repetitions",
                                                "elapsed_ms_p50", "elapsed_ms_p95", "scan_ms_p50", "solve_ms_p50",
                                                "verify_ms_p50", "write_ms_p50", "peak_rss_aggregate_mb_max"]))
        summ = _json(results / "ridge" / p / "timings_summary.json")
        if summ:
            items = summ if isinstance(summ, list) else [dict(v, path=k) for k, v in summ.items()]
            cols = sorted({k for it in items for k in it if not isinstance(it[k], (dict, list))},
                          key=lambda c: (c != "path", c))
            out.append(f"\n**Ridge {p}** (`results/ridge/{p}/timings_summary.json`):\n\n")
            out.append(_table(items, cols[:10]))
        back = _csv(results / "s4" / p / "backfill_scaling.csv")
        if back:
            groups: dict[tuple, list[float]] = {}
            for r in back:
                if r["repeat"].startswith("timed"):
                    groups.setdefault((r["mode"], r["workers"], r["shard_days"]), []).append(float(r["wall_ms"]))
            first = back[0]
            reps = yaml.safe_load(_json(results / "s4" / p / "bench_manifest.json").get("config_text", "") or "{}")
            out.append(f"\n**Engine backfill {p}** ({first['groups']} groups x {first['days']} days = "
                       f"{first['group_days']} group-days, `results/s4/{p}/backfill_scaling.csv`; P50/P95 by "
                       f"numpy linear percentile as everywhere in this report; "
                       f"{reps.get('backfill', {}).get('repetitions', '?')} timed runs per cell: "
                       f"{BACKFILL_REPS_NOTE}):\n\n")
            out.append(_table([{"mode": m, "workers": w, "shard_days": s, "timed runs": len(v),
                                "P50 ms": _f(np.percentile(v, 50)), "P95 ms": _f(np.percentile(v, 95)),
                                "min ms": _f(min(v)), "max ms": _f(max(v))}
                               for (m, w, s), v in groups.items()],
                              ["mode", "workers", "shard_days", "timed runs", "P50 ms", "P95 ms", "min ms", "max ms"]))
    return "".join(out) or "_none_\n"


def _targets(results: Path) -> str:
    """Ridge warm refit per fit vs the prior-design targets (merge < 500 ms, solve < 50 ms): measured, not SLAs."""
    lab = json.loads((ROOT / "config" / "lab.json").read_text())["benchmark"]
    rows = []
    for p in PROFILES:
        for r in _csv(results / "ridge" / p / "timings.csv"):
            if r["path"] != "R3_warm_refit" or not r["notes"].split(" ")[0].isdigit():
                continue
            fits = int(r["notes"].split(" ")[0])
            rows.append({"profile": p, "repeat": r["repeat"], "fits": fits,
                         "merge ms / fit": _f(float(r["merge_ms"]) / fits, 3),
                         "solve ms / fit": _f(float(r["solve_ms"]) / fits, 3),
                         "warm refit incl. J_t cache reads ms / fit": _f(float(r["elapsed_ms"]) / fits, 1),
                         "merge target": f"< {lab['ridge_warm_merge_target_ms']}",
                         "solve target": f"< {lab['ridge_solve_target_ms']}"})
    return _table(rows, ["profile", "repeat", "fits", "merge ms / fit", "solve ms / fit",
                         "warm refit incl. J_t cache reads ms / fit", "merge target", "solve target"])


def _proofs(results: Path) -> str:
    out = ["- PIT / file-day resolution sample: `results/core/source_plan_sample.json`; fallback receipt sample: "
           "`results/core/fallback_receipt_sample.json`; T-01..T-14 test log: `results/core/test_log.txt`.\n",
           "- Barra / Ridge full vs incremental vs restart vs Dask parity: `results/barra/<profile>/parity.json`, "
           "`results/ridge/<profile>/r11_parity.json`.\n"]
    for p in PROFILES:
        ch = _json(results / "s4" / p / "chain.json")
        if not ch:
            continue
        per_day = ch["faults"].get("per_day", {})
        degraded = {d: s for d, s in per_day.items() if not s.startswith("FRESH:None") or s.endswith(":0")}
        out.append(f"- Combined chain `{p}` (`results/s4/{p}/chain.json`): one snapshot "
                   f"`{ch['fixture']}`, groups {ch['same_planner']['groups']}; base statuses {ch['status_counts']}; "
                   f"timing-scenario statuses {ch['timing_status_counts']}; Barra fault days {degraded}; "
                   f"parity semantic={ch['parity_semantic_pass']} bitwise={ch['parity_bitwise']}; ridge outputs "
                   f"unchanged by adding Barra: {ch.get('ridge_unchanged', {}).get('pass')}.\n")
    return "".join(out)


def _multivalue(results: Path) -> str:
    """TC04: M rows per profile and the measured single-day latency (median stage ms)."""
    lines = []
    for p in PROFILES:
        lat = _json(results / "multivalue" / p / "daily_latency_summary.json")
        rows = _csv(results / "multivalue" / p / "correctness.csv")
        if not rows and not lat:
            continue
        passed = sum(r["actual_status"] == "PASS" for r in rows)
        lines.append(f"- `{p}`: {passed}/{len(rows)} M rows PASS.")
        for mode, m in (lat or {}).get("summary", {}).items():
            stages = ", ".join(f"{k} {v}" for k, v in sorted(m["median_stage_ms"].items(), key=lambda kv: -kv[1])[:6])
            lines.append(f"  - {mode}: P50 {m['p50_ms']} ms, P95 {m['p95_ms']} ms, max {m['max_ms']} ms over "
                         f"{m['runs']} runs; {m['active_rows']} active forecasts; top median stages (ms): {stages}.")
    return ("\n".join(lines) + "\n") if lines else "_not run_\n"


def _scale(results: Path) -> str:
    lines = []
    for p in PROFILES:
        have = [c for c in ("core", "barra", "ridge", "access", "s4", "ridge_sweep", "multivalue") if (results / c / p).is_dir()]
        run = _json(results / "s4" / p / "acceptance_run.json")
        lines.append(f"- `{p}`: {'run ' + run['finished'][:19] + ' UTC' if run else 'no acceptance run'}; "
                     f"evidence folders {have or 'none'}.")
    barra = _json(results / "barra" / "realistic" / "run_manifest.json")
    ridge = _json(results / "ridge" / "realistic" / "run_manifest.json")
    if barra:
        lines.append(f"- Barra large profile: {barra.get('input_snapshot_ref')}; B suite {barra.get('semantic_exact')}, "
                     f"tolerance {barra.get('numeric_tolerance')}; {barra.get('reference_days', 'every day')}.")
    if ridge:
        lines.append(f"- Ridge large profile: {ridge.get('input_snapshot_ref')} (2520 days x N=3000 x K=100); R suite "
                     f"{ridge.get('semantic_exact')}, tolerance {ridge.get('numeric_tolerance')}; "
                     f"{ridge.get('reference_checks', 'every fit and day')}. Stage wall seconds: "
                     f"{ridge.get('stage_wall_s', 'not recorded')}.")
    lines.append("- Barra `full_scale` (2520 days x N=3000 x p=60 x 400 alphas) and the combined chain at realistic: not "
                 "run. STOP_REASON: machine time of this session, not hardware (results/DECISIONS.md S10/S11); the "
                 "300-day Barra and 2520-day Ridge runs bound their cost.")
    return "\n".join(lines) + "\n"


def _sweep(results: Path) -> str:
    """Ridge K sweep: P50 / P95 per K x scheduler x workers x block, lanes, parity and the crossover per K."""
    out = []
    for p in reversed(PROFILES):
        summary = _csv(results / "ridge_sweep" / p / "sweep_summary.csv")
        man = _json(results / "ridge_sweep" / p / "sweep_manifest.json")
        if not summary:
            continue
        cfg = yaml.safe_load(man.get("config_text", "") or "{}")
        runs = _csv(results / "ridge_sweep" / p / "sweep_runs.csv")
        first = runs[0] if runs else {}
        out.append(f"\n**Ridge K sweep {p}** (`results/ridge_sweep/{p}/`; N={first.get('n')}, {cfg.get('days')} use "
                   f"days, K = {cfg.get('k')}, {cfg.get('repetitions')} timed runs per cell after a warm-up: "
                   f"{SWEEP_REPS_NOTE}; each run a fresh interpreter with Polars threads {first.get('polars_threads')} "
                   f"and BLAS {first.get('blas')}; {man.get('notes', '')}):\n\n")
        cols = ["k", "scheduler", "workers", "shard_days", "runs", "wall_ms_p50", "wall_ms_p95", "l1_ms_p50",
                "plan_ms_p50", "prepare_ms_p50", "fit_ms_p50", "infer_ms_p50", "parity"]
        out.append(_table(summary, cols))
        out.append("\nWhere Dask starts to win (P50 below the single-process P50 of the same K):\n\n")
        out.append(_table([{"K": k, **v, "winning_cells": ", ".join(v["winning_cells"]) or "none"}
                           for k, v in man.get("crossover", {}).items()],
                          ["K", "single_p50_ms", "first_win", "best", "winning_cells"]))
        out.append(f"\nParity of every run vs the single process of its K: semantic {man.get('parity_all')}, bitwise "
                   f"{man.get('bitwise_all')}. Skipped: {man.get('skipped') or 'none'}.\n")
    return "".join(out)


def write_report(results: Path, rows: list[dict], status: list[dict], man: dict) -> str:
    text = [
        "# LongTable Quant Engine: S4 report (generated)\n\n",
        "Generated by `quant_engine/report.py` from the evidence files under `results/`; rerun "
        "`python -m quant_engine acceptance -c configs/acceptance/<profile>.yaml` to reproduce. "
        "Every number below is a measurement on this machine; nothing is estimated.\n\n",
        "## 1. Single-day incremental update latency (headline)\n",
        _headline(results),
        "\n### Where the fixed overhead comes from\n\n", _overhead_text(results),
        "\n## 2. Status: semantic, tolerance numerical, bitwise\n\n", _status_section(rows, status),
        "\n## 3. Measured benchmark tables\n", _bench_tables(results), _sweep(results),
        "\n**Ridge prior-design targets** (config/lab.json benchmark; expectations, not SLAs):\n\n", _targets(results),
        "\n## 4. PIT, fallback and full/incremental proofs\n\n", _proofs(results),
        "\n### TC04 multi-value case (analyst EPS)\n\n", _multivalue(results),
        "\n## 5. Unmet production gates\n\n", "".join(f"- {g}\n" for g in UNMET_GATES),
        "\n## 6. Scale reached\n\n", _scale(results),
        "\n## 7. Environment and model\n\n",
        f"- {MODEL_NOTE}\n",
        f"- git revision at merge: `{man['git_revision']}`; Python {man['environment']['python']}, "
        f"{man['environment']['cpus']} CPUs, {man['environment']['ram_gb']} GB RAM, "
        f"versions {man['environment']['versions']}.\n",
        "- Full environment, thread pools, configs (YAML text) and commands: `results/run_manifest.json` and "
        "`results/s4/<profile>/acceptance_run.json`.\n",
        "\n## 8. Reproduce\n\n```bash\n",
        *(f"{c}\n" for c in man["commands"]),
        "```\n",
    ]
    return "".join(text)


def write_deliverables(results: Path, *, active_sources: set[tuple[str, str]] | None = None,
                       expected_revision: str | None = None) -> dict:
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    rows, historical = _collect_correctness(results, active_sources=active_sources,
                                            expected_revision=expected_revision)
    status = mandatory_status(rows)
    with (results / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["profile", *_template("correctness_template.csv")])
        writer.writeheader()
        writer.writerows(rows)
    trows = timings(results)
    with (results / "timings.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_template("timings_template.csv") + ["source"])
        writer.writeheader()
        writer.writerows(trows)
    man = manifest(results, rows, status)
    man["mandatory_status"] = status
    man["historical_sources"] = historical
    (results / "run_manifest.json").write_text(json.dumps(man, indent=2, default=str))
    (results / "REPORT.md").write_text(write_report(results, rows, status, man))
    return {"correctness_rows": len(rows), "timing_rows": len(trows), "historical_sources": historical,
            "all_mandatory_pass": bool(status) and all(s["status"] == "PASS" for s in status),
            "mandatory": {s["id"]: s["status"] for s in status}}
