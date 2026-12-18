"""Ridge acceptance case: R01..R14 (+ ridge T variants) at one profile, then measured timings.

Called by `python -m quant_engine.acceptance --case ridge --profile tiny|dev`; config from configs/ridge/<profile>.yaml.
Exit 0 all ridge rows PASS, 1 a row failed or was not run, 2 refused request.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .bench import bench, summary
from .config import load_config

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("tiny", "dev", "realistic")
RIDGE_VARIANTS = (("T-09", "model"), ("T-10", "model"), ("T-14", "gram"))
SCOPE_NOTE = ("Ridge rows on mock/generate.py ridge fixtures (base, timing, invalid at tiny; base, timing at dev and "
              "realistic; at realistic the oracle checks use the reference_sample of the YAML). "
              "Infer tolerance 1e-9 is provisional (O1). Bitwise parity is measured on this machine only and is not a "
              "strict production approval (O2).")


def _rows(outcomes: list[dict], evidence: Path, snapshot: str) -> list[dict]:
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        matrix = [r for r in csv.DictReader(handle) if r["case"] == "Ridge"]
    wanted = [(m["id"], "core", m["assertion"]) for m in matrix] + [(t, v, "ridge variant") for t, v in RIDGE_VARIANTS]
    ev = {p.stem: json.loads(p.read_text()) for p in evidence.glob("r*.json")}
    rows = []
    for test_id, variant, assertion in wanted:
        found = [o for o in outcomes if o["test_id"] == test_id and (o["variant"] == variant or (
            variant == "core" and o["variant"] not in [v for t, v in RIDGE_VARIANTS if t == test_id]))]
        for o in found or [{"variant": variant, "status": "NOT_RUN", "nodeid": "", "notes": "no test"}]:
            row = dict.fromkeys(fields, "")
            row.update(test_id=test_id, variant=o["variant"], actual_status=o["status"], input_snapshot=snapshot,
                       semantic_pass=str(o["status"] == "PASS").lower() if o["status"] != "NOT_RUN" else "",
                       evidence=o["nodeid"], notes=o["notes"] or assertion)
            rows.append(row)
    by = {(r["test_id"], r["variant"]): r for r in rows}
    if "r02_daily_j" in ev and ("R02", "core") in by:
        by[("R02", "core")].update(relative_weighted_err=ev["r02_daily_j"]["max_rel_err"], numeric_pass="true",
                                   evidence=by[("R02", "core")]["evidence"] + " ; r02_daily_j.json")
    if "r03_beta_vs_raw" in ev and ("R03", "core") in by:
        r3 = ev["r03_beta_vs_raw"]
        by[("R03", "core")].update(relative_beta_error=max(f["beta_max_rel_err"] for f in r3["fits"]),
                                   solve_residual=max(f["solve_relative_residual"] for f in r3["fits"]),
                                   numeric_pass="true", evidence=by[("R03", "core")]["evidence"] + " ; r03_beta_vs_raw.json",
                                   notes=f"max prediction abs err {r3['max_pred_abs_err']:.3g} (infer tol provisional, O1)")
    if "r11_parity" in ev and ("R11", "core") in by:
        modes = {k: v for k, v in ev["r11_parity"].items() if isinstance(v, dict)}
        by[("R11", "core")].update(numeric_pass=str(all(v["numeric_tolerance_pass"] for v in modes.values())).lower(),
                                   bitwise_pass=str(all(v["bitwise_equal"] for v in modes.values())).lower(),
                                   evidence=by[("R11", "core")]["evidence"] + " ; r11_parity.json",
                                   notes="bitwise measured on this machine only; not a strict production approval (O2)")
    if "r14_diagnostics" in ev and ("R14", "core") in by:
        by[("R14", "core")]["actual_n_used"] = sum(f["n_used"] for f in ev["r14_diagnostics"]["fits"])
    if "r09_candidate_pin" in ev and ("R09", "core") in by:
        by[("R09", "core")]["model_pin"] = json.dumps(ev["r09_candidate_pin"]["pins"])
    for r in rows:
        if r["evidence"] and not r["evidence"].endswith(".json") and r["test_id"].startswith("R"):
            stem = {"R01": "r01_hand", "R04": "r04_expanding_windows", "R05": "r05_rolling_windows",
                    "R06": "r06_maturity_perturbation", "R07": "r07_infer_isolation", "R08": "r08_fallback_training",
                    "R09": "r09_candidate_pin", "R10": "r10_versions", "R12": "r12_roundtrip",
                    "R13": "r13_numerics", "R14": "r14_diagnostics"}.get(r["test_id"])
            if stem in ev and r["variant"] == "core":
                r["evidence"] += f" ; {stem}.json"
    return rows


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


HEAVY = ("test_r11", "test_r12", "test_r06", "test_t10", "test_r03", "test_r05", "test_r10", "test_r09", "test_r08")


def _merge_r11(out: Path) -> None:
    """R11 runs one test per (scenario, mode); r11_parity.json is their union."""
    parts = sorted(out.glob("r11_parity_*.json"))
    if parts:
        merged = {}
        for part in parts:
            merged.update(json.loads(part.read_text()))
            part.unlink()
        (out / "r11_parity.json").write_text(json.dumps(merged, indent=2))


def _prepare(args: tuple) -> float:
    """Shared fixture + run_full of one scenario (the reference every R test reads)."""
    cfg_path, profile, scenario, shared = args
    from .lab import RidgeLab, run_full
    t0 = time.perf_counter()
    cfg = load_config(cfg_path, base=ROOT)
    fixture = Path(shared) / "fixtures" / f"ridge_{profile}_{scenario}"
    if not (fixture / "run_manifest.json").is_file():
        shutil.rmtree(fixture, ignore_errors=True)
        subprocess.run([sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "ridge", "--profile", profile,
                        "--scenario", scenario, "--out", str(fixture)], cwd=ROOT, check=True, capture_output=True)
    runs = Path(shared) / "runs"
    if not (runs / f"{scenario}.done").is_file():
        shutil.rmtree(runs / scenario, ignore_errors=True)
        run_full(RidgeLab(fixture, runs / scenario, cfg.profile, cfg.series))
        (runs / f"{scenario}.done").write_text("run_full complete")
    return time.perf_counter() - t0


def run_parallel(cfg, profile: str, env: dict, scratch: Path):
    """Large profile: shared runs once (scenarios in parallel), then the R tests across cfg.parallel pytest processes."""
    from concurrent.futures import ProcessPoolExecutor
    from ..barra.pipeline import blas_env
    os.environ.update(blas_env(1))       # every child process: BLAS and Polars pinned to one thread
    env = {**env, **blas_env(1)}
    shared = scratch / "shared"
    stage_s = {}
    t0 = time.perf_counter()
    scenarios = ("base", "timing", "invalid")    # invalid: R13 eligibility
    with ProcessPoolExecutor(len(scenarios)) as pool:
        prep = dict(zip(scenarios, pool.map(_prepare, [(str(cfg.source), profile, s, str(shared)) for s in scenarios])))
    stage_s["shared_fixtures_and_full_runs"] = round(time.perf_counter() - t0, 1)
    stage_s["per_scenario"] = {s: round(v, 1) for s, v in prep.items()}
    env = {**env, "QE_RIDGE_SHARED": str(shared), "QE_RIDGE_WORKERS": str(cfg.dask_workers)}
    listed = subprocess.run([sys.executable, "-m", "pytest", "tests/ridge", "--collect-only", "-q",
                             "-p", "no:cacheprovider"], cwd=ROOT, env=env, capture_output=True, text=True)
    ids = [x for x in listed.stdout.splitlines() if "::" in x]
    ids.sort(key=lambda x: next((i for i, h in enumerate(HEAVY) if h in x), len(HEAVY)))
    buckets = [ids[i::cfg.parallel] for i in range(cfg.parallel)]
    t1 = time.perf_counter()
    procs = []
    for i, bucket in enumerate(b for b in buckets if b):
        path = scratch / f"outcomes_{i}.json"
        log = (scratch / f"pytest_{i}.log").open("w")
        procs.append((subprocess.Popen([sys.executable, "-m", "pytest", *bucket, "-v", "-p", "no:cacheprovider"],
                                       cwd=ROOT, env={**env, "QE_ACCEPTANCE_OUT": str(path)}, stdout=log,
                                       stderr=subprocess.STDOUT), path, log, i))
    codes, outcomes, logs = [], [], []
    for proc, path, log, i in procs:
        codes.append(proc.wait())
        log.close()
        outcomes += json.loads(path.read_text()) if path.exists() else []
        logs.append(f"===== pytest process {i} (exit {codes[-1]}) =====\n" + (scratch / f"pytest_{i}.log").read_text())
    stage_s["r_tests_parallel"] = round(time.perf_counter() - t1, 1)
    stage_s["pytest_processes"] = len(procs)
    stage_s["tests"] = len(ids)
    done = subprocess.CompletedProcess([], max(codes) if codes else 1, "\n".join(logs), "")
    return done, outcomes, stage_s


def main(profile: str, out: Path | None, *, timings: bool = True) -> int:
    if profile not in PROFILES:
        print(json.dumps({"refusal": "profile_not_implemented", "profile": profile, "supported": PROFILES}),
              file=sys.stderr)
        return 2
    from ..acceptance import _environment, _git_revision
    cfg = load_config(ROOT / "configs" / "ridge" / f"{profile}.yaml", base=ROOT)
    out = (out or ROOT / "results" / "ridge" / profile).resolve()
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    for old in out.glob("r*.json"):
        old.unlink()
    outcomes_path = scratch / "outcomes.json"
    command = [sys.executable, "-m", "pytest", "tests/ridge", "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_RIDGE_PROFILE": profile, "QE_RIDGE_EVIDENCE_DIR": str(out),
           "QE_ACCEPTANCE_OUT": str(outcomes_path), "QE_RIDGE_SAMPLE": str(cfg.reference_sample)}
    started = datetime.now(timezone.utc)
    if cfg.parallel > 1:
        done, outcomes, stage_s = run_parallel(cfg, profile, env, scratch)
        log = done.stdout
    else:
        t0 = time.perf_counter()
        done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        log = done.stdout + done.stderr
        outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
        stage_s = {"pytest_single_process": round(time.perf_counter() - t0, 1)}
    (out / "test_log.txt").write_text(log.replace(sys.executable, "<python>").replace(str(ROOT), "<repo>"))
    _merge_r11(out)
    lab = json.loads((ROOT / "config" / "lab.json").read_text())
    snapshot = f"mock/generate.py ridge {profile}, seed {lab['ridge']['seed']}"
    rows = _rows(outcomes, out, snapshot)
    _write_csv(out / "correctness.csv", rows)
    all_pass = bool(rows) and all(r["actual_status"] == "PASS" for r in rows) and done.returncode == 0
    timing_rows, stop_reason = [], None
    if timings and cfg.bench is not None:
        fixture = scratch / f"ridge_{profile}_base"
        if not (fixture / "run_manifest.json").exists():
            subprocess.run([sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "ridge", "--profile",
                            profile, "--scenario", "base", "--out", str(fixture)], cwd=ROOT, check=True,
                           capture_output=True)
        timing_rows = bench(replace(cfg, fixture=fixture), scratch / "bench")
        with (ROOT / "acceptance" / "timings_template.csv").open() as handle:
            fields = next(csv.reader(handle))
        for r in timing_rows:
            r["snapshot_id"] = snapshot
            r["output_ref"] = "scratch (deleted after the run)"
        _write_csv(out / "timings.csv", timing_rows, fields)
        (out / "timings_summary.json").write_text(json.dumps(summary(timing_rows), indent=2))
    else:
        stop_reason = "timings not requested"
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    r11 = json.loads((out / "r11_parity.json").read_text()) if (out / "r11_parity.json").exists() else {}
    modes = {k: v for k, v in r11.items() if isinstance(v, dict)}
    manifest.update(
        run_id=f"ridge-acceptance-{profile}-{started.strftime('%Y%m%dT%H%M%SZ')}", timestamp=started.isoformat(),
        model_used_if_host_verified="claude-opus-5-5 (declared by the host session)", git_revision=_git_revision(),
        environment=_environment(), seed={"ridge": lab["ridge"]["seed"]}, scenario=["base", "timing", "invalid"],
        profile=profile, config_ref=[f"configs/ridge/{profile}.yaml", "config/datasets.json"],
        input_snapshot_ref=snapshot,
        commands=[f"python -m quant_engine.acceptance --case ridge --profile {profile}", " ".join(command[1:])],
        correctness_csv=f"results/ridge/{profile}/correctness.csv",
        timings_csv=f"results/ridge/{profile}/timings.csv" if timing_rows else None,
        semantic_exact="PASS" if modes and all(v["semantic_exact"] for v in modes.values()) else "NOT_RUN",
        numeric_tolerance="PASS" if modes and all(v["numeric_tolerance_pass"] for v in modes.values()) else "NOT_RUN",
        bitwise_strict="NOT_APPROVED (measured bitwise_equal="
                       f"{all(v['bitwise_equal'] for v in modes.values()) if modes else None}; O2)",
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] != "PASS"],
        stage_wall_s=stage_s,
        reference_checks=("every fit and J_t day" if not cfg.reference_sample else
                          f"oracle checks on {cfg.reference_sample} fits per series (first, middle, last), "
                          f"{cfg.reference_sample * 20} J_t days and 2 predictions per sampled model; every engine run "
                          f"(full / incremental / restart / Dask), status and fallback check uses all {cfg.profile.days} days"),
        stop_reason=stop_reason if all_pass else "ridge rows failed or not run; see test_log.txt",
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"all_ridge_pass": all_pass, "rows": {f"{r['test_id']}:{r['variant']}": r["actual_status"]
                                                           for r in rows}, "timed_runs": len(timing_rows)}, indent=2))
    return 0 if all_pass else 1

