"""Multivalue acceptance case (TC04 M-01..M-07): M tests at the YAML's size, latency, evidence rows.

Writes <out_dir>/{correctness.csv, run_manifest.json, test_log.txt, m*.json, daily_latency.csv}; M-05 / M-06
carry tolerance and bitwise separately from their evidence; M-07 requires a fresh measured latency run.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ...utils.config import ROOT
from ...operators.multivalue.config import load_config

CASE = "Multivalue"
EVIDENCE = {"M-01": ["m01_no_information_loss.json"], "M-02": ["m02_shift0.json", "m02_fallback_missing.json",
            "m02_future_perturbation.json"], "M-03": ["m03_revision.json", "m03_staleness.json"],
            "M-04": ["m04_empty_vs_missing.json"], "M-05": ["m05_parity.json"], "M-06": ["m06_aggregators.json"],
            "M-07": ["daily_latency.csv", "daily_latency_summary.json"]}
SCOPE_NOTE = ("TC04 on synthetic analyst EPS forecasts (mock/tc04.py, fixed seed); reference built from raw "
              "records with plain Python. Bitwise equality is measured on this machine only; it is not a strict "
              "production approval (O2).")


def _matrix() -> list[dict]:
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        return [r for r in csv.DictReader(handle) if r["case"] == CASE]


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def judged(out: Path, *, timings: bool = True, latency_error: str | None = None,
           latency_fresh: bool | None = None) -> dict[str, dict]:
    """Numeric / bitwise columns of M-05 and M-06 and the M-07 row, from fresh evidence files."""
    rows = {}
    par = _json(out / "m05_parity.json")
    if par:
        modes = par["modes"].values()
        rows["M-05"] = {"numeric": all(m["mask_exact"] and m["max_abs_diff"] == 0.0 for m in modes),
                        "bitwise": all(m["bitwise_equal"] for m in modes)}
    agg = _json(out / "m06_aggregators.json")
    if agg:
        rows["M-06"] = {"numeric": True, "bitwise": all(agg["bitwise_equal_to_reference"].values()),
                        "err": max(agg["max_abs_err"].values() or [0.0])}
    if latency_error is not None:
        rows["M-07"] = {"status": "FAIL", "notes": f"latency measurement failed: {latency_error}"}
    elif not timings:
        rows["M-07"] = {"status": "NOT_RUN", "notes": "timings disabled (--no-timings)"}
    elif latency_fresh is False:
        rows["M-07"] = {"status": "FAIL", "notes": "latency measurement produced no fresh daily_latency_summary.json"}
    else:
        lat = _json(out / "daily_latency_summary.json")
        if lat is None:
            rows["M-07"] = {"status": "FAIL" if latency_fresh else "NOT_RUN",
                            "notes": "no daily_latency_summary.json"}
        else:
            s = lat["summary"]
            ok = bool(s) and all(m["all_fresh"] and m["runs"] > 0 for m in s.values())
            rows["M-07"] = {"status": "PASS" if ok else "FAIL",
                            "notes": "; ".join(f"{k}: P50 {m['p50_ms']} ms, P95 {m['p95_ms']} ms over {m['runs']} runs"
                                               for k, m in s.items())}
    return rows


def correctness_rows(outcomes: list[dict], out: Path, profile: str, *, timings: bool = True,
                     latency_error: str | None = None, latency_fresh: bool | None = None) -> list[dict]:
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    extra = judged(out, timings=timings, latency_error=latency_error, latency_fresh=latency_fresh)
    rows = []
    for item in _matrix():
        found = [o for o in outcomes if o["test_id"] == item["id"]]
        if item["id"] == "M-07":
            found = [{"test_id": "M-07", "variant": "daily_latency", "nodeid": "", **extra["M-07"]}]
        found = found or [{"test_id": item["id"], "variant": "core", "status": "NOT_RUN", "nodeid": "", "notes": "no test"}]
        for o in sorted(found, key=lambda o: o["variant"]):
            row = dict.fromkeys(fields, "")
            ev = [o["nodeid"]] + [f"results/multivalue/{profile}/{e}" for e in EVIDENCE.get(item["id"], [])
                                  if (out / e).exists()]
            row.update(test_id=o["test_id"], variant=o["variant"], actual_status=o["status"],
                       semantic_pass=str(o["status"] == "PASS").lower() if o["status"] != "NOT_RUN" else "",
                       input_snapshot=f"mock/tc04.py profile {profile}", evidence=" ; ".join(e for e in ev if e),
                       notes=o.get("notes") or item["assertion"])
            if item["id"] in ("M-05", "M-06") and item["id"] in extra:
                row["numeric_pass"] = str(bool(extra[item["id"]]["numeric"])).lower()
                row["bitwise_pass"] = str(bool(extra[item["id"]]["bitwise"])).lower()
                if "err" in extra[item["id"]]:
                    row["notes"] += f"; max abs error vs reference {extra[item['id']]['err']:.3e} (gate 1e-12 relative)"
            rows.append(row)
    return rows


def _clear_stale_outputs(out: Path, outcomes_path: Path, *, clear_latency: bool) -> None:
    """Remove owned prior run evidence so failed runs never pass on stale files."""
    outcomes_path.unlink(missing_ok=True)
    for test_id, names in EVIDENCE.items():
        if test_id == "M-07" and not clear_latency:
            continue
        for name in names:
            (out / name).unlink(missing_ok=True)


def main(config: Path | str, *, timings: bool = True) -> int:
    """Run the case of one multivalue YAML; exit 0 all M rows PASS, 1 otherwise."""
    from ...utils.environment import _environment, _git_revision
    from .latency import run_latency
    cfg = load_config(config)
    out = cfg.out_dir.resolve()
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    outcomes_path = scratch / "outcomes.json"
    _clear_stale_outputs(out, outcomes_path, clear_latency=timings)
    command = [sys.executable, "-m", "pytest", "tests/multivalue", "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_MULTIVALUE_EVIDENCE_DIR": str(out), "QE_ACCEPTANCE_OUT": str(outcomes_path),
           "QE_MULTIVALUE_CONFIG": str(Path(config).resolve()), "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    started = datetime.now(timezone.utc)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    (out / "test_log.txt").write_text((done.stdout + done.stderr).replace(sys.executable, "<python>")
                                      .replace(str(ROOT), "<repo>"))
    latency_error = None
    latency_fresh = False
    if timings:
        try:
            run_latency(cfg)
            latency_fresh = (out / "daily_latency_summary.json").is_file()
        except Exception as exc:  # recorded as a failed M-07, never hidden
            latency_error = f"{type(exc).__name__}: {exc}"[:500]
            latency_fresh = False
    outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
    rows = correctness_rows(outcomes, out, cfg.profile, timings=timings, latency_error=latency_error,
                            latency_fresh=latency_fresh if timings else None)
    with (out / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_pass = all(r["actual_status"] == "PASS" for r in rows) and done.returncode == 0 and latency_error is None
    reasons = []
    if latency_error:
        reasons.append(f"latency failed: {latency_error}")
    if done.returncode != 0 or any(r["actual_status"] != "PASS" and r["test_id"] != "M-07" for r in rows):
        reasons.append("multivalue rows failed; see test_log.txt")
    elif not all_pass and not reasons:
        reasons.append("M-07 latency check failed")
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    rel = Path(config).resolve().relative_to(ROOT) if Path(config).resolve().is_relative_to(ROOT) else Path(config).name
    manifest.update(
        run_id=f"multivalue-acceptance-{cfg.profile}-{started.strftime('%Y%m%dT%H%M%SZ')}",
        timestamp=started.isoformat(), git_revision=_git_revision(),
        environment={**_environment(), "worker_threads": {k: env[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}},
        seed={"tc04": cfg.mock.seed}, scenario=["base", "per-test faults (mock.tc04.apply_fault)"],
        profile=cfg.profile, config_ref=[str(rel), "config/families/analyst/eps.json", "alphas/multivalue"],
        input_snapshot_ref=f"mock/tc04.py --profile {cfg.mock.profile} --seed {cfg.mock.seed} (generated per run)",
        commands=[f"python -m quant_engine multivalue latency -c {rel}", " ".join(["python", *command[1:]]),
                  f"QE_MULTIVALUE_CONFIG={rel}"],
        correctness_csv=f"results/multivalue/{cfg.profile}/correctness.csv",
        timings_csv=f"results/multivalue/{cfg.profile}/daily_latency.csv" if timings else None,
        semantic_exact="PASS" if all_pass else "FAIL",
        numeric_tolerance="PASS" if all(r["numeric_pass"] != "false" for r in rows) else "FAIL",
        bitwise_strict="NOT_APPROVED (run-mode parity measured bitwise; O2)",
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] != "PASS"],
        stop_reason=None if all_pass else "; ".join(reasons),
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"all_multivalue_pass": all_pass, "rows": {f"{r['test_id']}:{r['variant']}": r["actual_status"]
                                                                for r in rows}}, indent=2))
    return 0 if all_pass else 1
