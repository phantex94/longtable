"""Access acceptance case (TC03 A01..A13 + LT-003 §5): A-test suite, evidence and optional scale grid.

python -m quant_engine.acceptance --case access --profile tiny [--out results/access] [--no-timings] [--base-rev <rev>]
Writes correctness.csv, run_manifest.json, test_log.txt and the a*.json evidence; with timings the
scale grid (configs/access/grid.yaml) writes scale_grid.csv. Exit 0 all rows PASS, 1 a failure, 2 refused.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("tiny",)
CASE = "Access"
GRID_CONFIG = ROOT / "configs" / "access" / "grid.yaml"
EVIDENCE = {"A01": "a01_key_mapping.json", "A02": "a02_exact_map.json", "A03": "a03_asof.json",
            "A04": "a04_coverage.json", "A06": "a06_map_reuse.json", "A07": "a07_scan.json",
            "A08": "a08_shared_scan.json", "A09": "a09_ring.json", "A10": "a10_run_modes.json",
            "A11": "a11_fallback.json", "A12": "case_parity.json", "A13": "a13_stage_timings.json"}
MODEL_NOTE = ("claude-fable-5-2 ran this evidence (declared by the host session); "
              "code by claude-opus-5-5 and claude-fable-5-2")
SCOPE_NOTE = ("TC03 on synthetic mock Data Families (mock/tc03.py, seed 261218) and the seed Barra/Ridge fixtures. "
              "Bitwise equality is measured on this machine only; it is not a strict production approval (O2). "
              "Grid timings are single-machine measurements, not production guarantees.")


def _matrix() -> list[dict]:
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        return [r for r in csv.DictReader(handle) if r["case"] == CASE]


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def evidence_rows(out: Path, grid_exit: int | None, grid_dir: Path | None = None) -> list[dict]:
    """Rows judged from evidence files, not from pytest status: A10 modes, A12 before/after, A13 grid."""
    rows = []
    a10 = _json(out / "a10_run_modes.json")
    if a10 is None:
        rows.append({"test_id": "A10", "variant": "run_mode_parity", "status": "NOT_RUN", "notes": "no a10_run_modes.json"})
    else:
        modes = a10["modes"].values()
        ok = all(m["semantic_exact"] and m["mask_exact"] for m in modes)
        rows.append({"test_id": "A10", "variant": "run_mode_parity", "status": "PASS" if ok else "FAIL",
                     "numeric": ok and all(m["max_abs_diff"] == 0.0 for m in modes),
                     "bitwise": all(m["bitwise_equal"] for m in modes), "notes": f"{len(a10['modes'])} modes vs full_warm"})
    par = _json(out / "case_parity.json")
    if par is None:
        rows.append({"test_id": "A12", "variant": "before_after_parity", "status": "NOT_RUN",
                     "notes": "no case_parity.json (python -m quant_engine.access.parity --base-rev <rev>)"})
    else:
        ok = bool(par.get("passed")) and not par.get("after_code_uncommitted")   # values too, not only keys
        rows.append({"test_id": "A12", "variant": "before_after_parity", "status": "PASS" if ok else "FAIL",
                     "numeric": par["max_abs_diff"] <= par.get("atol", 0.0), "bitwise": par["all_bitwise_equal"],
                     "notes": f"{par['stores']} stores, base {par['base_rev'][:12]} -> {par['after_rev'][:12]}"
                              + (f"; uncommitted code {par['after_code_uncommitted']}" if par.get("after_code_uncommitted") else "")})
    grid = _json((grid_dir or out) / "scale_grid_summary.json")     # the grid config's out_dir
    if grid is None:
        rows.append({"test_id": "A13", "variant": "scale_grid", "status": "NOT_RUN", "notes": "no scale_grid_summary.json"})
    else:
        counts = grid["rows_by_status"]
        ok = (grid["cells_measured"] > 0 and not counts.get("FAILED") and not counts.get("TIMEOUT")
              and grid["outputs_equal_all_measured"] and grid_exit in (None, 0))
        rows.append({"test_id": "A13", "variant": "scale_grid", "status": "PASS" if ok else "FAIL",
                     "notes": f"cells measured {grid['cells_measured']}/{grid['cells_total']}, rows {counts}, "
                              f"outputs equal {grid['outputs_equal_all_measured']}, grid exit {grid_exit}"})
    return rows


def correctness_rows(outcomes: list[dict], out: Path, grid_exit: int | None = None,
                     grid_dir: Path | None = None) -> list[dict]:
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    judged = evidence_rows(out, grid_exit, grid_dir)
    rows = []
    for item in _matrix():
        found = [o for o in outcomes if o["test_id"] == item["id"]] + \
            [{**e, "nodeid": ""} for e in judged if e["test_id"] == item["id"]]
        found = found or [{"test_id": item["id"], "variant": "core", "status": "NOT_RUN", "nodeid": "",
                           "notes": "no test"}]
        for o in sorted(found, key=lambda o: o["variant"]):
            row = dict.fromkeys(fields, "")
            passed = o["status"] == "PASS"
            evidence = [o["nodeid"]] + [f"results/access/{EVIDENCE[item['id']]}"
                                        for _ in [0] if item["id"] in EVIDENCE and (out / EVIDENCE[item["id"]]).exists()]
            if item["id"] == "A13" and (out / "scale_grid.csv").exists():
                evidence.append("results/access/scale_grid.csv")
            row.update(test_id=o["test_id"], variant=o["variant"], actual_status=o["status"],
                       semantic_pass=str(passed).lower() if o["status"] != "NOT_RUN" else "",
                       input_snapshot="mock/tc03.py seed 261218 (40 tickers, 30 sessions) + seed fixtures",
                       evidence=" ; ".join(e for e in evidence if e), notes=o["notes"] or item["assertion"])
            if "bitwise" in o:
                row["bitwise_pass"] = str(bool(o["bitwise"])).lower()
                row["numeric_pass"] = str(bool(o["numeric"])).lower()
            rows.append(row)
    return rows


def main(profile: str, out: Path | None = None, *, timings: bool = True, grid: Path | None = None,
         base_rev: str | None = None) -> int:
    if profile not in PROFILES:
        print(json.dumps({"refusal": "profile_not_implemented", "profile": profile, "supported": PROFILES}),
              file=sys.stderr)
        return 2
    from ..acceptance import _environment, _git_revision
    out = (out or ROOT / "results" / "access").resolve()
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    outcomes_path = scratch / "outcomes.json"
    command = [sys.executable, "-m", "pytest", "tests/access", "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_ACCESS_EVIDENCE_DIR": str(out), "QE_ACCEPTANCE_OUT": str(outcomes_path),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    started = datetime.now(timezone.utc)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    log = (done.stdout + done.stderr).replace(sys.executable, "<python>").replace(str(ROOT), "<repo>")
    (out / "test_log.txt").write_text(log)
    grid_cmd, stop_reason, grid_exit = None, None, None
    if base_rev:      # before/after parity of Barra + Ridge against the code of base_rev
        subprocess.run([sys.executable, "-m", "quant_engine.access.parity", "--base-rev", base_rev, "--work",
                        str(scratch / "parity"), "--out", str(out / "case_parity.json")], cwd=ROOT, env=env)
    if timings:
        grid = grid or GRID_CONFIG
        grid_cmd = [sys.executable, "-m", "quant_engine.access.bench", "--config", str(grid)]
        ran = subprocess.run(grid_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        (out / "scale_grid_log.txt").write_text((ran.stdout + ran.stderr).replace(str(ROOT), "<repo>"))
        grid_exit = ran.returncode
        if ran.returncode != 0:
            stop_reason = f"scale grid exit code {ran.returncode}; see scale_grid_log.txt"
    else:
        stop_reason = "timings not requested (--no-timings): scale grid not rerun"
    outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
    from .bench import load_config as load_grid
    rows = correctness_rows(outcomes, out, grid_exit, load_grid(grid or GRID_CONFIG).out_dir if timings else None)
    with (out / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_pass = bool(rows) and all(r["actual_status"] == "PASS" and r["numeric_pass"] != "false" for r in rows) \
        and done.returncode == 0
    parity = json.loads((out / "case_parity.json").read_text()) if (out / "case_parity.json").exists() else {}
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    manifest.update(
        run_id=f"access-acceptance-{profile}-{started.strftime('%Y%m%dT%H%M%SZ')}", timestamp=started.isoformat(),
        model_used_if_host_verified=MODEL_NOTE, git_revision=_git_revision(),
        environment={**_environment(), "worker_threads": {k: env[k] for k in ("OPENBLAS_NUM_THREADS",
                                                                               "OMP_NUM_THREADS")}},
        seed={"tc03": 261218, "barra": 261217, "ridge": 261218}, scenario=["tc03", "s5_hand_example"],
        profile=profile, config_ref=["config/families", "alphas/", "configs/access/grid.yaml"],
        input_snapshot_ref="mock/tc03.py --seed 261218 (generated per test session)",
        commands=[f"python -m quant_engine.acceptance --case access --profile {profile}"
                  + (f" --base-rev {base_rev}" if base_rev else "") + ("" if timings else " --no-timings"),
                  " ".join(command[1:])]
        + ([" ".join(["python"] + grid_cmd[1:]).replace(str(ROOT) + "/", "")] if grid_cmd else []),
        correctness_csv="results/access/correctness.csv",
        timings_csv="results/access/scale_grid.csv" if (out / "scale_grid.csv").exists() else None,
        semantic_exact="PASS" if all_pass else "FAIL",
        numeric_tolerance="PASS" if all_pass and parity.get("max_abs_diff") == 0.0 else "FAIL",
        bitwise_strict="NOT_APPROVED (A10 run modes and Barra/Ridge before/after measured bitwise_equal="
                       f"{parity.get('all_bitwise_equal')}; O2)",
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] != "PASS"],
        stop_reason=stop_reason if all_pass else "access rows failed or not run; see test_log.txt",
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"all_access_pass": all_pass, "rows": {f"{r['test_id']}:{r['variant']}": r["actual_status"]
                                                            for r in rows}}, indent=2))
    return 0 if all_pass else 1
