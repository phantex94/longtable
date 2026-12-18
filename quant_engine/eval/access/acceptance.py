"""Access acceptance case (TC03 A01..A13 + LT-003 §5): A-test suite, evidence and optional scale grid.

python -m quant_engine.acceptance --case access --profile tiny [--out results/access] [--no-timings] [--base-rev <rev>]
Writes correctness.csv, run_manifest.json, test_log.txt and the a*.json evidence; with timings the
scale grid (configs/access/grid.yaml) writes scale_grid.csv. Exit 0 all rows PASS, 1 a failure, 2 refused.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ...owned import fresh, mark

ROOT = Path(__file__).resolve().parents[3]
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


def _rev_match(actual: str | None, expected: str | None) -> bool:
    if expected is None:
        return True
    if not actual:
        return False
    return actual.startswith(expected) or expected.startswith(actual)


def evidence_rows(out: Path, grid_exit: int | None, grid_dir: Path | None = None, *,
                  parity_exit: int | None = None, expected_base_rev: str | None = None,
                  expected_after_rev: str | None = None) -> list[dict]:
    """Rows judged from evidence files, not from pytest status: A10 modes, A12 before/after, A13 grid."""
    rows = []
    a10 = _json(out / "a10_run_modes.json")
    if a10 is None:
        rows.append({"test_id": "A10", "variant": "run_mode_parity", "status": "NOT_RUN", "notes": "no a10_run_modes.json"})
    else:
        modes = list(a10["modes"].values())
        sem_ok = bool(modes) and all(m["semantic_exact"] and m["mask_exact"] for m in modes)
        num_ok = sem_ok and all(m["max_abs_diff"] == 0.0 for m in modes)
        rows.append({"test_id": "A10", "variant": "run_mode_parity", "status": "PASS" if num_ok else "FAIL",
                     "numeric": num_ok,
                     "bitwise": num_ok and all(m["bitwise_equal"] for m in modes),
                     "notes": f"{len(a10['modes'])} modes vs full_warm"})
    par = _json(out / "case_parity.json")
    if par is None:
        status = "FAIL" if parity_exit not in (None, 0) else "NOT_RUN"
        rows.append({"test_id": "A12", "variant": "before_after_parity", "status": status,
                     "notes": f"parity exit {parity_exit}; no case_parity.json" if parity_exit not in (None, 0)
                              else "no case_parity.json (python -m quant_engine.eval.access.parity --base-rev <rev>)"})
    else:
        exit_ok = parity_exit in (None, 0) and par.get("exit_code", 0) == 0
        base_ok = _rev_match(par.get("base_rev"), expected_base_rev)
        after_ok = _rev_match(par.get("after_rev"), expected_after_rev)
        numeric = par.get("max_abs_diff") is not None and par["max_abs_diff"] <= par.get("atol", 0.0)
        ok = (bool(par.get("passed")) and not par.get("after_code_uncommitted")
              and numeric and exit_ok and base_ok and after_ok)
        notes = f"{par.get('stores', 0)} stores, base {str(par.get('base_rev', ''))[:12]} -> {str(par.get('after_rev', ''))[:12]}"
        if par.get("after_code_uncommitted"):
            notes += f"; uncommitted code {par['after_code_uncommitted']}"
        if not exit_ok:
            notes += f"; parity exit {parity_exit if parity_exit not in (None, 0) else par.get('exit_code')}"
        if not base_ok:
            notes += f"; base_rev mismatch (expected {str(expected_base_rev)[:12]})"
        if not after_ok:
            notes += f"; after_rev mismatch (expected {str(expected_after_rev)[:12]})"
        rows.append({"test_id": "A12", "variant": "before_after_parity", "status": "PASS" if ok else "FAIL",
                     "numeric": numeric, "bitwise": bool(par.get("all_bitwise_equal")) and ok, "notes": notes})
    grid = _json((grid_dir or out) / "scale_grid_summary.json")     # the grid config's out_dir
    if grid is None:
        status = "FAIL" if grid_exit not in (None, 0) else "NOT_RUN"
        rows.append({"test_id": "A13", "variant": "scale_grid", "status": status,
                     "notes": f"grid exit {grid_exit}; no scale_grid_summary.json" if grid_exit not in (None, 0)
                              else "no scale_grid_summary.json"})
    else:
        counts = grid["rows_by_status"]
        ok = (grid["cells_measured"] > 0 and not counts.get("FAILED") and not counts.get("TIMEOUT")
              and grid["outputs_equal_all_measured"] and grid_exit in (None, 0))
        rows.append({"test_id": "A13", "variant": "scale_grid", "status": "PASS" if ok else "FAIL",
                     "notes": f"cells measured {grid['cells_measured']}/{grid['cells_total']}, rows {counts}, "
                              f"outputs equal {grid['outputs_equal_all_measured']}, grid exit {grid_exit}"})
    return rows


def correctness_rows(outcomes: list[dict], out: Path, grid_exit: int | None = None,
                     grid_dir: Path | None = None, *, parity_exit: int | None = None,
                     expected_base_rev: str | None = None, expected_after_rev: str | None = None) -> list[dict]:
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    judged = evidence_rows(out, grid_exit, grid_dir, parity_exit=parity_exit,
                           expected_base_rev=expected_base_rev, expected_after_rev=expected_after_rev)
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


def _rebased_grid_yaml(grid_src: Path, out: Path, scratch: Path, run_dir: Path) -> tuple[Path, Path]:
    """Validate `grid_src` and write a copy whose data_dir, out_dir and scratch_dir are rebased under `out`."""
    from .bench import load_config as load_grid, parse_config
    load_grid(grid_src)   # validate source YAML before rebasing
    raw = yaml.safe_load(grid_src.read_text())
    grid_out = out
    raw["out_dir"] = str(grid_out)
    raw["data_dir"] = str(scratch / "grid_data")
    raw["scratch_dir"] = str(scratch / "grid_scratch")
    rebased = run_dir / "grid.yaml"
    parse_config(raw, str(rebased))
    rebased.write_text(yaml.safe_dump(raw, sort_keys=False))
    return rebased, grid_out


def main(profile: str, out: Path | None = None, *, timings: bool = True, grid: Path | None = None,
         base_rev: str | None = None) -> int:
    if profile not in PROFILES:
        print(json.dumps({"refusal": "profile_not_implemented", "profile": profile, "supported": PROFILES}),
              file=sys.stderr)
        return 2
    from ...utils.environment import _environment, _git_revision
    git_rev = _git_revision()
    out = (out or ROOT / "results" / "access").resolve()
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch)
    run_dir = fresh(scratch / "run")
    outcomes_path = run_dir / "outcomes.json"
    command = [sys.executable, "-m", "pytest", "tests/access", "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_ACCESS_EVIDENCE_DIR": str(run_dir), "QE_ACCEPTANCE_OUT": str(outcomes_path),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    started = datetime.now(timezone.utc)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    log = (done.stdout + done.stderr).replace(sys.executable, "<python>").replace(str(ROOT), "<repo>")
    (out / "test_log.txt").write_text(log)
    for test_id, fname in EVIDENCE.items():
        if test_id == "A12":
            continue
        src, dst = run_dir / fname, out / fname
        if src.is_file():
            shutil.copy2(src, dst)
        elif dst.is_file():
            dst.unlink()
    grid_cmd, stop_reason, grid_exit, parity_exit, grid_dir = None, None, None, None, None
    if base_rev:      # before/after parity of Barra + Ridge against the code of base_rev
        parity_tmp = run_dir / "case_parity.json"
        ran_par = subprocess.run([sys.executable, "-m", "quant_engine.eval.access.parity", "--base-rev", base_rev,
                                  "--work", str(run_dir / "parity"), "--out", str(parity_tmp)],
                                 cwd=ROOT, env=env, capture_output=True, text=True)
        parity_exit = ran_par.returncode
        if parity_exit == 0 and parity_tmp.is_file():
            shutil.copy2(parity_tmp, out / "case_parity.json")
        else:
            (out / "case_parity.json").write_text(json.dumps({
                "passed": False, "stores": 0, "max_abs_diff": None, "atol": 0.0,
                "all_bitwise_equal": False, "base_rev": base_rev, "after_rev": git_rev or "",
                "exit_code": parity_exit, "error": f"parity subprocess exited {parity_exit}"
            }, indent=2))
            stop_reason = f"parity subprocess exited {parity_exit}"
    grid_src = Path(grid) if grid is not None else GRID_CONFIG
    if timings:
        rebased_grid, grid_dir = _rebased_grid_yaml(grid_src, out, scratch, run_dir)
        for stale in ("scale_grid_summary.json", "scale_grid.csv"):
            (grid_dir / stale).unlink(missing_ok=True)
        grid_cmd = [sys.executable, "-m", "quant_engine.eval.access.bench", "--config", str(rebased_grid)]
        ran = subprocess.run(grid_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        (out / "scale_grid_log.txt").write_text((ran.stdout + ran.stderr).replace(str(ROOT), "<repo>"))
        grid_exit = ran.returncode
        if ran.returncode != 0:
            stop_reason = f"scale grid exit code {ran.returncode}; see scale_grid_log.txt"
    else:
        stop_reason = stop_reason or "timings not requested (--no-timings): scale grid not rerun"
    outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
    rows = correctness_rows(outcomes, out, grid_exit, grid_dir, parity_exit=parity_exit,
                            expected_base_rev=base_rev, expected_after_rev=git_rev if base_rev else None)
    with (out / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_pass = (bool(rows) and all(r["actual_status"] == "PASS" and r["numeric_pass"] != "false" for r in rows)
                and done.returncode == 0 and parity_exit in (None, 0) and grid_exit in (None, 0))
    parity = json.loads((out / "case_parity.json").read_text()) if (out / "case_parity.json").exists() else {}
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    grid_ref = str(grid_src.relative_to(ROOT)) if grid_src.is_absolute() and grid_src.is_relative_to(ROOT) else str(grid_src)
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    manifest.update(
        run_id=f"access-acceptance-{profile}-{started.strftime('%Y%m%dT%H%M%SZ')}", timestamp=started.isoformat(),
        model_used_if_host_verified=MODEL_NOTE, git_revision=git_rev,
        environment={**_environment(), "worker_threads": {k: env[k] for k in ("OPENBLAS_NUM_THREADS",
                                                                               "OMP_NUM_THREADS")}},
        seed={"tc03": 261218, "barra": 261217, "ridge": 261218}, scenario=["tc03", "s5_hand_example"],
        profile=profile, config_ref=["config/families", "alphas/", grid_ref],
        input_snapshot_ref="mock/tc03.py --seed 261218 (generated per test session)",
        commands=[f"python -m quant_engine.acceptance --case access --profile {profile}"
                  + (f" --base-rev {base_rev}" if base_rev else "") + ("" if timings else " --no-timings"),
                  " ".join(command[1:])]
        + ([" ".join(["python"] + grid_cmd[1:]).replace(str(ROOT) + "/", "")] if grid_cmd else []),
        correctness_csv=f"{rel}/correctness.csv",
        timings_csv=f"{rel}/scale_grid.csv" if (out / "scale_grid.csv").exists() else None,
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
