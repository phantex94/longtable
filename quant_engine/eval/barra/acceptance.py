"""Barra acceptance case: B-test suite at one profile, then the config's evidence run (tables + timings).

Writes correctness.csv, run_manifest.json and test_log.txt next to the pipeline tables in config.out_dir.
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ...owned import fresh, mark
from ...operators.barra.config import load_config
from ...utils.config import ROOT, ConfigError
from ...utils.environment import _git_revision, environment
from .pipeline import run_barra

SUPPORTED_PROFILES = ("tiny", "dev", "realistic")
TEST_FILES = ("tests/test_barra_kernel.py", "tests/test_barra_engine.py")
SCOPE_NOTE = ("Bitwise equality is measured on this machine's backend for B3 sequential vs B4 Dask / incremental / "
              "restart only; it is not a strict production approval (O2). Certificates use a sqrt(n) rounding "
              "model, not interval arithmetic (results/DECISIONS.md B-series).")


def _matrix() -> list[dict]:
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        return [r for r in csv.DictReader(handle) if r["case"] == "Barra"]


def _max(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ("", None, "None")]
    return f"{max(vals):.3e}" if vals else ""


def correctness_rows(outcomes: list[dict], summary: dict, errors: list[dict], profile: str) -> list[dict]:
    """One row per B id / variant; numeric columns from the evidence tables of the same run."""
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    published = [e for e in errors if e["route"] not in ("QUARANTINE", "EMPTY")]
    parity = summary.get("parity", {})
    rows = []
    for item in _matrix():
        found = [o for o in outcomes if o["test_id"] == item["id"]] or [
            {"test_id": item["id"], "variant": "core", "status": "NOT_RUN", "nodeid": "", "notes": "no test"}]
        for o in sorted(found, key=lambda o: o["variant"]):
            row = dict.fromkeys(fields, "")
            passed = o["status"] == "PASS"
            row.update(test_id=o["test_id"], variant=o["variant"], actual_status=o["status"],
                       semantic_pass=str(passed).lower() if o["status"] != "NOT_RUN" else "",
                       input_snapshot=f"mock/generate.py barra {profile}, seed 261217", evidence=o["nodeid"],
                       notes=o["notes"] or item["assertion"])
            if o["variant"] == "core" and item["id"] in ("B01", "B03", "B04", "B05", "B06", "B07"):
                num_ok = passed and summary["numeric_tolerance_pass"]
                row.update(numeric_pass=str(num_ok).lower(),
                           relative_weighted_err=_max(published, "weighted_err_q_svd"),
                           relative_raw_err=_max(published, "raw_err_q_svd"),
                           rank_agreement=f"disagreements={summary.get('rank_disagreements_raw_vs_q')}",
                           evidence=row["evidence"] + f" ; results/barra/{profile}/errors_summary.csv")
                if not num_ok:
                    row["actual_status"] = "FAIL"
            if item["id"] in ("B02", "B10"):
                row["evidence"] += f" ; results/barra/{profile}/routes.csv"
            if item["id"] == "B11" and o["variant"] == "core":
                modes = {k: v for k, v in parity.items() if "semantic_exact" in v and not k.startswith("sequential")}
                num_ok = bool(modes) and all(v["semantic_exact"] and v["mask_exact"] and v["max_abs_diff"] <= 1e-12
                                             for v in modes.values())
                row.update(numeric_pass=str(num_ok).lower(),
                           bitwise_pass=str(bool(modes) and all(v["bitwise_equal"] for v in modes.values())).lower(),
                           evidence=row["evidence"] + f" ; results/barra/{profile}/parity.json",
                           notes="bitwise measured on this backend; not a strict production approval (O2)"
                           + (f"; skipped: {summary['dask_configs_skipped']}" if summary["dask_configs_skipped"] else ""))
                if not num_ok:
                    row["actual_status"] = "FAIL"
            rows.append(row)
    return rows


def main_barra(profile: str, config_path: Path | None, out: Path | None = None) -> int:
    """B suite at the config's scale, then its evidence run; with `out`, every file goes under `out`."""
    if profile not in SUPPORTED_PROFILES:
        print(json.dumps({"refusal": "profile_not_supported", "profile": profile, "supported": SUPPORTED_PROFILES}),
              file=sys.stderr)
        return 2
    try:
        config = load_config(config_path or ROOT / "configs" / "barra" / f"{profile}.yaml")
    except ConfigError as exc:
        print(json.dumps({"refusal": "invalid_config", "error": str(exc)}), file=sys.stderr)
        return 2
    if config.profile != profile:
        print(json.dumps({"refusal": "profile_mismatch", "cli": profile, "config": config.profile}), file=sys.stderr)
        return 2
    if out is not None:     # --out: tables, manifests, fixtures and stores all under out
        out = Path(out).resolve()
        config = replace(config, out_dir=out, work_dir=out / "work")
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch)
    run_dir = fresh(scratch / "run")
    outcomes_path = run_dir / "outcomes.json"
    started = datetime.now(timezone.utc)
    command = [sys.executable, "-m", "pytest", *TEST_FILES, "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_BARRA_PROFILE": profile, "QE_EVIDENCE_DIR": str(out),
           "QE_ACCEPTANCE_OUT": str(outcomes_path), "QE_BARRA_REF_EVERY": str(config.reference_every)}
    if config.days:
        env["QE_BARRA_DAYS"] = str(config.days)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    log = (done.stdout + done.stderr).replace(sys.executable, "<python>").replace(str(ROOT), "<repo>")
    (out / "test_log.txt").write_text(log)
    outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
    summary = run_barra(config)
    with Path(summary["errors_detail_csv"]).open() as handle:
        errors = list(csv.DictReader(handle))
    rows = correctness_rows(outcomes, summary, errors, profile)
    with (out / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_pass = (bool(rows) and all(r["actual_status"] == "PASS" and r["numeric_pass"] != "false" for r in rows)
                and done.returncode == 0 and summary["numeric_tolerance_pass"])
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    parity = summary["parity"]
    modes = {k: v for k, v in parity.items() if "semantic_exact" in v and not k.startswith("sequential")}
    revision = _git_revision() or ""
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    manifest.update(
        run_id=f"barra-acceptance-{profile}-{started.strftime('%Y%m%dT%H%M%SZ')}", timestamp=started.isoformat(),
        model_used_if_host_verified="claude-opus-5-5 (declared by the host session)", git_revision=revision or None,
        environment={**environment(), "worker_threads": config.dask.threads_per_worker}, seed=config.seed,
        scenario=[v.name for v in config.variants], profile=profile, config_ref=[str(config.source),
                                                                                 "config/lab.json"],
        input_snapshot_ref=f"mock/generate.py barra {profile}, {config.shape['days']} days (rebuilt under "
                           f"{config.work_dir.relative_to(ROOT) if config.work_dir.is_relative_to(ROOT) else 'the --out folder'})",
        commands=[f"python -m quant_engine.acceptance --profile {profile} --case barra",
                  " ".join(command[1:])],
        correctness_csv=f"{rel}/correctness.csv", timings_csv=f"{rel}/timings.csv",
        semantic_exact="PASS" if all_pass else "FAIL",
        numeric_tolerance="PASS" if summary["numeric_tolerance_pass"] else "FAIL",
        bitwise_strict="NOT_APPROVED (measured bitwise_equal=%s on B4/incremental/restart; O2)" %
                       all(v["bitwise_equal"] for v in modes.values()),
        reference_days=("every use day" if not config.reference_every else
                        f"B suite reference checks (B01-B08): first 10 use days + every {config.reference_every}-th "
                        f"of {config.shape['days']}; B09-B12 and the evidence tables use every day"),
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] != "PASS"] +
        [{"route_totals": summary["route_totals"]}],
        stop_reason=None if all_pass else "B rows failed; see test_log.txt",
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"all_barra_pass": all_pass, "rows": {f"{r['test_id']}:{r['variant']}": r["actual_status"]
                                                           for r in rows}}, indent=2))
    return 0 if all_pass else 1

