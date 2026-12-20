"""Barra acceptance case: B-test suite at one profile, then the config's evidence run (tables + timings).

Writes correctness.csv, run_manifest.json and test_log.txt next to the pipeline tables in config.out_dir.
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import runner
from ...operators.barra.config import load_config
from ...utils.config import ROOT, ConfigError
from ...utils.environment import _git_revision
from .evaluate import UNPUBLISHED
from .pipeline import run_barra

SUPPORTED_PROFILES = ("tiny", "dev", "realistic")
SCOPE_NOTE = ("Bitwise equality is diagnostic-only (O2 closed; unified numeric + Pearson equivalence governs "
              "parity; release remains gated on D1). Certificates use a sqrt(n) rounding model, not interval "
              "arithmetic (results/DECISIONS.md B-series).")


def _max(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ("", None, "None")]
    return f"{max(vals):.3e}" if vals else ""


def correctness_rows(outcomes: list[dict], summary: dict, errors: list[dict], profile: str) -> list[dict]:
    """One row per B id / variant; numeric columns from the evidence tables of the same run."""
    fields = runner.template_fields()
    published = [e for e in errors if e["route"] not in UNPUBLISHED]
    parity = summary.get("parity", {})
    rows = []
    for item in runner.load_matrix("Barra"):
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
                           notes="diagnostic bitwise_equal recorded (O2 closed)"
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
    out, _, _, outcomes_path = runner.prepare_run(config.out_dir)
    started = datetime.now(timezone.utc)
    extra_env = {"QE_BARRA_PROFILE": profile, "QE_EVIDENCE_DIR": str(out),
                 "QE_BARRA_REF_EVERY": str(config.reference_every)}
    if config.days:
        extra_env["QE_BARRA_DAYS"] = str(config.days)
    done, outcomes = runner.run_pytest("tests/barra", outcomes_path, extra_env, log_path=out / "test_log.txt")
    summary = run_barra(config)
    with Path(summary["errors_detail_csv"]).open() as handle:
        errors = list(csv.DictReader(handle))
    rows = correctness_rows(outcomes, summary, errors, profile)
    runner.write_csv(out / "correctness.csv", rows)
    all_pass = runner.rows_pass(rows) and done.returncode == 0 and summary["numeric_tolerance_pass"]
    parity = summary["parity"]
    modes = {k: v for k, v in parity.items() if "semantic_exact" in v and not k.startswith("sequential")}
    rel = runner.rel_path(out)
    command = runner.pytest_cmd("tests/barra")
    runner.write_manifest(
        out, "barra", profile, started, worker_threads=config.dask.threads_per_worker,
        git_rev=_git_revision() or None, seed=config.seed, scenario=[v.name for v in config.variants],
        config_ref=[str(config.source), "configs/lab.json"],
        input_snapshot_ref=f"mock/generate.py barra {profile}, {config.shape['days']} days (rebuilt under "
                           f"{runner.rel_path(config.work_dir) if config.work_dir.is_relative_to(ROOT) else 'the --out folder'})",
        commands=[f"python -m quant_engine.acceptance --profile {profile} --case barra", " ".join(command[1:])],
        correctness_csv=f"{rel}/correctness.csv", timings_csv=f"{rel}/timings.csv",
        semantic_exact="PASS" if all_pass else "FAIL",
        numeric_tolerance="PASS" if summary["numeric_tolerance_pass"] else "FAIL",
        bitwise_strict="DIAGNOSTIC_ONLY (O2 closed; measured bitwise_equal=%s on B4/incremental/restart)" %
                       all(v["bitwise_equal"] for v in modes.values()),
        reference_days=("every use day" if not config.reference_every else
                        f"B suite reference checks (B01-B08): first 10 use days + every {config.reference_every}-th "
                        f"of {config.shape['days']}; B09-B12 and the evidence tables use every day"),
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] != "PASS"] +
        [{"route_totals": summary["route_totals"]}],
        stop_reason=None if all_pass else "B rows failed; see test_log.txt",
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    return runner.emit_summary("all_barra_pass", all_pass, rows)

