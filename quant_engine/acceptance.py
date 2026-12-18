"""Acceptance: every test_matrix item at one profile, then the results/ deliverables.

python -m quant_engine acceptance -c configs/acceptance/<profile>.yaml     (= python -m quant_engine.acceptance --profile <profile>)
One case only: python -m quant_engine.acceptance --case core|barra|ridge|access --profile tiny|dev [...]
python -m quant_engine.acceptance --profile tiny --case access [--out results/access] [--no-timings] [--config grid.yaml]
    [--base-rev <rev>]
Exit codes: 0 all mandatory rows PASS, 1 a row failed, 2 refused request.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE = "Temporal"
SUPPORTED_PROFILES = ("tiny",)
PACKAGES = ("numpy", "polars", "pyarrow", "dask", "scipy", "pytest", "psutil", "threadpoolctl")
DEFERRED: dict[str, str] = {}  # variants owned by another task and not yet built
SCOPE_NOTE = ("Core variants use probe operators on tiny synthetic Parquet; bitwise is measured on the toy "
              "path only and is not a strict production approval (O2).")


def _versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _environment() -> dict:
    import psutil
    from threadpoolctl import threadpool_info
    return {"os": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1), "versions": _versions(),
            "blas": [p.get("internal_api") for p in threadpool_info()], "threadpools": threadpool_info(),
            "worker_threads": None}


def _git_revision() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() or None


def _matrix_rows(case: str = CASE) -> list[dict]:
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        return [r for r in csv.DictReader(handle) if r["case"] == case]


def _correctness(outcomes: list[dict], parity: dict, snapshot: str) -> list[dict]:
    with (ROOT / "acceptance" / "correctness_template.csv").open() as handle:
        fields = next(csv.reader(handle))
    rows = []
    for item in _matrix_rows():
        found = [o for o in outcomes if o["test_id"] == item["id"]] or [
            {"test_id": item["id"], "variant": "core", "status": "NOT_RUN", "nodeid": "", "notes": "no test"}]
        for o in sorted(found, key=lambda o: o["variant"] != "core"):
            row = dict.fromkeys(fields, "")
            owner = DEFERRED.get(f"{o['test_id']}:{o['variant']}")
            passed = o["status"] == "PASS"
            row.update(test_id=o["test_id"], variant=o["variant"], actual_status=o["status"],
                       semantic_pass=str(passed).lower() if o["status"] != "NOT_RUN" else "",
                       input_snapshot=snapshot, evidence=o["nodeid"],
                       notes=f"owner {owner}" if owner else (o["notes"] or item["assertion"]))
            if o["test_id"] == "T-12" and parity:
                modes = {k: v for k, v in parity.items() if isinstance(v, dict)}
                row["numeric_pass"] = str(all(v["numeric_tolerance_pass"] for v in modes.values())).lower()
                row["bitwise_pass"] = str(all(v["bitwise_equal"] for v in modes.values())).lower()
                row["evidence"] += " ; results/core/parity.json"
                row["notes"] = "bitwise on toy operator path only, not a strict production approval (O2)"
            if o["test_id"] == "T-01":
                row["evidence"] += " ; results/core/source_plan_sample.json"
            if o["test_id"] == "T-04":
                row["evidence"] += " ; results/core/fallback_receipt_sample.json"
            rows.append(row)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--case", choices=("core", "barra", "ridge", "access"), default=None,
                        help="one case only (default: every case of configs/acceptance/<profile>.yaml)")
    parser.add_argument("--config", type=Path, help="barra: YAML config (default configs/barra/<profile>.yaml); "
                                                     "access: scale grid YAML (default configs/access/grid.yaml)")
    parser.add_argument("--no-timings", action="store_true", help="ridge / access: skip the timed benchmark runs")
    parser.add_argument("--base-rev", help="access only: git revision for the Barra/Ridge before/after parity")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.case is None:
        if os.environ.get("QE_ACCEPTANCE_OUT"):   # inside an acceptance pytest run: never recurse
            print(json.dumps({"refusal": "nested_acceptance"}), file=sys.stderr)
            return 2
        from .config import ConfigError, load
        try:
            cfg = load(ROOT / "configs" / "acceptance" / f"{args.profile}.yaml", "acceptance")
        except ConfigError as exc:
            print(json.dumps({"refusal": "invalid_config", "error": str(exc)}), file=sys.stderr)
            return 2
        summary = run_acceptance(cfg)
        print(json.dumps(summary, indent=2, default=str))
        return 0 if summary["all_pass"] else 1
    if args.case == "access":
        from .access.acceptance import main as access_main
        return access_main(args.profile, args.out, timings=not args.no_timings, grid=args.config,
                           base_rev=args.base_rev)
    if args.case == "barra":
        from .barra.acceptance import main_barra
        return main_barra(args.profile, args.config, args.out)
    if args.case == "ridge":
        from .ridge.acceptance import main as ridge_main
        return ridge_main(args.profile, args.out, timings=not args.no_timings)
    args.out = args.out or ROOT / "results" / "core"
    if args.profile not in SUPPORTED_PROFILES:
        print(json.dumps({"refusal": "profile_not_implemented", "profile": args.profile,
                          "supported": SUPPORTED_PROFILES}), file=sys.stderr)
        return 2
    out = args.out.resolve()
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    outcomes_path = scratch / "outcomes.json"
    command = [sys.executable, "-m", "pytest", "tests", "checks", "-v", "-p", "no:cacheprovider"]
    env = {**os.environ, "QE_EVIDENCE_DIR": str(out), "QE_ACCEPTANCE_OUT": str(outcomes_path)}
    started = datetime.now(timezone.utc)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    log = (done.stdout + done.stderr).replace(sys.executable, "<python>").replace(str(ROOT), "<repo>")
    (out / "test_log.txt").write_text(log)
    outcomes = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else []
    parity_path = out / "parity.json"
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else {}
    snapshot = "mock/generate.py tiny base+timing+invalid, seeds barra 261217 ridge 261218"
    rows = _correctness(outcomes, parity, snapshot)
    with (out / "correctness.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    core = [r for r in rows if f"{r['test_id']}:{r['variant']}" not in DEFERRED]
    all_pass = bool(core) and all(r["actual_status"] == "PASS" for r in core)
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    lab = json.loads((ROOT / "config" / "lab.json").read_text())
    modes = {k: v for k, v in parity.items() if isinstance(v, dict)}
    manifest.update(
        run_id=f"core-acceptance-{args.profile}-{started.strftime('%Y%m%dT%H%M%SZ')}",
        timestamp=started.isoformat(), model_used_if_host_verified="claude-opus-5-5 (declared by the host session)",
        git_revision=_git_revision(), environment=_environment(),
        seed={"barra": lab["barra"]["seed"], "ridge": lab["ridge"]["seed"]}, scenario=["base", "timing", "invalid"],
        profile=args.profile, config_ref=["config/lab.json", "config/datasets.json"],
        input_snapshot_ref=snapshot, commands=[" ".join(["python", "-m", "quant_engine.acceptance", "--profile",
                                                           args.profile]), " ".join(command[1:])],
        correctness_csv="results/core/correctness.csv", timings_csv=None,
        semantic_exact="PASS" if all_pass else "FAIL",
        numeric_tolerance="PASS" if modes and all(v["numeric_tolerance_pass"] for v in modes.values()) else "NOT_RUN",
        bitwise_strict="NOT_RUN",
        all_failures_and_quarantines=[r for r in rows if r["actual_status"] == "FAIL"],
        stop_reason=None if all_pass else "core T rows failed; see test_log.txt",
        notes=SCOPE_NOTE + f" pytest exit code {done.returncode}.")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    summary = {r["test_id"] + ":" + r["variant"]: r["actual_status"] for r in rows}
    print(json.dumps({"all_core_pass": all_pass, "rows": summary}, indent=2))
    return 0 if all_pass and done.returncode == 0 else 1


def run_acceptance(cfg) -> dict:
    """Every case of one acceptance config, then results/ (correctness, timings, run manifest, REPORT.md)."""
    from .report import write_deliverables
    started = datetime.now(timezone.utc)
    steps: list[dict] = []

    def step(name, fn, *a):
        t0 = datetime.now(timezone.utc)
        code = fn(*a)
        steps.append({"step": name, "exit_code": code, "started": t0.isoformat(),
                      "finished": datetime.now(timezone.utc).isoformat()})
    if cfg.core:
        step("core T-01..T-14 (tiny fixtures)", main, ["--case", "core", "--profile", "tiny"])
    if cfg.barra is not None:
        from .barra.acceptance import main_barra
        step(f"barra {cfg.profile}", main_barra, cfg.profile, cfg.barra)
    if cfg.ridge is not None:
        from .ridge.acceptance import main as ridge_main
        step(f"ridge {cfg.profile}", lambda: ridge_main(cfg.profile, None, timings=cfg.ridge_timings))
    if cfg.access:
        from .access.acceptance import main as access_main
        step(f"access {cfg.profile}", lambda: access_main(cfg.profile, None, timings=cfg.access_timings,
                                                          grid=cfg.access_grid, base_rev=cfg.access_base_rev))
    if cfg.multivalue is not None:
        from .multivalue.acceptance import main as multivalue_main
        step(f"multivalue {cfg.profile}", multivalue_main, cfg.multivalue)
    s4 = cfg.results / "s4" / cfg.profile
    if cfg.chain is not None:
        from .config import load
        from .evidence import chain_evidence
        result = chain_evidence(load(cfg.chain, "pipeline"), s4)
        steps.append({"step": f"chain {cfg.profile}", "exit_code": 0 if result["parity_semantic_pass"] else 1})
    if cfg.sweep is not None:
        from .config import load
        from .ridge.sweep import run_sweep
        result = run_sweep(load(cfg.sweep, "sweep"))
        steps.append({"step": f"ridge K sweep {cfg.profile}", "exit_code": 0 if result["parity_all"] else 1})
    if cfg.benchmark is not None:
        from .benchmark import run_benchmark
        from .config import load
        result = run_benchmark(load(cfg.benchmark, "benchmark"))
        steps.append({"step": f"benchmark {cfg.profile}", "exit_code": 0 if result["parity_ok"] else 1})
    run = {"profile": cfg.profile, "config": cfg.source, "config_text": cfg.text, "started": started.isoformat(),
           "finished": datetime.now(timezone.utc).isoformat(), "steps": steps,
           "command": f"python -m quant_engine acceptance -c {cfg.source}"}
    s4.mkdir(parents=True, exist_ok=True)
    (s4 / "acceptance_run.json").write_text(json.dumps(run, indent=2))
    merged = write_deliverables(cfg.results)
    return {"profile": cfg.profile, "steps": steps, "all_pass": merged["all_mandatory_pass"] and
            all(s["exit_code"] == 0 for s in steps), "deliverables": merged}


if __name__ == "__main__":
    sys.exit(main())
