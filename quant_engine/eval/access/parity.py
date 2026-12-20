"""Before/after parity of the Barra and Ridge cases across a code change (LTQE-6 done-when 3).

python -m quant_engine.eval.access.parity --base-rev <git rev> --work <scratch dir> [--out results/access/case_parity.json]
Runs the same case list with the code of <git rev> (git archive) and of this worktree, then compares
every committed receipt and frame: semantic exact, mask exact, max abs diff and bitwise.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VOLATILE = ("commit_seq", "path")
BARRA_DEV_VARIANTS = ("base", "timing", "invalid", "independent", "cov010")


def _fixture(code_root: Path, fixtures: Path, case: str, profile: str, scenario: str, mask_case: str = "shared",
             coverage=None) -> Path:
    out = fixtures / f"{case}-{profile}-{scenario}-{mask_case}-{coverage}"
    if not (out / "run_manifest.json").exists():
        cmd = [sys.executable, str(code_root / "mock" / "generate.py"), "--case", case, "--profile", profile,
               "--scenario", scenario, "--out", str(out)]
        cmd += ["--mask-case", mask_case] if case == "barra" else []
        cmd += ["--coverage", str(coverage)] if coverage is not None else []
        subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_cases(code_root: Path, out_root: Path, fixtures: Path) -> dict:
    """Barra tiny (all variants) + dev (5 variants) on B3/B2; Ridge tiny (3 scenarios, 3 modes) + dev full."""
    sys.path.insert(0, str(code_root))
    if (code_root / "quant_engine" / "models").is_dir():
        from quant_engine.operators.barra.config import load_config as barra_cfg
        from quant_engine.eval.barra.pipeline import run_days, use_days
        from quant_engine.models.ridge import load_config as ridge_cfg
        from quant_engine.models.ridge.lab import run_pipeline
    else:  # Archived revisions predating the package split.
        from quant_engine.barra.config import load_config as barra_cfg
        from quant_engine.barra.pipeline import run_days, use_days
        from quant_engine.ridge import load_config as ridge_cfg
        from quant_engine.ridge.lab import run_pipeline
    from quant_engine.records import TrainingNeed
    out_root.mkdir(parents=True, exist_ok=True)
    schema = {"bindings": hasattr(TrainingNeed, "cutoff_key")}
    prior = out_root.parent / "runs_before" / "schema.json"
    if out_root.name == "runs_after" and prior.is_file():
        schema["barra_contract"] = json.loads(prior.read_text())["barra_contract"]
    seconds = {}
    for profile in ("tiny", "dev"):
        cfg = barra_cfg(code_root / "configs" / "barra" / f"{profile}.yaml")
        contract = "bundle" if hasattr(cfg.policy, "decomp_mode") else "legacy"
        if schema.setdefault("barra_contract", contract) != contract:
            from quant_engine.operators.barra.basis import LegacyPolicy
            cfg = replace(cfg, policy=LegacyPolicy(**asdict(cfg.policy)))
        variants = [v for v in cfg.variants if profile == "tiny" or v.name in BARRA_DEV_VARIANTS]
        for v in variants:
            fx = _fixture(code_root, fixtures, "barra", profile, v.scenario, v.mask_case, v.coverage)
            for path in ("B3", "B2"):
                t0 = time.perf_counter()
                run_days(fx, out_root / "barra" / profile / v.name / path, use_days(fx), path=path,
                         policy=cfg.policy, shape=cfg.shape)
                seconds[f"barra/{profile}/{v.name}/{path}"] = round(time.perf_counter() - t0, 3)
    for profile, scenarios, modes in (("tiny", ("base", "timing", "invalid"), ("full", "incremental", "sharded")),
                                      ("dev", ("base",), ("full",))):
        cfg = ridge_cfg(code_root / "configs" / "ridge" / f"{profile}.yaml", base=code_root)
        for scenario in scenarios:
            fx = _fixture(code_root, fixtures, "ridge", profile, scenario)
            for mode in modes:
                out = out_root / "ridge" / profile / scenario / mode
                t0 = time.perf_counter()
                run_pipeline(replace(cfg, fixture=fx, out=out, run=replace(cfg.run, mode=mode)))
                seconds[f"ridge/{profile}/{scenario}/{mode}"] = round(time.perf_counter() - t0, 3)
    (out_root / "schema.json").write_text(json.dumps(schema))
    (out_root / "seconds.json").write_text(json.dumps(seconds, indent=2))
    return seconds


def compare_store(a: Path, b: Path, *, legacy: bool = False) -> dict:
    """Every receipt kind: same keys and provenance, same row keys, NaN masks, max abs diff, bitwise."""
    from quant_engine.api import OutputStore, frames_identical
    sa, sb = OutputStore(a), OutputStore(b)
    ra, rb = {r.key: r for r in sa.receipts()}, {r.key: r for r in sb.receipts()}
    out = {"receipts": len(ra), "semantic_exact": ra.keys() == rb.keys(), "mask_exact": True, "max_abs_diff": 0.0,
           "bitwise_equal": True, "bindings_exact": True, "differences": []}
    for key in sorted(set(ra) & set(rb)):
        da = {k: v for k, v in asdict(ra[key]).items() if k not in VOLATILE}
        db = {k: v for k, v in asdict(rb[key]).items() if k not in VOLATILE}
        for field in ("binding", "all_visible_ns", "versions"):
            left = da["diagnostics"].pop(field, None)
            right = db["diagnostics"].pop(field, None)
            if left != right and not (legacy and left is None):
                out["bindings_exact"] = False
                out["differences"].append({"key": key, "binding_field": field})
        if legacy and isinstance(da["diagnostics"].get("evidence"), dict) and isinstance(db["diagnostics"].get("evidence"), dict):
            for ev_field in ("inf_columns", "inf_by_column"):
                if ev_field not in da["diagnostics"]["evidence"]:
                    db["diagnostics"]["evidence"].pop(ev_field, None)
        if da != db:
            out["semantic_exact"] = False
            out["differences"].append({"key": key, "fields": sorted(k for k in da if da[k] != db.get(k))})
        if bool(ra[key].path) != bool(rb[key].path):
            out["semantic_exact"] = False
            continue
        if not ra[key].path:
            continue
        fa, fb = sa.read(ra[key]), sb.read(rb[key])
        if fa.columns != fb.columns or fa.height != fb.height:
            out["semantic_exact"] = False
            out["differences"].append({"key": key, "frame": "shape or columns"})
            continue
        if not frames_identical(fa, fb):
            out["bitwise_equal"] = False
        for name, dtype in zip(fa.columns, fa.dtypes):
            if dtype.is_float():
                va, vb = fa[name].to_numpy(), fb[name].to_numpy()
                if not np.array_equal(np.isnan(va), np.isnan(vb)):
                    out["mask_exact"] = False
                    continue
                ok = ~np.isnan(va)
                if ok.any():
                    out["max_abs_diff"] = max(out["max_abs_diff"], float(np.abs(va[ok] - vb[ok]).max()))
            elif not fa[name].equals(fb[name]):
                out["semantic_exact"] = False
                out["differences"].append({"key": key, "column": name})
    out["bitwise_equal"] = bool(out["bitwise_equal"] and out["semantic_exact"] and out["mask_exact"] and out["bindings_exact"])
    out["differences"] = out["differences"][:20]
    return out


def compare_runs(before: Path, after: Path, *, legacy: bool = False) -> dict:
    """One row per store folder (every folder holding a receipts.jsonl)."""
    rows = {}
    for log in sorted(before.rglob("receipts.jsonl")):
        rel = log.parent.relative_to(before)
        twin = after / rel
        rows[rel.as_posix()] = compare_store(log.parent, twin, legacy=legacy) if (twin / "receipts.jsonl").exists() else \
            {"semantic_exact": False, "missing_after": True}
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-rev", required=True, help="git revision whose code is the 'before' side")
    parser.add_argument("--work", type=Path, required=True, help="scratch folder (fixtures, both code trees, runs)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "access" / "case_parity.json")
    parser.add_argument("--atol", type=float, default=0.0,
                        help="largest abs value difference accepted when not bitwise (default 0: outputs must be equal)")
    parser.add_argument("--side", choices=("before", "after"), help=argparse.SUPPRESS)
    parser.add_argument("--code-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    work = args.work.resolve()
    if args.side:   # child process: one code tree per interpreter, so imports never mix
        run_cases(args.code_root, work / f"runs_{args.side}", work / "fixtures")
        return 0
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    base_rev = git("rev-parse", args.base_rev)
    head = git("rev-parse", "HEAD")
    code_dirty = git("status", "--porcelain", "--", "quant_engine", "configs", "mock", "reference")
    base = work / "code_before"
    marker = base / "REVISION"
    if not marker.is_file() or marker.read_text().strip() != base_rev:   # never reuse another revision's tree
        shutil.rmtree(base, ignore_errors=True)
        base.mkdir(parents=True)
        archive = subprocess.run(["git", "archive", base_rev], cwd=ROOT, check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(base)], input=archive, check=True)
        marker.write_text(base_rev + "\n")
    from ...utils.environment import blas_env
    env_note = blas_env(1)
    env = {**os.environ, **env_note}
    for side, root in (("before", base), ("after", ROOT)):    # both sides always run fresh (fixtures reused)
        shutil.rmtree(work / f"runs_{side}", ignore_errors=True)
        subprocess.run([sys.executable, "-P", str(Path(__file__).resolve()), "--base-rev", base_rev,
                        "--work", str(work), "--side", side, "--code-root", str(root)], cwd=root, env=env,
                       check=True)
    schema = json.loads((work / "runs_before" / "schema.json").read_text())
    legacy = not schema["bindings"]
    rows = compare_runs(work / "runs_before", work / "runs_after", legacy=legacy)
    seconds = {s: json.loads((work / f"runs_{s}" / "seconds.json").read_text()) for s in ("before", "after")}
    report = summarize(rows, args.atol)
    report.update(barra_contract=schema["barra_contract"], legacy_binding_schema=legacy, base_rev=base_rev, after_rev=head,
                  after_code_uncommitted=code_dirty.splitlines(), threads=env_note, seconds=seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "seconds")}, indent=2))
    return 0 if report["passed"] else 1


def summarize(rows: dict, atol: float = 0.0) -> dict:
    """passed = keys, provenance and masks exact, and values bitwise equal or within atol everywhere."""
    out = {"stores": len(rows), "atol": atol,
           "all_semantic_exact": all(r.get("semantic_exact") for r in rows.values()),
           "all_bindings_exact": all(r.get("bindings_exact", True) for r in rows.values()),
           "all_mask_exact": all(r.get("mask_exact") for r in rows.values()),
           "all_bitwise_equal": all(r.get("bitwise_equal") for r in rows.values()),
           "max_abs_diff": max((r.get("max_abs_diff", 0.0) for r in rows.values()), default=0.0), "rows": rows}
    out["passed"] = bool(rows) and out["all_bindings_exact"] and out["all_semantic_exact"] and out["all_mask_exact"] and \
        (out["all_bitwise_equal"] or out["max_abs_diff"] <= atol)
    return out


if __name__ == "__main__":
    sys.exit(main())
