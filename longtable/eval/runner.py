"""Shared acceptance runner helpers: matrix/template loading, scratch setup, pytest exec, logs & manifests."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from ..owned import ensure_target, fresh, mark
from ..utils import environment as env_mod
from ..utils.config import ROOT


def load_matrix(case: str) -> list[dict]:
    with (ROOT / "acceptance" / "test_matrix.csv").open() as handle:
        return [r for r in csv.DictReader(handle) if r["case"] == case]


def template_fields(name: str = "correctness_template.csv") -> list[str]:
    with (ROOT / "acceptance" / name).open() as handle:
        return next(csv.reader(handle))


def read_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text()) if path.is_file() else None


def rel_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def redact_log(text: str) -> str:
    return text.replace(sys.executable, "<python>").replace(str(ROOT), "<repo>")


def prepare_run(out: Path, *, ensure_out: bool = False, mark_out: bool = False) -> tuple[Path, Path, Path, Path]:
    """Create owned scratch/run directory and return (out, scratch, run_dir, outcomes_path)."""
    out = out.resolve()
    out = ensure_target(out) if ensure_out else out
    out.mkdir(parents=True, exist_ok=True)
    if mark_out:
        mark(out)
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch)
    run_dir = fresh(scratch / "run")
    return out, scratch, run_dir, run_dir / "outcomes.json"


def pytest_cmd(target: str) -> list[str]:
    return [sys.executable, "-m", "pytest", target, "-v", "-p", "no:cacheprovider"]


def run_pytest(target: str, outcomes_path: Path, extra_env: Mapping[str, str], *,
               log_path: Path | None = None) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """Run pytest for one acceptance target, optionally write redacted log, and return (done, outcomes)."""
    cmd = pytest_cmd(target)
    env = {**os.environ, **extra_env, "QE_ACCEPTANCE_OUT": str(outcomes_path)}
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if log_path is not None:
        log_path.write_text(redact_log(done.stdout + done.stderr))
    return done, read_json(outcomes_path) or []


def sync_evidence(run_dir: Path, out: Path, names: Iterable[str]) -> None:
    """Copy produced evidence files from run_dir to out, unlinking stale copies when absent."""
    for name in names:
        src, dst = run_dir / name, out / name
        if src.is_file():
            shutil.copy2(src, dst)
        elif dst.is_file():
            dst.unlink()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rows_pass(rows: list[dict]) -> bool:
    return bool(rows) and all(r["actual_status"] == "PASS" and r["numeric_pass"] != "false" for r in rows)


def write_manifest(
    out: Path, case: str, profile: str, started: datetime, *,
    worker_threads=None, git_rev: str | None = None, **fields,
) -> dict:
    """Populate run_manifest_template.json, write out/run_manifest.json, and return the dict."""
    manifest = json.loads((ROOT / "acceptance" / "run_manifest_template.json").read_text())
    env = env_mod._environment()
    if worker_threads is not None:
        env = {**env, "worker_threads": worker_threads}
    manifest.update(
        run_id=f"{case}-acceptance-{profile}-{started.strftime('%Y%m%dT%H%M%SZ')}",
        timestamp=started.isoformat(),
        git_revision=env_mod._git_revision() if git_rev is None else git_rev,
        environment=env,
        profile=profile,
        **fields,
    )
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def emit_summary(flag_key: str, all_pass: bool, rows: list[dict], **extra) -> int:
    payload = {flag_key: all_pass, "rows": {f"{r['test_id']}:{r['variant']}": r["actual_status"] for r in rows}, **extra}
    print(json.dumps(payload, indent=2))
    return 0 if all_pass else 1
