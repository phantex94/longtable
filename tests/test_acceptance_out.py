"""`acceptance --case barra --out <dir>` writes only under <dir> (tables, manifests, fixtures, stores)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from quant_engine import acceptance

ROOT = Path(__file__).resolve().parents[1]
IGNORED = ("__pycache__", ".venv", ".git")


@pytest.mark.skipif(bool(os.environ.get("QE_ACCEPTANCE_OUT")), reason="runs a nested acceptance; not inside one")
def test_barra_case_writes_only_under_out(tmp_path):
    marker = time.time()
    time.sleep(0.01)
    out = tmp_path / "barra_out"
    assert acceptance.main(["--case", "barra", "--profile", "tiny", "--out", str(out)]) == 0
    touched = [p for p in ROOT.rglob("*") if p.is_file() and not set(p.relative_to(ROOT).parts) & set(IGNORED)
               and p.stat().st_mtime > marker]
    assert not touched, touched[:10]
    assert (out / "correctness.csv").is_file() and (out / "run_manifest.json").is_file()
    assert (out / "work" / "fixtures").is_dir()
