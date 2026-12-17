"""Ridge test fixtures: profile from QE_RIDGE_PROFILE (tiny default), configs from configs/ridge/<profile>.yaml."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from quant_engine.ridge import RidgeLab, load_config, run_full

from ..fixtures import generate

ROOT = Path(__file__).resolve().parents[2]
PROFILE = os.environ.get("QE_RIDGE_PROFILE", "tiny")


@pytest.fixture(scope="session")
def ridge_cfg():
    return load_config(ROOT / "configs" / "ridge" / f"{PROFILE}.yaml", base=ROOT)


@pytest.fixture(scope="session")
def ridge_src(tmp_path_factory):
    """Generated fixture per scenario at the active profile; read-only by convention."""
    base = tmp_path_factory.mktemp("ridge_mock")
    cache = {}

    def get(scenario: str) -> Path:
        if scenario not in cache:
            cache[scenario] = generate(base / f"ridge_{PROFILE}_{scenario}", "ridge", scenario, profile=PROFILE)
        return cache[scenario]
    return get


@pytest.fixture(scope="session")
def full_run(ridge_src, ridge_cfg, tmp_path_factory):
    """One full run per scenario (shared, read-only); returns the lab."""
    base = tmp_path_factory.mktemp("ridge_runs")
    cache = {}

    def get(scenario: str) -> RidgeLab:
        if scenario not in cache:
            lab = make_lab(ridge_cfg, ridge_src(scenario), base / scenario)
            run_full(lab)
            cache[scenario] = lab
        return cache[scenario]
    return get


def make_lab(cfg, fixture: Path, out: Path, series=None, **kw) -> RidgeLab:
    return RidgeLab(fixture, out, cfg.profile, series or cfg.series, **kw)


def copy_fixture(src: Path, dst: Path) -> Path:
    """Copy keeping the folder name, so the snapshot label stays the same."""
    target = dst / src.name
    shutil.copytree(src, target)
    return target


@pytest.fixture
def ridge_evidence():
    """Writes JSON evidence to QE_RIDGE_EVIDENCE_DIR (acceptance CLI) or nowhere."""
    folder = os.environ.get("QE_RIDGE_EVIDENCE_DIR")

    def write(name: str, payload) -> None:
        if folder:
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / name).write_text(json.dumps(payload, indent=2, default=str))
    return write
