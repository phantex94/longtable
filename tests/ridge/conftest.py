"""Ridge test fixtures: profile from QE_RIDGE_PROFILE (tiny default), configs from configs/ridge/<profile>.yaml."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from quant_engine.models.ridge import RidgeLab, load_config, run_full

from ..fixtures import generate

ROOT = Path(__file__).resolve().parents[2]
PROFILE = os.environ.get("QE_RIDGE_PROFILE", "tiny")
SAMPLE = int(os.environ.get("QE_RIDGE_SAMPLE", "0"))   # configs/ridge/<profile>.yaml reference_sample (0 = all)
SHARED = os.environ.get("QE_RIDGE_SHARED")              # large profile: fixtures + full runs computed once, read-only
WORKERS = int(os.environ.get("QE_RIDGE_WORKERS", "0"))   # large profile: new pipelines in Dask processes (0 = run_full)


def full(lab) -> None:
    """A whole pipeline for a test's own lab: run_full, or at large scale Dask processes (R11 proves them equal)."""
    from quant_engine.models.ridge.lab import run_sharded
    if WORKERS:
        run_sharded(lab, workers=WORKERS, shard_days=60, scheduler="processes")
    else:
        run_full(lab)


def sample(items, n: int | None = None) -> list:
    """Oracle checks at large scale: first, last and evenly spaced items (every item when SAMPLE is 0)."""
    items = list(items)
    n = n or SAMPLE
    if not SAMPLE or len(items) <= n:
        return items
    picks = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    return [items[i] for i in picks]


@pytest.fixture(scope="session")
def ridge_cfg():
    return load_config(ROOT / "configs" / "ridge" / f"{PROFILE}.yaml", base=ROOT)


@pytest.fixture(scope="session")
def ridge_src(tmp_path_factory):
    """Generated fixture per scenario at the active profile; read-only by convention."""
    base = Path(SHARED) / "fixtures" if SHARED else tmp_path_factory.mktemp("ridge_mock")
    cache = {}

    def get(scenario: str) -> Path:
        if scenario not in cache:
            folder = base / f"ridge_{PROFILE}_{scenario}"
            done = (folder / "run_manifest.json").is_file()
            cache[scenario] = folder if SHARED and done else generate(folder, "ridge", scenario, profile=PROFILE)
        return cache[scenario]
    return get


@pytest.fixture(scope="session")
def full_run(ridge_src, ridge_cfg, tmp_path_factory):
    """One full run per scenario (shared, read-only); returns the lab."""
    base = Path(SHARED) / "runs" if SHARED else tmp_path_factory.mktemp("ridge_runs")
    cache = {}

    def get(scenario: str) -> RidgeLab:
        if scenario not in cache:
            marker = base / f"{scenario}.done"
            lab = make_lab(ridge_cfg, ridge_src(scenario), base / scenario)
            if not marker.is_file():      # shared: computed once by the acceptance driver, then read-only
                run_full(lab)
                if SHARED:
                    marker.write_text("run_full complete")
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
