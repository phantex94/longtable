"""TC04 fixtures: the case YAML (QE_MULTIVALUE_CONFIG, default tiny), one generated mock per session
(read-only; copy before editing) and an evidence writer."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from mock.tc04 import generate
from quant_engine.operators.multivalue.config import load_config

DEFAULT_CONFIG = "configs/multivalue/tiny.yaml"


@pytest.fixture(scope="session")
def mv_cfg():
    return load_config(os.environ.get("QE_MULTIVALUE_CONFIG", DEFAULT_CONFIG))


@pytest.fixture(scope="session")
def P(mv_cfg):
    return mv_cfg.params


@pytest.fixture(scope="session")
def tc04_root(tmp_path_factory, mv_cfg) -> Path:
    out = tmp_path_factory.mktemp("tc04") / "fixture"
    generate(out, profile=mv_cfg.mock.profile, seed=mv_cfg.mock.seed)
    return out


@pytest.fixture
def tc04_copy(tc04_root, tmp_path) -> Path:
    return Path(shutil.copytree(tc04_root, tmp_path / "fixture"))


@pytest.fixture
def mv_evidence(tmp_path):
    """write(name, obj): JSON evidence into QE_MULTIVALUE_EVIDENCE_DIR (acceptance run), else a temp dir."""
    out = Path(os.environ.get("QE_MULTIVALUE_EVIDENCE_DIR", tmp_path / "evidence"))
    out.mkdir(parents=True, exist_ok=True)

    def write(name: str, obj) -> Path:
        path = out / name
        path.write_text(json.dumps(obj, indent=2, default=str))
        return path
    return write
