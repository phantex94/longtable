"""TC03 fixtures: one generated mock per session (read-only; copy before editing) and the evidence folder."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from mock.tc03 import generate


@pytest.fixture(scope="session")
def tc03_root(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("tc03") / "fixture"
    generate(out)
    return out


@pytest.fixture
def tc03_copy(tc03_root, tmp_path) -> Path:
    return Path(shutil.copytree(tc03_root, tmp_path / "fixture"))


@pytest.fixture
def access_evidence(tmp_path):
    """write(name, obj): JSON evidence into results/access when run by the acceptance case, else a temp dir."""
    out = Path(os.environ.get("QE_ACCESS_EVIDENCE_DIR", tmp_path / "evidence"))
    out.mkdir(parents=True, exist_ok=True)

    def write(name: str, obj) -> Path:
        path = out / name
        path.write_text(json.dumps(obj, indent=2, default=str))
        return path
    return write
