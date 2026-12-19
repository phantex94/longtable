"""Shared fixtures and the acceptance-row collector used by quant_engine.acceptance."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from .fixtures import generate

OUTCOMES: list[dict] = []


@pytest.fixture(scope="session")
def mock_root(tmp_path_factory):
    """Generated tiny fixtures, read-only by convention; copy before editing."""
    base = tmp_path_factory.mktemp("mock")
    cache: dict[tuple[str, str], Path] = {}

    def get(case: str, scenario: str) -> Path:
        if (case, scenario) not in cache:
            cache[(case, scenario)] = generate(base / f"{case}_{scenario}", case, scenario)
        return cache[(case, scenario)]
    return get


@pytest.fixture
def evidence(tmp_path) -> Path:
    """Evidence folder: results/core when run by the acceptance CLI, else a temp dir."""
    out = Path(os.environ.get("QE_EVIDENCE_DIR", tmp_path / "evidence"))
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    marker = item.get_closest_marker("acceptance")
    if marker is None or (report.when != "call" and not (report.when == "setup" and report.failed)):
        return
    test_id, variant = marker.args[0], marker.kwargs.get("variant", "core")
    status = "PASS" if report.passed else ("NOT_RUN" if report.skipped else "FAIL")
    OUTCOMES.append({"test_id": test_id, "variant": variant, "status": status, "nodeid": item.nodeid,
                     "notes": str(report.longrepr)[-300:] if report.failed else ""})


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("QE_ACCEPTANCE_OUT")
    if path:
        Path(path).write_text(json.dumps(OUTCOMES, indent=2))


@pytest.fixture(scope="session")
def dask_client():
    """Two process workers for explicit-client tests, isolated from the default scheduler."""
    from distributed import Client, LocalCluster

    from quant_engine.utils.environment import blas_env

    with LocalCluster(n_workers=2, threads_per_worker=1, processes=True, env=blas_env(1),
                      dashboard_address=":0", silence_logs=40) as cluster:
        with Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2)
            yield client
