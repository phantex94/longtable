"""Shared synthetic fixture helpers."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path

from ..owned import clear, mark
from .config import ROOT

_LOCK = threading.Lock()


def generator():
    """mock/generate.py as a module (loaded once per process, thread-safe)."""
    with _LOCK:
        if "qe_mock_generate" not in sys.modules:
            spec = importlib.util.spec_from_file_location("qe_mock_generate", ROOT / "mock" / "generate.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[spec.name] = mod
        return sys.modules["qe_mock_generate"]


def is_empty_target(path: Path) -> bool:
    return not path.exists() or (path.is_dir() and not any(path.iterdir()))


def complete(root: Path) -> bool:
    manifest = Path(root) / "run_manifest.json"
    return manifest.is_file() and json.loads(manifest.read_text()).get("status") == "complete"


def generate_profile(case: str, params: dict, out: Path, *, scenario: str = "base", mask_case: str = "shared",
                     coverage: float | None = None) -> Path:
    """Run the mock generator's day writers with an overridden profile shape."""
    gen = generator()
    out = Path(out)
    seed = gen.LAB[case]["seed"]
    cov = params.get("coverage", .99) if coverage is None else coverage
    if complete(out):
        done = json.loads((out / "run_manifest.json").read_text())
        if (done.get("profile_params"), done.get("scenario"), done.get("mask_case"), done.get("coverage")) == \
                (params, scenario, mask_case, cov):
            return out
    clear(out)
    days = params["days"]
    cal = gen.trading_calendar(days + gen.LAB["mock"]["extra_calendar_sessions"], gen.LAB["mock"]["start_date"])
    archive = gen.Archive(out, cal, scenario, False)
    mark(out)
    try:
        for i in range(days):
            if case == "barra":
                gen.make_barra_day(archive, i, params, seed, cov, mask_case)
            else:
                gen.make_ridge_day(archive, i, params, seed, cov)
            gen.make_seasonal(archive, i, params, seed)
    finally:
        archive.close()
    (out / "calendar.json").write_text(json.dumps({
        "synthetic": True, "timezone": "+08:00", "cutoff_local": "08:30:00",
        "sessions": [d.isoformat() for d in cal], "raw_data_days": [d.isoformat() for d in cal[:days]],
        "output_use_days": [d.isoformat() for d in cal[1:days + 1]],
        "scheduled_seasonal_indices": list(range(0, days, 5))}, indent=1))
    (out / "run_manifest.json").write_text(json.dumps({
        "status": "complete", "case": case, "profile_params": params, "seed": seed, "coverage": cov,
        "scenario": scenario, "mask_case": mask_case, "counts": archive.counts, "actual_data_kind": "synthetic",
        "generator": "mock/generate.py day writers via quant_engine/scale.py:generate_profile"}, indent=1))
    return out
