"""Scale fixture: one Barra risk basis and many raw-alpha datasets for daily-update benchmarks.

Arrays, seed, calendar, faults and manifest lines come from mock/generate.py
(imported, never edited); shapes from config/lab.json barra.profiles. The
fixture's Data Family folder copies config/families plus barra/raw_alpha per dataset.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .owned import clear, mark, owned

ROOT = Path(__file__).resolve().parents[1]
EXPOSURE, WEIGHT, RAW_ALPHA = "barra/exposure", "barra/weight", "barra/raw_alpha"
FAMILIES = "families"   # Data Family folder inside the fixture (LT-003 registry)


@dataclass(frozen=True)
class ScaleFixture:
    """`datasets` raw-alpha datasets of `alphas_per_dataset` columns on one shared exposure/weight."""
    root: Path
    barra_profile: str          # config/lab.json barra.profiles key: n, p, mask_groups, coverage
    days: int
    datasets: int
    alphas_per_dataset: int
    scenario: str = "base"      # base | timing (faults on every alpha dataset, as mock/generate.py)

    @property
    def shape(self) -> dict:
        return _lab()["barra"]["profiles"][self.barra_profile]

    @property
    def seed(self) -> int:
        return _lab()["barra"]["seed"]

    @property
    def alphas(self) -> int:
        return self.datasets * self.alphas_per_dataset

    def dataset(self, g: int) -> str:
        return f"scale/raw_alpha_{g:04d}"

    def columns(self, g: int) -> tuple[str, ...]:
        first = g * self.alphas_per_dataset
        return tuple(f"alpha_{j:04d}" for j in range(first, first + self.alphas_per_dataset))


@functools.lru_cache(maxsize=1)
def _lab() -> dict:
    return json.loads((ROOT / "config" / "lab.json").read_text())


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


def registry(fx: ScaleFixture) -> dict:
    """Manifest specs of the derived datasets (mock/generate.py's DATASETS format, copied from barra/raw_alpha)."""
    base = json.loads((ROOT / "config" / "datasets.json").read_text())["datasets"]
    return {fx.dataset(g): dict(base[RAW_ALPHA]) for g in range(fx.datasets)}


def write_families(root: Path, fx: ScaleFixture) -> Path:
    """`<root>/families`: config/families plus a copy of the barra/raw_alpha family per derived dataset."""
    folder = Path(root) / FAMILIES
    if folder.exists():
        shutil.rmtree(folder) if owned(root) else clear(folder)
    shutil.copytree(ROOT / "config" / "families", folder)
    family = (ROOT / "config" / "families" / f"{RAW_ALPHA}.json").read_text()
    for g in range(fx.datasets):
        path = folder / f"{fx.dataset(g)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(family)
    return folder


def complete(root: Path) -> bool:
    manifest = Path(root) / "run_manifest.json"
    return manifest.is_file() and json.loads(manifest.read_text()).get("status") == "complete"


def build(fx: ScaleFixture, *, reuse: bool = True) -> Path:
    """Write the fixture (calendar, manifest, Parquet, registry, run_manifest last); reuse when complete."""
    root = Path(fx.root)
    if reuse and complete(root) and (root / FAMILIES).is_dir() and json.loads((root / "run_manifest.json").read_text()).get("spec") == _spec(fx):
        return root
    clear(root)                                  # only an engine-made (or empty) folder is ever replaced
    gen = generator()
    reg = registry(fx)
    for name, spec in reg.items():
        gen.DATASETS.setdefault(name, spec)   # in-memory only: Archive.emit looks specs up
    shape, seed = fx.shape, fx.seed
    cal = gen.trading_calendar(fx.days + gen.LAB["mock"]["extra_calendar_sessions"], gen.LAB["mock"]["start_date"])
    archive = gen.Archive(root, cal, fx.scenario, False)
    mark(root)
    try:
        for i in range(fx.days):
            ids, x, w, y = gen.barra_arrays(i, shape["n"], shape["p"], fx.alphas, shape["mask_groups"],
                                            shape["coverage"], seed, "shared")
            gen.emit_daily_group(archive, EXPOSURE, i, gen.frame(ids, x, [f"x_{k:02d}" for k in range(shape["p"])]))
            gen.emit_daily_group(archive, WEIGHT, i, {"instrument_id": ids.copy(), "w": w.copy()})
            for g in range(fx.datasets):
                cols = slice(g * fx.alphas_per_dataset, (g + 1) * fx.alphas_per_dataset)
                data = gen.shuffled(gen.frame(ids, np.ascontiguousarray(y[:, cols]), list(fx.columns(g))),
                                    seed, i, 1 + g)
                gen.emit_daily_group(archive, fx.dataset(g), i, data, timing_target=True)
    finally:
        archive.close()
    write_families(root, fx)
    (root / "calendar.json").write_text(json.dumps({
        "synthetic": True, "timezone": "+08:00", "cutoff_local": "08:30:00",
        "sessions": [d.isoformat() for d in cal], "raw_data_days": [d.isoformat() for d in cal[:fx.days]],
        "output_use_days": [d.isoformat() for d in cal[1:fx.days + 1]]}, indent=1))
    (root / "run_manifest.json").write_text(json.dumps({
        "status": "complete", "case": "barra_scale", "spec": _spec(fx), "seed": seed, "profile_params": shape,
        "counts": archive.counts, "generator": "mock/generate.py array functions via quant_engine/scale.py",
        "actual_data_kind": "synthetic"}, indent=1))
    return root


def _spec(fx: ScaleFixture) -> dict:
    return {"barra_profile": fx.barra_profile, "days": fx.days, "datasets": fx.datasets,
            "alphas_per_dataset": fx.alphas_per_dataset, "scenario": fx.scenario}


def generate_mock(cfg) -> dict:
    """CLI `mock`: run mock/generate.py for every fixture of a MockConfig; complete fixtures are kept."""
    import subprocess
    out = []
    for f in cfg.fixtures:
        if complete(f.out):
            out.append({"out": str(f.out), "status": "kept (complete)"})
            continue
        clear(f.out)                             # a user folder that the engine did not make is refused
        cmd = [sys.executable, str(ROOT / "mock" / "generate.py"), "--case", f.case, "--profile", f.profile,
               "--scenario", f.scenario, "--out", str(f.out)]
        if f.case == "barra":
            cmd += ["--mask-case", f.mask_case] + (["--coverage", str(f.coverage)] if f.coverage is not None else [])
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        mark(f.out)
        out.append({"out": str(f.out), "status": "generated"})
    return {"command": "mock", "fixtures": out}


def generate_profile(case: str, params: dict, out: Path, *, scenario: str = "base", mask_case: str = "shared",
                     coverage: float | None = None) -> Path:
    """mock/generate.py's own day writers with a custom shape (e.g. 300 Barra days, Ridge K from lab.json
    k_sweep); same seed, calendar, faults and manifest format. `params` = a lab.json profile dict, overridden."""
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
