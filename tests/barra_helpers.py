"""Barra test helpers: profile-scaled mock fixtures, runs and an independent by-id reference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from quant_engine.operators.barra import Policy
from quant_engine.eval.barra.pipeline import run_days, use_days

ROOT = Path(__file__).resolve().parents[1]
PROFILE = os.environ.get("QE_BARRA_PROFILE", "tiny")
SHAPE = json.loads((ROOT / "config" / "lab.json").read_text())["barra"]["profiles"][PROFILE]
if os.environ.get("QE_BARRA_DAYS"):          # large profile: lab.json shape with more days (configs/barra/large.yaml)
    SHAPE = {**SHAPE, "days": int(os.environ["QE_BARRA_DAYS"])}
REF_EVERY = int(os.environ.get("QE_BARRA_REF_EVERY", "0"))   # 0 = reference checks on every day
REF_FIRST = 10                               # fault scenarios inject on use days 1..7: always checked
POLICY = Policy()
BUDGET = 1e-8


def generate(out: Path, *, scenario="base", mask_case="shared", coverage=None) -> Path:
    if os.environ.get("QE_BARRA_DAYS"):
        from quant_engine.scale import generate_profile
        return generate_profile("barra", SHAPE, out, scenario=scenario, mask_case=mask_case, coverage=coverage)
    cmd = [sys.executable, str(ROOT / "mock" / "generate.py"), "--case", "barra", "--profile", PROFILE,
           "--scenario", scenario, "--mask-case", mask_case, "--out", str(out)]
    if coverage is not None:
        cmd += ["--coverage", str(coverage)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    return out


def ref_days(fx: Path) -> list:
    """Days of the reference-heavy checks: all, or the first REF_FIRST plus every REF_EVERY-th (large profile)."""
    days = use_days(fx)
    if not REF_EVERY:
        return days
    return [d for i, d in enumerate(days) if i < REF_FIRST or i % REF_EVERY == 0]


def run(fx: Path, store: Path, path="B3", days=None, **kw):
    return run_days(fx, store, days or use_days(fx), path=path, policy=kw.pop("policy", POLICY), shape=SHAPE, **kw)


def manifest(fx: Path) -> list[dict]:
    return [json.loads(t) for t in (fx / "partitions.jsonl").read_text().splitlines() if t.strip()]


def raw(fx: Path, dataset: str, file_day: str, revision: str = "r0") -> pl.DataFrame:
    line = next(x for x in manifest(fx) if x["dataset"] == dataset and x["file_day"] == file_day
                and x["revision_id"] == revision)
    return pl.read_parquet(fx / line["path"])


def by_id_reference(fx: Path, data_day: str) -> tuple[np.ndarray, np.ndarray]:
    """Independent of the engine: polars joins by id, raw SX_I SVD per alpha (reference/oracles.py)."""
    from reference.oracles import raw_wls_residual
    xcols = [f"x_{k:02d}" for k in range(SHAPE["p"])]
    acols = [f"alpha_{j:03d}" for j in range(SHAPE["m"])]
    risk = raw(fx, "barra/exposure", data_day).select("instrument_id", *xcols).join(
        raw(fx, "barra/weight", data_day).select("instrument_id", "w"), on="instrument_id", how="inner")
    risk = risk.filter(pl.col("w") > 0)
    alpha = raw(fx, "barra/raw_alpha", data_day).select("instrument_id", *acols).sort("instrument_id")
    joined = alpha.join(risk, on="instrument_id", how="left")
    x, w = joined.select(xcols).to_numpy(), joined["w"].to_numpy()
    in_axis = np.isfinite(w)
    out = np.full((alpha.height, len(acols)), np.nan)
    for j, c in enumerate(acols):
        y = joined[c].to_numpy()
        ref = raw_wls_residual(x[in_axis], w[in_axis], y[in_axis])
        out[in_axis, j] = ref.residual
    return alpha["instrument_id"].to_numpy(), out


def committed_values(res, day: str) -> tuple[np.ndarray, np.ndarray]:
    from quant_engine.api import OutputStore
    frame = OutputStore(res.store).read(res.receipts[day])
    return frame["instrument_id"].to_numpy(), frame.drop("use_day", "instrument_id").to_numpy()


def rel_err(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float:
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN masks differ"
    ok = ~np.isnan(a)
    return float(np.linalg.norm(a[ok] - b[ok]) / max(np.linalg.norm(np.nan_to_num(scale)[ok]), 1e-30))
