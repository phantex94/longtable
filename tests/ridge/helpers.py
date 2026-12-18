"""Read helpers over a RidgeLab's committed artifacts (tests only)."""
from __future__ import annotations

from datetime import date

import numpy as np

from quant_engine.models.ridge.lab import ATTEMPT, CHECKPOINT, MODEL, PIN, STATS

from .oracle import Oracle


def oracle_of(lab) -> Oracle:
    return Oracle(lab.fixture, lab.cfg.features, lab.cfg.split)


def checkpoints(lab, series: str) -> list:
    return sorted((r for r in lab.ridge_store.receipts(CHECKPOINT) if r.output_group == series),
                  key=lambda r: r.use_day)


def attempts(lab, series: str) -> list[dict]:
    return sorted((r.diagnostics for r in lab.ridge_store.receipts(ATTEMPT) if r.output_group == series),
                  key=lambda d: (d["anchor"], d["attempt_day"]))


def ckpt_j(lab, receipt) -> np.ndarray:
    k = lab.cfg.k
    return np.asarray(lab.ridge_store.read(receipt)["j_flat"][0].to_list()).reshape(k + 2, k + 2)


def used_days(lab, receipt) -> list[str]:
    return lab.ridge_store.read(receipt)["sample_days"][0].to_list()


def ckpt_keys(lab, receipt) -> list[str]:
    return lab.ridge_store.read(receipt)["contribution_keys"][0].to_list()


def ckpt_n_used(lab, receipt) -> dict[str, int]:
    frame = lab.ridge_store.read(receipt)
    return dict(zip(frame["sample_days"][0].to_list(), frame["n_used_days"][0].to_list()))


def model_beta(lab, model_id: str) -> np.ndarray:
    rec = next(r for r in lab.ridge_store.receipts(MODEL) if r.use_day == model_id)
    return lab.ridge_store.read(rec)["coef"].to_numpy()


def pins(lab, series: str) -> dict[str, str]:
    return {r.use_day: r.diagnostics["model_id"] for r in lab.ridge_store.receipts(PIN) if r.output_group == series}


def stats(lab) -> list:
    return lab.ridge_store.receipts(STATS)


def index(lab, day: str | date) -> int:
    d = date.fromisoformat(day) if isinstance(day, str) else day
    return lab.calendar.index(d)


def rel_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = float(np.max(np.abs(a - b), initial=0.0))
    return diff, diff / max(float(np.max(np.abs(b), initial=0.0)), 1e-30)
