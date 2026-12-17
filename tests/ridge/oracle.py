"""Independent ridge reference: hand index arithmetic on the fixture calendar, plain Polars joins,
reference/oracles.py numerics. Shares no code with quant_engine.ridge or the core planner.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ridge_reference_oracles", ROOT / "reference" / "oracles.py")
ORACLES = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ORACLES
_spec.loader.exec_module(ORACLES)
TZ = timezone(timedelta(hours=8))


def cutoff(day: date) -> datetime:
    return datetime.combine(day, time(8, 30), TZ)


class Oracle:
    """Reads one frozen fixture as the contract says: pv at data_day t, alt one session earlier."""

    def __init__(self, root: Path, features: tuple[str, ...], split: int):
        self.root, self.features, self.split = Path(root), features, split
        self.sessions = [date.fromisoformat(s) for s in json.loads((self.root / "calendar.json").read_text())["sessions"]]
        self.lines = [json.loads(t) for t in (self.root / "partitions.jsonl").read_text().splitlines() if t.strip()]
        self._days: dict = {}
        self._features: dict = {}

    def legal(self, dataset: str, day: date, at: datetime) -> dict | None:
        cands = [x for x in self.lines if x["dataset"] == dataset and x["file_day"] == day.isoformat()
                 and x["status"] == "committed" and datetime.fromisoformat(x["available_time"]) <= at]
        return max(cands, key=lambda x: (datetime.fromisoformat(x["available_time"]), x["revision_id"])) if cands else None

    def read(self, line: dict, cols: list[str], at: datetime) -> pl.DataFrame:
        frame = pl.read_parquet(self.root / line["path"])
        known = [datetime.fromisoformat(t) <= at for t in frame["available_time"].to_list()]
        return frame.filter(pl.Series(known, dtype=pl.Boolean)).select(["instrument_id", *cols])

    def features_at(self, use_index: int) -> pl.DataFrame | None:
        """L1 features of use_day S[use_index]: pv file S[i-1], alt file S[i-2]; None if not FRESH."""
        if use_index not in self._features:
            self._features[use_index] = self._features_at(use_index)
        return self._features[use_index]

    def _features_at(self, use_index: int) -> pl.DataFrame | None:
        if use_index - 2 < 0:
            return None
        at = cutoff(self.sessions[use_index])
        pv = self.legal("ridge/raw/pv", self.sessions[use_index - 1], at)
        alt = self.legal("ridge/raw/alt", self.sessions[use_index - 2], at)
        if pv is None or alt is None:
            return None
        a = self.read(pv, list(self.features[: self.split]), at)
        b = self.read(alt, list(self.features[self.split:]), at)
        for f in (a, b):
            if np.isinf(f.drop("instrument_id").to_numpy()).any():
                return None                     # L1 quarantined: not a usable feature day
        return a.join(b, on="instrument_id", how="left")

    def day(self, i: int, fit_at: datetime) -> dict:
        """Sample day S[i] at a fit cutoff: state use/excluded/blocking and, if used, X, y, w."""
        if (i, fit_at) not in self._days:
            self._days[(i, fit_at)] = self._day(i, fit_at)
        return self._days[(i, fit_at)]

    def _day(self, i: int, fit_at: datetime) -> dict:
        feats = self.features_at(i + 1)
        lab = self.legal("ridge/label", self.sessions[i], fit_at)
        wgt = self.legal("ridge/weight", self.sessions[i], fit_at)
        if lab is None or wgt is None:
            return {"state": "blocking"}
        if feats is None:
            return {"state": "excluded"}
        y = self.read(lab, ["y"], fit_at)
        w = self.read(wgt, ["w"], fit_at)
        rows = y.join(w, on="instrument_id", how="left").join(feats, on="instrument_id", how="left").sort("instrument_id")
        x = rows.select(list(self.features)).cast(pl.Float64).fill_null(np.nan).to_numpy()
        yy = rows["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ww = rows["w"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        return {"state": "use", "x": x, "y": yy, "w": ww, "label_rev": lab["revision_id"], "weight_rev": wgt["revision_id"]}

    def gram(self, i: int, fit_at: datetime) -> tuple[np.ndarray, int]:
        d = self.day(i, fit_at)
        return ORACLES.raw_daily_statistic(d["x"], d["y"], d["w"])

    def ridge(self, days: list[int], fit_at: datetime, lam: float) -> np.ndarray:
        parts = [self.day(i, fit_at) for i in days]
        parts = [p for p in parts if p["state"] == "use"]
        x = np.concatenate([p["x"] for p in parts])
        y = np.concatenate([p["y"] for p in parts])
        w = np.concatenate([p["w"] for p in parts])
        return ORACLES.raw_ridge(x, y, w, lam)[0]

    def prediction(self, use_index: int, beta: np.ndarray) -> pl.DataFrame:
        feats = self.features_at(use_index)
        x = feats.select(list(self.features)).cast(pl.Float64).fill_null(np.nan).to_numpy()
        pred = np.full(x.shape[0], np.nan)
        ok = np.isfinite(x).all(axis=1)
        pred[ok] = x[ok] @ beta
        return pl.DataFrame({"instrument_id": feats["instrument_id"], "pred": pred}).sort("instrument_id")
