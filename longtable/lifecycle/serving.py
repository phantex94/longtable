"""Immutable candidate publication and read-only, as-of model selection."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from ..api import Catalog, OutputStore, Reason, Refusal
from ..catalog import select_version
from .schedule import Schedule, Series

FIT, BLOCKED = "FIT", "BLOCKED"
ORDERING_ERROR = "fit lane has not run for this use_day; infer never fits"


@dataclass(frozen=True)
class FitRequest:
    series: Series
    anchor: date
    attempt_day: date
    snapshot: str
    excluded: list[str]
    window: tuple[date, ...]


@dataclass(frozen=True)
class Candidate:
    frame: pl.DataFrame
    diagnostics: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


class Trainer(Protocol):
    def fit(self, samples, request: FitRequest) -> Candidate: ...


class Predictor(Protocol):
    def predict(self, features: np.ndarray, model: pl.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelPin:
    model_id: str
    features: tuple[str, ...]
    _artifact: pl.DataFrame
    effective_use_day: date

    @property
    def artifact(self) -> pl.DataFrame:
        return self._artifact.clone()


@dataclass(frozen=True)
class InferIsolation:
    predictor: Predictor

    def predict(self, pin: ModelPin, fields: tuple[str, ...], x: np.ndarray) -> np.ndarray:
        if fields != pin.features:
            raise Refusal(Reason.INVALID_INPUT, {"feature_order": list(fields), "model": list(pin.features)})
        return self.predictor.predict(x, pin.artifact)


@dataclass(frozen=True)
class ArtifactKinds:
    model: str
    pin: str
    attempt: str


@dataclass(frozen=True)
class CandidateStore:
    store: OutputStore
    kinds: ArtifactKinds
    snapshot: str
    binding: dict

    def publish(self, request: FitRequest, candidate: Candidate, cutoff, stop_before_pin: bool):
        series = request.series.name
        model_id = f"{series}:{request.anchor.isoformat()}"
        self.store.put_artifact(self.kinds.model, series, model_id, candidate.frame, snapshot=self.snapshot,
                                diagnostics={**candidate.diagnostics, "binding": self.binding,
                                             "train_from": request.window[0].isoformat(),
                                             "train_to": request.window[-1].isoformat(),
                                             "fit_cutoff": cutoff.isoformat()})
        if not stop_before_pin:
            day = request.attempt_day.isoformat()
            self.store.put_artifact(self.kinds.pin, series, day, pl.DataFrame({"model_id": [model_id]}),
                                    snapshot=self.snapshot, diagnostics={"binding": self.binding, "model_id": model_id,
                                    "effective_use_day": day, "actual_publish_time": cutoff.isoformat()})
        return model_id


def _check_binding(receipt, expected: dict) -> None:
    if receipt.diagnostics.get("binding") != expected:
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "conflict": "model_binding"})


class ModelBook:
    """Read-only view of fit attempts, pins and model artifacts for inference."""

    def __init__(self, root: Path, schedule: Schedule, catalog: Catalog, policies: dict,
                 kinds: ArtifactKinds):
        self.kinds = kinds
        self.store = OutputStore(root)
        self.schedule, self.snapshot = schedule, catalog.snapshot
        self.catalog = catalog
        self._checked = set()
        self._resolved_fit: dict[tuple[str, date], tuple[date, ModelPin]] = {}
        self._versions_cache: dict[tuple[str, date, date], list] = {}
        self._feature_versions: dict[date, tuple[str, ...]] = {}
        self.policies = policies
        self.reads: list[str] = []

    def _feature_snapshots(self, t: date) -> tuple[str, ...]:
        hit = self._feature_versions.get(t)
        if hit is not None:
            return hit
        cal = self.schedule.calendar
        cutoff = cal.cutoff(cal.next_td(t))
        snapshots = []
        for group in self.schedule.cfg.feature_groups:
            name = group.family
            shift = self.catalog.registry[name].di_shift_back_days
            entries = self.catalog.entries(name, cal.prev_td(t, shift)) if cal.index(t) >= shift else ()
            ref, reason = select_version(entries, cutoff)
            snapshots.append(ref.snapshot_id if ref else reason.value)
        res = tuple(snapshots)
        self._feature_versions[t] = res
        return res

    def versions(self, series: str, anchor: date, attempt: date) -> list:
        """Resolve only the frozen manifest entries, never open training partitions during infer."""
        key = (series, anchor, attempt)
        cached = self._versions_cache.get(key)
        if cached is not None:
            return cached
        cal = self.schedule.calendar
        src = self.schedule.cfg.inputs
        cutoff = cal.cutoff(attempt)
        window = self.schedule.window(self.policies[series]["mode"], anchor)
        versions = []
        for t in window or ():
            feature_versions = self._feature_snapshots(t)
            lab_ref, lab_r = select_version(self.catalog.entries(src.label, t), cutoff)
            wgt_ref, wgt_r = select_version(self.catalog.entries(src.weight, t), cutoff)
            versions.append([t.isoformat(), *feature_versions,
                             lab_ref.snapshot_id if lab_ref else lab_r.value,
                             wgt_ref.snapshot_id if wgt_ref else wgt_r.value])
        self._versions_cache[key] = versions
        return versions

    def check_attempt(self, rec, series, anchor, attempt):
        if rec.key not in self._checked:
            _check_binding(rec, self.policies[series])
            if rec.diagnostics["versions"] != self.versions(series, anchor, attempt):
                raise Refusal(Reason.CONTENT_CONFLICT, {"attempt": rec.key, "conflict": "training_versions"})
            self._checked.add(rec.key)

    def _get(self, kind: str, group: str, key: str):
        self.reads.append(kind)
        rec = self.store.receipt(group, key, self.snapshot, kind)
        if rec is not None:
            _check_binding(rec, self.policies[group])
        return rec

    def model_for(self, series: str, use_day: date) -> ModelPin:
        anchor = self.schedule.anchor_for(use_day)
        if anchor is None:
            raise Refusal(Reason.MODEL_NOT_READY, {"series": series, "use_day": use_day.isoformat(),
                                                   "why": "before_first_anchor_warmup"})
        hit = self._resolved_fit.get((series, anchor))
        if hit is not None and hit[0] <= use_day:
            return hit[1]
        reasons = []
        for x in self.schedule.calendar.sessions_between(anchor, use_day):
            rec = self._get(self.kinds.attempt, series, f"{anchor.isoformat()}@{x.isoformat()}")
            if rec is None:
                raise RuntimeError(f"{ORDERING_ERROR}: {series} anchor {anchor} attempt {x}")
            self.check_attempt(rec, series, anchor, x)
            if rec.diagnostics["status"] == FIT:
                pin = self._get(self.kinds.pin, series, x.isoformat())
                model = self._get(self.kinds.model, series, rec.diagnostics["model_id"])
                if pin is None or model is None or pin.diagnostics["model_id"] != rec.diagnostics["model_id"]:
                    raise RuntimeError(f"{ORDERING_ERROR}: pin missing for {series} {x}")
                if (pin.diagnostics["effective_use_day"] != x.isoformat()
                        or model.diagnostics["fit_cutoff"] != self.schedule.calendar.cutoff(x).isoformat()
                        or rec.diagnostics["model_id"] != f"{series}:{anchor}"):
                    raise Refusal(Reason.CONTENT_CONFLICT, {"pin": pin.key, "attempt": rec.key})
                artifact = self.store.read(model)
                pinned = ModelPin(rec.diagnostics["model_id"], self.schedule.cfg.features, artifact, x)
                self._resolved_fit[(series, anchor)] = (x, pinned)
                return pinned
            if x == use_day and "solve_failure" in rec.diagnostics:
                raise Refusal(Reason.INVALID_INPUT, rec.diagnostics["solve_failure"])
            reasons.append(rec.diagnostics["reasons"][:3])
        raise Refusal(Reason.MODEL_NOT_READY, {"series": series, "anchor": anchor.isoformat(),
                                               "why": "refit_pending", "reasons": reasons})
