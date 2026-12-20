"""Calendar-based label maturity, rolling windows and refits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..temporal import Calendar


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    family: str
    fields: tuple[str, ...]


@dataclass(frozen=True)
class TrainingInputs:
    registry: Path
    label: str
    weight: str
    sample_policy: str = "observed"
    feature_fill: float | None = None


@dataclass(frozen=True)
class TrainingConfig:
    inputs: TrainingInputs
    feature_groups: tuple[FeatureGroup, ...]
    days: int
    warmup: int
    gap: int
    rolling_l: int
    refit_every: int | None = None
    refit_rule: str = "calendar_quarter_end"

    @property
    def features(self):
        return tuple(field for group in self.feature_groups for field in group.fields)


@dataclass(frozen=True)
class Series:
    name: str
    mode: str = "expanding"

    def policy(self, cfg: TrainingConfig) -> dict:
        return {"series": self.name, "mode": self.mode, "rolling_l": cfg.rolling_l,
                "warmup": cfg.warmup, "gap": cfg.gap, "refit_every": cfg.refit_every,
                "refit_rule": cfg.refit_rule, "sample": cfg.inputs.sample_policy,
                "feature_fill": cfg.inputs.feature_fill, "features": list(cfg.features),
                "groups": [[g.name, g.family, list(g.fields)] for g in cfg.feature_groups]}


class Schedule:
    """Anchors and windows on the declared calendar; no natural-day arithmetic."""

    def __init__(self, calendar: Calendar, cfg: TrainingConfig, use_days: tuple[date, ...]):
        self.calendar, self.cfg, self.use_days = calendar, cfg, tuple(use_days)
        self.t0 = calendar.sessions[0]
        history = calendar.sessions[1:cfg.days + 1]
        self.anchors = tuple(a for a in history if self._is_anchor(a))

    def _is_anchor(self, a: date) -> bool:
        cal, cfg = self.calendar, self.cfg
        c = cal.prev_td(a, 1)
        n_history = cal.index(c) - cal.index(self.t0) + 1
        if n_history < cfg.warmup:
            return False
        if cfg.refit_every is not None:
            return n_history % cfg.refit_every == 0
        if cfg.refit_rule == "calendar_quarter_end":
            return (c.month - 1) // 3 != (a.month - 1) // 3 or c.year != a.year
        raise ValueError(f"unknown refit rule {cfg.refit_rule}")

    def anchor_for(self, d: date) -> date | None:
        """Latest anchor <= d (the model schedule in force at use_day d)."""
        past = [a for a in self.anchors if a <= d]
        return past[-1] if past else None

    def label_clock(self, a: date) -> tuple[date, date]:
        c = self.calendar.prev_td(a, 1)
        return c, self.calendar.prev_td(c, self.cfg.gap)

    def window(self, mode: str, a: date) -> tuple[date, ...] | None:
        """Calendar sessions of the training window; None if rolling history is shorter than L."""
        _, e = self.label_clock(a)
        if mode == "expanding":
            return self.calendar.sessions_between(self.t0, e)
        if mode == "rolling":
            back = self.cfg.rolling_l - 1
            if self.calendar.index(e) - self.calendar.index(self.t0) < back:
                return None
            return self.calendar.sessions_between(self.calendar.prev_td(e, back), e)
        raise ValueError(f"unknown mode {mode}")
