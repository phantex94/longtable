"""Ridge series configuration and the fit schedule (anchors, label clock, windows).

Anchor a = model use_day; c = prev_td(a, 1); e = prev_td(c, gap) is the last
mature sample_data_day. Expanding: [T0, e]; rolling(L): [prev_td(e, L-1), e].
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..temporal import Calendar

MASK_POLICY = "all_features_label_weight_finite_and_weight_positive"


@dataclass(frozen=True)
class Inputs:
    """Data Family folder, the four families a ridge series reads and the declared training sample policy."""
    registry: Path
    pv: str
    alt: str
    label: str
    weight: str
    sample_policy: str = "observed"      # LT-003: include_filled lets declared filled features enter J_t
    feature_fill: float | None = None    # fill of absent / null L1 features on label rows (None: keep NaN)

    @property
    def default_sample(self) -> bool:
        return self.sample_policy == "observed" and self.feature_fill is None


@dataclass(frozen=True)
class RidgeConfig:
    """One ridge profile (mirrors config/lab.json); feature order is the generator's alpha order."""
    profile: str
    days: int
    k: int
    rolling_l: int
    warmup: int
    gap: int
    label_horizon: int
    lam: float
    refit_every: int | None
    refit_rule: str | None
    inputs: Inputs

    @property
    def split(self) -> int:
        return max(1, self.k // 2)

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(f"alpha_{j:03d}" for j in range(self.k))

    @property
    def pv_features(self) -> tuple[str, ...]:
        return self.features[: self.split]

    @property
    def alt_features(self) -> tuple[str, ...]:
        return self.features[self.split:]

    @property
    def spec_id(self) -> str:
        """Readable identity of a daily contribution's inputs; the full order lives in spec_detail."""
        f = self.features
        tag = "" if self.inputs.default_sample else f"-{self.inputs.sample_policy}-fill{self.inputs.feature_fill!r}"
        return f"ridge-{self.profile}-k{self.k}-pv{self.split}-{f[0]}..{f[-1]}{tag}"

    @property
    def spec_detail(self) -> dict:
        out = {"features": list(self.features), "label": self.inputs.label, "weight": self.inputs.weight,
               "mask": MASK_POLICY}
        if not self.inputs.default_sample:
            out["sample"] = {"policy": self.inputs.sample_policy, "feature_fill": self.inputs.feature_fill}
        return out


@dataclass(frozen=True)
class SeriesSpec:
    """One fitted series: window mode and lambda (both share the same daily J)."""
    mode: str            # "expanding" | "rolling"
    lam: float

    @property
    def name(self) -> str:
        short = f"{self.lam:g}"
        tag = short if float(short) == self.lam else f"{self.lam:.17g}"
        return f"{self.mode}_lam{tag}"

    def policy(self, cfg: RidgeConfig) -> dict:
        """Readable binding of this series' window, lambda, schedule and sample policy."""
        return {
            "series": self.name,
            "mode": self.mode,
            "lambda": float(self.lam),
            "rolling_l": cfg.rolling_l if self.mode == "rolling" else None,
            "warmup": cfg.warmup,
            "gap": cfg.gap,
            "label_horizon": cfg.label_horizon,
            "refit_every": cfg.refit_every,
            "refit_rule": cfg.refit_rule,
            "spec_id": cfg.spec_id,
            "spec_detail": cfg.spec_detail,
        }


class Schedule:
    """Anchors and windows on the declared calendar; no natural-day arithmetic."""

    def __init__(self, calendar: Calendar, cfg: RidgeConfig, use_days: tuple[date, ...]):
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
