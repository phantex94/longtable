"""Ridge-specific profiles and fitted series."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...lifecycle import FeatureGroup, Schedule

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
    """One ridge profile (mirrors configs/lab.json); feature order is the generator's alpha order."""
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
    def feature_groups(self) -> tuple[FeatureGroup, ...]:
        return (FeatureGroup("l1_pv", self.inputs.pv, self.pv_features),
                FeatureGroup("l1_alt", self.inputs.alt, self.alt_features))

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
