"""TC04 case wiring: the four output groups loaded from alphas/multivalue/*.{py,json}."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

from ...access import DataAccess, FamilyRegistry
from ...api import Calendar, Catalog, Dag, Engine, OutputStore, run_use_day
from .alphas import ALPHAS_DIR, load_multivalue_alpha

FAMILY = "analyst/eps"
AGGREGATES = {
    "n": {"how": "count"},
    "mean": {"how": "mean", "field": "eps"},
    "median": {"how": "median", "field": "eps"},
    "dispersion": {"how": "dispersion", "field": "eps"},
    "latest": {"how": "latest", "field": "eps"},
    "trimmed_fy1": {"how": "custom:quant_engine.operators.multivalue.alphas:trimmed_mean", "field": "eps", "fiscal": "fy1"},
    "target_mean": {"how": "mean", "field": "price_target"},
}
GROUPS = ("mv_active", "mv_direct", "mv_agg", "mv_spread")


@dataclass(frozen=True)
class CaseParams:
    """Alpha-level parameters of the case (all from YAML in the CLI)."""
    lookback: int = 6                    # sessions of the declared window; must span staleness_days
    staleness_days: int = 7
    fields: tuple[str, ...] = ("eps", "price_target")
    aggregates: dict = field(default_factory=lambda: dict(AGGREGATES))
    shift: int | None = None             # override of the family's di_shift_back_days (boundary tests)


def registry_of(fixture: Path, shift: int | None = None) -> FamilyRegistry:
    reg = FamilyRegistry.load(Path(fixture) / "families")
    if shift is None:
        return reg
    return FamilyRegistry({**reg.families, FAMILY: replace(reg.families[FAMILY], di_shift_back_days=shift)})


def case_alphas(p: CaseParams = CaseParams(), *, alphas_dir: Path = ALPHAS_DIR) -> tuple:
    """Load the four TC04 alphas from their individual .py + .json files with validated CaseParams overrides."""
    agg_fields = list(dict.fromkeys(s["field"] for s in p.aggregates.values() if "field" in s))
    active = load_multivalue_alpha(
        "mv_active", folder=alphas_dir,
        overrides={"outputs": list(p.fields),
                   "reads": [{"family": FAMILY, "fields": list(p.fields), "lookback": p.lookback}],
                   "params": {"staleness_days": p.staleness_days}})
    direct = load_multivalue_alpha(
        "mv_direct", folder=alphas_dir,
        overrides={"outputs": list(p.aggregates),
                   "reads": [{"family": FAMILY, "fields": agg_fields, "lookback": p.lookback}],
                   "params": {"staleness_days": p.staleness_days, "aggregates": dict(p.aggregates)}})
    agg = load_multivalue_alpha(
        "mv_agg", folder=alphas_dir,
        overrides={"outputs": list(p.aggregates),
                   "reads": [{"alpha": "mv_active", "fields": agg_fields, "lookback": 1}],
                   "params": {"aggregates": dict(p.aggregates)}})
    spread = load_multivalue_alpha("mv_spread", folder=alphas_dir)
    return (active, direct, agg, spread)


def case_specs(registry: FamilyRegistry, p: CaseParams) -> tuple:
    """Core AlphaSpecs built from the four individual LT-003 Alpha .py + .json files."""
    return tuple(alpha.spec(registry) for alpha in case_alphas(p))


def case_engine(fixture: Path, store: Path, p: CaseParams = CaseParams(), *, access: DataAccess | None = None,
                snapshot: str | None = None, **access_kw) -> Engine:
    fixture = Path(fixture)
    registry = registry_of(fixture, p.shift)
    catalog = Catalog(fixture, registry, snapshot=snapshot)
    calendar = Calendar.from_json(fixture / "calendar.json")
    if access is None and access_kw:
        access = DataAccess(catalog, calendar, **access_kw)
    return Engine(catalog, calendar, Dag(case_specs(registry, p)), OutputStore(store), access=access)


def run_days(fixture: str, store: str, days: list[str], p: CaseParams = CaseParams(),
             snapshot: str | None = None) -> dict:
    """One date shard on its own engine (Dask task); returns statuses only."""
    eng = case_engine(Path(fixture), Path(store), p, snapshot=snapshot)
    return {d: {k: r.status.value for k, r in run_use_day(eng, date.fromisoformat(d)).items()} for d in days}
