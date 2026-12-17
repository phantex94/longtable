"""Fixture builders and engine glue for the TC03 A-tests (mock/tc03.py writes, tests only read)."""
from __future__ import annotations

from datetime import date
from pathlib import Path


from mock.tc03 import S5_DAYS, S5_IDS, s5_example
from quant_engine.access import DataAccess, FamilyRegistry, load_alpha
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "alphas" / "example_union_sum.json"
def s5_fixture(root: Path) -> Path:
    return s5_example(root)


def engine_for(fixture: Path, store: Path, specs: tuple, **access_kw) -> Engine:
    registry = FamilyRegistry.load(fixture / "families")
    catalog = Catalog(fixture, registry)
    calendar = Calendar.from_json(fixture / "calendar.json")
    access = DataAccess(catalog, calendar, **access_kw) if access_kw else None
    return Engine(catalog, calendar, Dag(specs), OutputStore(store), access=access)


def example_spec(fixture: Path, **params):
    alpha = load_alpha(EXAMPLE)
    return alpha.spec(FamilyRegistry.load(fixture / "families"), tuple(params.items()))


# ---------------------------------------------------------------------- TC03 contexts
from quant_engine.access import Alpha, AlphaMeta, ReadDecl  # noqa: E402
from quant_engine.api import resolve_day  # noqa: E402


class Probe(Alpha):
    """Test alpha: reads nothing by itself; tests drive ctx directly."""

    def compute(self, ctx) -> None:
        raise NotImplementedError


def probe_meta(*reads: tuple, name: str = "probe", anchor: dict | None = None, sample: str = "observed") -> AlphaMeta:
    """reads: (family, fields, lookback) tuples."""
    return AlphaMeta(name, "1", "L1", ("out",), tuple(ReadDecl(f, tuple(c), lb) for f, c, lb in reads),
                     anchor=anchor, sample_policy=sample)


def tc03(root: Path):
    registry = FamilyRegistry.load(root / "families")
    return registry, Catalog(root, registry), Calendar.from_json(root / "calendar.json")


def plan_ctx(root: Path, meta: AlphaMeta, di: date, access: DataAccess | None = None):
    """(plan, ctx or None) of a probe alpha at DI on a fresh or given DataAccess."""
    registry, catalog, calendar = tc03(root)
    plan = resolve_day(di, Probe(meta).spec(registry), catalog, calendar)
    if plan.status.value != "FRESH":
        return plan, None
    access = access or DataAccess(catalog, calendar)
    return plan, access.context(plan, meta=meta)
