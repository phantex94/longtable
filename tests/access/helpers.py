"""Fixture builders and engine glue for the TC03 A-tests (mock/tc03.py writes, tests only read)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from mock.tc03 import S5_DAYS, S5_IDS, Writer, s5_example, stamp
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


DAYS = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6), date(2020, 1, 7)]


def _multi_day_fixture(root: Path) -> Path:
    """Two daily families over 3 physical days with distinct coverage and a NaN cell."""
    w = Writer(root)
    w.calendar(DAYS)
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for i, t in enumerate(["A", "B", "C", "D", "E"], start=1)])
    w.family("m/a", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0})
    w.family("m/b", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0})
    for k, d in enumerate(DAYS[:3]):
        at = stamp(d)
        w.partition("m/a", d, pl.DataFrame({
            "day": [d] * 4, "tk": ["A", "B", "C", "E"],
            "x": [10.0 + k, np.nan, 30.0 + k, 50.0 + k],
            "y": [1.0 + k, 2.0 + k, 3.0 + k, 5.0 + k],
            "available_time": [at] * 4,
        }), at)
        w.partition("m/b", d, pl.DataFrame({
            "day": [d] * 3, "tk": ["B", "C", "D"],
            "z": [2.0 + k, 3.0 + k, 4.0 + k],
            "available_time": [at] * 3,
        }), at)
    return root


def _fill_fixture(root):
    """One family with a real 0.0, a null field and an absent key; a second family on other keys."""
    days = DAYS[:3]
    w = Writer(root)
    w.calendar(days)
    w.family("f/a", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0})
    w.family("f/b", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0})
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for i, t in enumerate("PQRSTU", start=1)])
    d = days[1]
    w.partition("f/a", d, pl.DataFrame({"d": [d] * 3, "t": ["P", "Q", "R"], "x": [0.0, None, 3.0],
                                        "y": [1.0, 2.0, None], "available_time": [stamp(d)] * 3}), stamp(d))
    w.partition("f/b", d, pl.DataFrame({"d": [d] * 2, "t": ["R", "S"], "z": [5.0, 6.0],
                                        "available_time": [stamp(d)] * 2}), stamp(d))
    return root, days
