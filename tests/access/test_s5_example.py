"""LT-003 §5 hand example (A..E tickers): exact expected rows and values per coverage / fill."""
from __future__ import annotations

import math

import numpy as np
import pytest

from quant_engine.access import DataAccess, FamilyRegistry, load_alpha
from quant_engine.api import Calendar, Catalog, Status, resolve_day

from .helpers import EXAMPLE, S5_DAYS, S5_IDS, engine_for, example_spec, s5_fixture

NAN = math.nan
CASES = {  # (coverage, fill) -> {ticker: A+B}; hand-computed from the §5 table
    ("union", 0): {"A": 10, "B": 22, "C": 33, "D": 4, "E": 50},
    ("intersection", None): {"B": 22, "C": 33},
    ("left", 0): {"A": 10, "B": 22, "C": 33, "E": 50},
    ("right", 0): {"B": 22, "C": 33, "D": 4},
    ("union", None): {"A": NAN, "B": 22, "C": 33, "D": NAN, "E": NAN},
}


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    return s5_fixture(tmp_path_factory.mktemp("s5"))


@pytest.mark.acceptance("LT003-S5")
@pytest.mark.parametrize("coverage,fill", list(CASES))
def test_s5_example_alpha_through_engine(fixture, tmp_path, coverage, fill):
    spec = example_spec(fixture, coverage=coverage, fill=fill)
    eng = engine_for(fixture, tmp_path / "out", (spec,))
    receipt = eng.run(spec.name, S5_DAYS[2])
    assert receipt.status == Status.FRESH
    frame = eng.store.read(receipt)
    want = CASES[(coverage, fill)]
    assert frame["instrument_id"].to_list() == [S5_IDS[t] for t in want]
    got = frame["alpha_001"].to_numpy()
    np.testing.assert_array_equal(np.isnan(got), [math.isnan(v) for v in want.values()])
    np.testing.assert_array_equal(got[~np.isnan(got)], [v for v in want.values() if not math.isnan(v)])


@pytest.mark.acceptance("LT003-S5", variant="anchor")
def test_s5_anchor_keeps_never_observed_mark(fixture):
    """Anchor A..F with fill 0: F = 0 but stays structurally absent in both and out of the default sample."""
    registry = FamilyRegistry.load(fixture / "families")
    catalog, calendar = Catalog(fixture, registry), Calendar.from_json(fixture / "calendar.json")
    alpha = load_alpha(EXAMPLE)
    meta = alpha.meta.__class__(**{**alpha.meta.__dict__, "anchor": {"symbol_master": True}})
    spec = alpha.spec(registry)
    plan = resolve_day(S5_DAYS[2], spec, catalog, calendar)
    ctx = DataAccess(catalog, calendar).context(plan, meta=meta)
    a, b = ctx.read("example/a.value"), ctx.read("example/b.value")
    a, b = ctx.align(a, b, coverage="anchor", fill_values=[0, 0])
    total = a + b
    ids, vals = total.rows()
    assert ids.tolist() == [1, 2, 3, 4, 5, 6] and vals[:, 0].tolist() == [10, 22, 33, 4, 50, 0]
    f = ctx.axis.ids.tolist().index(S5_IDS["F"])
    assert not a.key_coverage[-1, f] and not b.key_coverage[-1, f]          # observed in neither
    assert a.filled[-1, f, 0] and b.filled[-1, f, 0]
    assert not total.effective_valid[-1, f, 0]                              # default sample: observed only
    assert total.with_sample_policy("include_filled").effective_valid[-1, f, 0]
    d = ctx.axis.ids.tolist().index(S5_IDS["D"])
    assert a.structural_absent[-1, d, 0] and a.filled[-1, d, 0] and b.observed_valid[-1, d, 0]
