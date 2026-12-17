"""Test alphas over the TC03 mock and an engine runner usable from Dask worker processes."""
from __future__ import annotations

import random
from datetime import date
from pathlib import Path

import numpy as np

from quant_engine.access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, run_use_day

FIELDS = {"tc03/market": ("close", "volume", "turnover"), "tc03/risk": ("beta", "size"), "tc03/flow": ("net_flow",),
          "tc03/events": ("size",), "tc03/fundamental": ("eps", "bvps")}


class WindowSum(Alpha):
    """Union of the declared reads, fill 0 for the last row sum, plus each read's mean over its window."""

    def compute(self, ctx) -> None:
        series = [ctx.read(r.source, lookback=r.lookback, fields=r.fields[:1]) for r in self.meta.reads]
        aligned = ctx.align(*[_last_row(s) for s in series], coverage=self.meta.params.get("coverage", "union"),
                            fill_value=self.meta.params.get("fill", 0.0), base=0)
        aligned = aligned if isinstance(aligned, tuple) else (aligned,)
        total = aligned[0]
        for s in aligned[1:]:
            total = total + s
        means = sum(_window_mean(s) for s in series)
        keep = total.domain[-1]
        ctx.emit_rows(total.axis.ids[keep], (total.values[-1] + means)[keep])


def _window_mean(s) -> np.ndarray:
    """[N, 1] mean of the observed values over the window (0 where none)."""
    v = np.where(s.observed_valid, s.values, 0.0)
    n = s.observed_valid.sum(axis=0)
    return np.divide(v.sum(axis=0), n, out=np.zeros_like(v[0]), where=n > 0)


def _last_row(s):
    from dataclasses import replace
    return replace(s, values=s.values[-1:], key_coverage=s.key_coverage[-1:], observed_valid=s.observed_valid[-1:],
                   filled=s.filled[-1:], domain=s.domain[-1:], dates=s.dates[-1:], file_days=s.file_days[-1:])


def window_meta(name: str, reads: list[tuple[str, tuple[str, ...], int]], **params) -> AlphaMeta:
    return AlphaMeta(name, "1", "L1", ("value",), tuple(ReadDecl(f, c, lb) for f, c, lb in reads), params=params)


TC03_SET = (
    window_meta("a_union", [("tc03/market", ("close",), 1), ("tc03/flow", ("net_flow",), 1)]),
    window_meta("a_window", [("tc03/market", ("close",), 3), ("tc03/risk", ("beta",), 1)], coverage="intersection"),
    window_meta("a_asof", [("tc03/fundamental", ("eps",), 2), ("tc03/market", ("volume",), 1)], coverage="left"),
    window_meta("a_events", [("tc03/events", ("size",), 1), ("tc03/risk", ("size",), 2)], fill=-1.0),
)


def random_metas(count: int, seed: int, families: tuple[str, ...] = ("tc03/market", "tc03/risk", "tc03/flow",
                                                                      "tc03/events")) -> list[AlphaMeta]:
    """`count` alphas, each reading 2-3 random families with random fields and windows (fixed seed)."""
    rng = random.Random(seed)
    out = []
    for k in range(count):
        reads = []
        for fam in rng.sample(families, rng.randint(2, 3)):
            reads.append((fam, (rng.choice(FIELDS[fam]),), rng.randint(1, 4)))
        out.append(window_meta(f"r{k:04d}", reads))
    return out


def tc03_engine(fixture: Path, store: Path, metas=TC03_SET, access: DataAccess | None = None, **access_kw) -> Engine:
    registry = FamilyRegistry.load(Path(fixture) / "families")
    catalog = Catalog(Path(fixture), registry)
    calendar = Calendar.from_json(Path(fixture) / "calendar.json")
    if access is None and access_kw:
        access = DataAccess(catalog, calendar, **access_kw)
    if access is not None:
        access.catalog = catalog
    specs = tuple(WindowSum(m).spec(registry) for m in metas)
    return Engine(catalog, calendar, Dag(specs), OutputStore(store), access=access)


def run_days(fixture: str, store: str, days: list[str], cache: bool = True) -> dict:
    """Dask task: one date shard on its own engine and rings; returns statuses only."""
    eng = tc03_engine(Path(fixture), Path(store), cache=cache)
    out = {}
    for d in days:
        out[d] = {k: r.status.value for k, r in run_use_day(eng, date.fromisoformat(d)).items()}
    return out
