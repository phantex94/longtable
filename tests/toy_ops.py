"""Probe operators for core tests only; not business kernels (Barra/Ridge live elsewhere)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from quant_engine.api import AlphaSpec, Calendar, Catalog, Dag, DatasetRegistry, Engine, Operator, OutputStore

from .fixtures import DATASETS


def _copy(block, params):
    """Latest-day columns of one source, as outputs (NaN kept)."""
    arr = block.arrays[params["source"]][-1]  # [N, C]
    return block.ids, arr[:, : params["width"]]


def _rolling_mean(block, params):
    """Mean over the full declared window; any absent day stays NaN (window never shortened)."""
    arr = block.arrays[params["source"]][:, :, 0]  # [W, N]
    return block.ids, arr.mean(axis=0)[:, None]


def _lincomb(block, params):
    """Fixed linear combination of parent columns at the same use_day."""
    cols = [block.arrays[p][-1] for p in params["parents"]]
    x = np.concatenate(cols, axis=1)  # [N, sum C]
    return block.ids, (x @ np.asarray(params["coef"]))[:, None]


def _mean(block, params):
    x = np.concatenate([block.arrays[p][-1] for p in params["parents"]], axis=1)
    return block.ids, x.mean(axis=1)[:, None]


COPY = Operator("toy_copy", "1", _copy)
ROLLING = Operator("toy_rolling_mean", "1", _rolling_mean)
LINCOMB = Operator("toy_lincomb", "1", _lincomb)
MEAN = Operator("toy_mean", "1", _mean)


def registry() -> DatasetRegistry:
    return DatasetRegistry.load(DATASETS)


def barra_l1(reg: DatasetRegistry, *, name="barra_l1", lookback=0, seasonal=False) -> AlphaSpec:
    """Two-output L1 over raw alpha + weight (+ optional sparse seasonal)."""
    sources = [reg.spec("barra/raw_alpha", ("alpha_000", "alpha_001"), lookback_sessions=lookback),
               reg.spec("barra/weight", ("w",))]
    if seasonal:
        sources.append(reg.spec("aux/seasonal", ("value",)))
    if lookback:
        return AlphaSpec(name, "L1", 1, tuple(sources), (), ("roll",), ROLLING,
                         (("source", "barra/raw_alpha"),), anchor="barra/weight")
    return AlphaSpec(name, "L1", 1, tuple(sources), (), ("a0", "a1"), COPY,
                     (("source", "barra/raw_alpha"), ("width", 2)), anchor="barra/raw_alpha")


def ridge_dag(reg: DatasetRegistry) -> Dag:
    """L1 pv (shift 0) and L1 alt (shift 1) -> two L2 combos -> one L3 mean."""
    pv = AlphaSpec("l1_pv", "L1", 1, (reg.spec("ridge/raw/pv", ("alpha_000",)),), (), ("f_pv",), COPY,
                   (("source", "ridge/raw/pv"), ("width", 1)))
    alt = AlphaSpec("l1_alt", "L1", 1, (reg.spec("ridge/raw/alt", ("alpha_001",)),), (), ("f_alt",), COPY,
                    (("source", "ridge/raw/alt"), ("width", 1)))
    l2a = AlphaSpec("l2_a", "L2", 0, (), ("l1_pv", "l1_alt"), ("s",), LINCOMB,
                    (("parents", ("l1_pv", "l1_alt")), ("coef", (2.0, -1.0))))
    l2b = AlphaSpec("l2_b", "L2", 0, (), ("l1_pv", "l1_alt"), ("s",), LINCOMB,
                    (("parents", ("l1_pv", "l1_alt")), ("coef", (0.5, 0.5))))
    l3 = AlphaSpec("l3", "L3", 0, (), ("l2_a", "l2_b"), ("final",), MEAN, (("parents", ("l2_a", "l2_b")),))
    return Dag((pv, alt, l2a, l2b, l3))


def engine(fixture: Path, store: Path, dag: Dag, **kw) -> Engine:
    reg = registry()
    return Engine(Catalog(fixture, reg), Calendar.from_json(fixture / "calendar.json"), dag, OutputStore(store, **kw))
