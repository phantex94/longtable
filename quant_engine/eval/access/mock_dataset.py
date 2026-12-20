"""Generate daily market and risk snapshots for a portable regional dataset."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from mock.generate import barra_arrays, day_rng, trading_calendar
from mock.tc03 import Writer

from ...access.dataset import BASIS, EXPOSURE, WEIGHT, load_dataset
from ...operators.barra import precompute_bases
from ...owned import ensure_target
from ...records import FULL_SNAPSHOT, RegionSpec
from ...utils.config import ConfigError, load_region, read_yaml, region_name, take, typed
from ...utils.fixtures import is_empty_target

MARKET = "mkt/ohlcv"
SHORT = "alt/short_interest"


@dataclass(frozen=True)
class MockDatasetConfig:
    work_dir: Path
    market: RegionSpec
    start: date
    days: int
    tickers: int
    seed: int


def load_config(path: Path) -> MockDatasetConfig:
    raw, _ = read_yaml(path)
    src = str(path)
    take(raw, ("case", "work_dir", "region", "start", "days", "tickers", "seed"), "", src)
    typed(raw["case"], str, "case", src, choices=("mock_dataset",))
    market = load_region(region_name(raw["region"], src))
    work = Path(typed(raw["work_dir"], str, "work_dir", src))
    try:
        start = date.fromisoformat(str(raw["start"]))
    except ValueError as exc:
        raise ConfigError(f"{src}: start must be an ISO date") from exc
    return MockDatasetConfig(work, market, start, typed(raw["days"], int, "days", src, low=1),
                             typed(raw["tickers"], int, "tickers", src, low=market.barra.factor_count + 1),
                             typed(raw["seed"], int, "seed", src, low=0))


def _descriptor(cfg: MockDatasetConfig) -> dict:
    model = cfg.market.barra

    def family(name, columns, **extra):
        template = "{file_day}.parquet" if name == BASIS else "date={file_day}/{file_day}.parquet"
        return dict(path_template=f"{name}/{template}", grain=FULL_SNAPSHOT, di_index="date",
                    ii_index="instrument_id", known_at="available_time", di_shift_back_days=1 if name == BASIS else 0,
                    fields=dict.fromkeys(columns, "float64"), **extra)

    basis_columns = ["sqrt_w", "weighted_x_row_norm", *(f"q_{i:02d}" for i in range(model.factor_count)),
                     *(f"weighted_x_{factor}" for factor in model.factors)]
    families = {
        MARKET: family(MARKET, ["open", "high", "low", "close", "volume"], data_source_type="price_volume"),
        SHORT: family(SHORT, ["short_ratio"], data_source_type="short_interest"),
        EXPOSURE: family(EXPOSURE, model.factors),
        WEIGHT: family(WEIGHT, ["w"]),
        BASIS: family(BASIS, basis_columns, barra_model_id=model.model_id, factor_count=model.factor_count),
    }
    name = f"mock-{cfg.market.region}-{cfg.start}-{cfg.days}d-{cfg.tickers}i-seed{cfg.seed}"
    return dict(dataset_id=name, region=cfg.market.region, timezone=cfg.market.timezone, calendar="calendar.json",
                partitions_manifest="partitions.jsonl", families=families)


def _write_day(cfg, writer, day, index):
    model = cfg.market.barra
    n = cfg.tickers
    ids, x, w, _ = barra_arrays(index, n, model.factor_count, 1, 1, 1.0, cfg.seed)
    stamp = datetime.combine(day, time(18), ZoneInfo(cfg.market.timezone)).isoformat()
    keys = {"date": [day] * n, "instrument_id": ids, "available_time": [stamp] * n}
    rng = day_rng(cfg.seed, index, 1)
    opening = rng.uniform(20, 100, n)
    close = opening * np.exp(rng.normal(0, 0.02, n))
    values = {
        MARKET: dict(open=opening, close=close, high=np.maximum(opening, close) * 1.01,
                     low=np.minimum(opening, close) * 0.99, volume=rng.uniform(1000, 10000, n)),
        SHORT: {"short_ratio": rng.uniform(0, 0.2, n)},
        EXPOSURE: dict(zip(model.factors, x.T, strict=True)),
        WEIGHT: {"w": w},
    }
    for name, columns in values.items():
        writer.partition(name, day, pl.DataFrame({**keys, **columns}), stamp)


def generate(cfg: MockDatasetConfig) -> dict:
    work = ensure_target(cfg.work_dir)
    root = work / "base"
    entry = root / "dataset.json"
    descriptor = _descriptor(cfg)
    sessions = trading_calendar(cfg.days + 2, cfg.start.isoformat())
    calendar = dict(timezone=cfg.market.timezone, cutoff_local=cfg.market.cutoff_time, sessions=list(map(str, sessions)))
    create = is_empty_target(root)
    if create:
        writer = Writer(ensure_target(root))
        (root / "calendar.json").write_text(json.dumps(calendar, indent=2) + "\n")
        for index, day in enumerate(sessions[:-1]):
            _write_day(cfg, writer, day, index)
        pending = root / "dataset.pending.json"
        pending.write_text(json.dumps(descriptor, indent=2) + "\n")
        data = load_dataset(pending)
        precompute_bases(data.catalog, data.calendar, sessions[0], sessions[-2], region_spec=data.region_spec)
    else:
        data = load_dataset(entry)
        if (json.loads(entry.read_text()) != descriptor or data.calendar.sessions != tuple(sessions)
                or data.calendar.cutoff_local != time.fromisoformat(cfg.market.cutoff_time)
                or data.region_spec.barra.factors != cfg.market.barra.factors):
            raise ConfigError(f"{root}: different dataset, choose another work_dir")
    for name in descriptor["families"]:
        for day in sessions[:-1]:
            ref, reason = data.catalog.resolve(name, day, data.calendar.cutoff(data.calendar.next_td(day)))
            if ref is None:
                raise ConfigError(f"{root}: incomplete {name} on {day}: {reason}")
    if create:
        pending.rename(entry)
    return {"dataset": str(entry), "dataset_id": data.dataset_id, "status": "generated" if create else "kept",
            **data.region_spec.trace, "start": str(sessions[2]), "end": str(sessions[-1]), "days": cfg.days}
