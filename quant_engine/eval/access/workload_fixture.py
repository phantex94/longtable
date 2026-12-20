"""Realistic 5-dataset synthetic fixture builder for Issue #5 workload benchmarks (TC-B1..B5).

Generates D1 (mkt/ohlcv), D2 (mkt/microstructure), D3 (mkt/valuation), D4 (fund/events,
sparse_event with mid-month revisions and late known_at rows), and D5 (alt/sentiment).
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

D1_OHLCV = "mkt/ohlcv"
D2_MICRO = "mkt/microstructure"
D3_VALUATION = "mkt/valuation"
D4_EVENTS = "fund/events"
D5_SENTIMENT = "alt/sentiment"
ALL_FAMILIES = (D1_OHLCV, D2_MICRO, D3_VALUATION, D4_EVENTS, D5_SENTIMENT)


@dataclass(frozen=True)
class FixtureSpec:
    """Parameters defining one deterministic 5-dataset workload fixture."""
    tickers: int
    days: int
    backdays: int
    seed: int = 261219
    start: str = "2023-01-03"
    instrument_mapping: str = "identity"
    events_per_day_min: int = 150
    events_per_day_max: int = 300
    late_row_rate: float = 0.035
    d2_zero_vol_days: int = 3

    @property
    def physical_sessions(self) -> int:
        return self.days + self.backdays + 1

    @property
    def calendar_sessions(self) -> int:
        return self.physical_sessions + 4


def family_specs(instrument_mapping: str) -> dict[str, dict]:
    """Five heterogeneous Data Family definitions with distinct key columns and dtypes."""
    return {
        D1_OHLCV: {
            "di_index": "trade_date", "ii_index": "ticker" if instrument_mapping == "symbol_master" else "instrument_id",
            "di_shift_back_days": 0, "instrument_mapping": instrument_mapping,
            "fields": {"open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "float64"},
            "description": "D1 daily OHLCV (~98% coverage, listing/delisting drift, occasional suspensions)",
        },
        D2_MICRO: {
            "di_index": "dt", "ii_index": "sec_code" if instrument_mapping == "symbol_master" else "sec_id",
            "di_shift_back_days": 0, "instrument_mapping": instrument_mapping,
            "fields": {"spread": "float64", "imbalance": "float64", "signed_vol": "float64", "trade_vol": "float64"},
            "description": "D2 daily microstructure (~96% coverage, distinct missing subset, occasional zero volume)",
        },
        D3_VALUATION: {
            "di_index": "calc_date", "ii_index": "asset_code" if instrument_mapping == "symbol_master" else "asset_id",
            "di_shift_back_days": 0, "instrument_mapping": instrument_mapping,
            "fields": {"pe": "float64", "pb": "float64", "mkt_cap": "float64"},
            "description": "D3 daily valuation (~94% coverage, distinct ticker subset, YYYYMMDD int date)",
        },
        D4_EVENTS: {
            "di_index": "report_date", "ii_index": "issuer_code" if instrument_mapping == "symbol_master" else "issuer_id",
            "di_shift_back_days": 0, "grain": "sparse_event", "expected_update": "declared_event_calendar",
            "instrument_mapping": instrument_mapping,
            "fields": {"eps": "float64", "rev_growth": "float64"},
            "description": "D4 sparse fundamental events (mid-month r1 revisions, late known_at rows)",
        },
        D5_SENTIMENT: {
            "di_index": "obs_date", "ii_index": "entity_code" if instrument_mapping == "symbol_master" else "entity_id",
            "di_shift_back_days": 0, "instrument_mapping": instrument_mapping,
            "fields": {"sentiment": "float64", "buzz": "float64"},
            "description": "D5 daily alternative sentiment (~85% coverage, sparser ticker subset)",
        },
    }


def fixture_ready(root: Path, spec: FixtureSpec) -> bool:
    """True when root holds a complete fixture matching spec exactly (direct content compare)."""
    manifest = root / "run_manifest.json"
    if not manifest.is_file():
        return False
    data = json.loads(manifest.read_text())
    return data.get("status") == "complete" and data.get("params") == asdict(spec)


def _ii_series(ids: np.ndarray, mapping: str) -> pl.Series:
    if mapping == "identity":
        return pl.Series(ids, dtype=pl.Int64)
    return pl.Series([f"T{int(i):06d}" for i in ids], dtype=pl.String)


def _mid_month_sessions(sessions: list[date], start_idx: int, end_idx: int) -> list[int]:
    """One session near the middle (~10th trading day) of each calendar month in [start_idx, end_idx)."""
    by_ym: dict[tuple[int, int], list[int]] = {}
    for idx in range(start_idx, end_idx):
        by_ym.setdefault((sessions[idx].year, sessions[idx].month), []).append(idx)
    picks = []
    for idxs in by_ym.values():
        if len(idxs) >= 6:
            picks.append(idxs[len(idxs) // 2])
    return picks


def _zero_vol_session_indices(use_start: int, physical: int, count: int) -> list[int]:
    """Deterministic file_day indices inside the measured use_day window that carry zero-volume rows."""
    span = physical - 1 - use_start
    if span <= 0 or count <= 0:
        return []
    step = max(1, span // (count + 1))
    return sorted({min(use_start + step * (k + 1) - 1, physical - 2) for k in range(count)})


def build_workload_fixture(root: Path, spec: FixtureSpec) -> dict:
    """Build or reuse the deterministic 5-dataset workload fixture and return its manifest dict."""
    from mock.generate import trading_calendar
    from mock.tc03 import Writer, stamp

    root = Path(root)
    if fixture_ready(root, spec):
        return json.loads((root / "run_manifest.json").read_text())
    if root.exists():
        shutil.rmtree(root)
    t0 = time.perf_counter()
    rng = np.random.default_rng(spec.seed)
    w = Writer(root)
    sessions = trading_calendar(spec.calendar_sessions, spec.start)
    w.calendar(sessions)
    specs = family_specs(spec.instrument_mapping)
    for name, fam in specs.items():
        w.family(name, fam)

    phys = spec.physical_sessions
    use_start = spec.backdays + 1
    new_per_day = rng.integers(1, 3, size=phys)                   # +1 to +2 new listings per session
    total_new = int(new_per_day.sum())
    initial_n = max(spec.tickers // 2, spec.tickers - total_new)
    next_id = initial_n + 1
    active = list(range(1, initial_n + 1))
    valid_from: dict[int, date] = {i: sessions[0] for i in active}
    valid_to: dict[int, date | None] = {i: None for i in active}

    delist_total = 0
    suspended_until: dict[int, int] = {}
    d3_base_mask: dict[int, bool] = {}
    d5_base_mask: dict[int, bool] = {}
    for i in active:
        d3_base_mask[i] = bool(rng.random() < 0.96)
        d5_base_mask[i] = bool(rng.random() < 0.88)

    zero_vol_idxs = set(_zero_vol_session_indices(use_start, phys, spec.d2_zero_vol_days))
    revision_publish_idxs = set(_mid_month_sessions(sessions, use_start, phys - 1))
    if not revision_publish_idxs and phys > use_start + 6:
        revision_publish_idxs.add(use_start + 5)

    d4_history: dict[int, pl.DataFrame] = {}
    d4_revisions: list[dict] = []
    d4_late_days: list[dict] = []
    d2_zero_vol_meta: list[dict] = []
    d4_late_total = 0
    d4_rows_total = 0
    cov_sum = {f: 0.0 for f in ALL_FAMILIES}
    cov_days = 0
    ii_col = {name: fam["ii_index"] for name, fam in specs.items()}

    for t in range(phys):
        d = sessions[t]
        if t > 0:
            add_n = int(new_per_day[t])
            for _ in range(add_n):
                nid = next_id
                next_id += 1
                active.append(nid)
                valid_from[nid] = d
                valid_to[nid] = None
                d3_base_mask[nid] = bool(rng.random() < 0.96)
                d5_base_mask[nid] = bool(rng.random() < 0.88)
            if t % 4 == 0 and len(active) > max(50, spec.tickers // 3):
                drop_idx = int(rng.integers(0, len(active)))
                dropped = active.pop(drop_idx)
                valid_to[dropped] = sessions[t - 1]
                delist_total += 1
            if t % 3 == 0 and active:
                n_susp = max(1, len(active) // 250)
                for sid in rng.choice(active, size=min(n_susp, len(active)), replace=False):
                    suspended_until[int(sid)] = t + int(rng.integers(1, 3))

        live = np.array(active, dtype=np.int64)
        not_susp = np.array([suspended_until.get(int(i), -1) < t for i in live], dtype=bool)
        cov_days += 1

        # D1: mkt/ohlcv (~98% coverage of live, excluding suspended)
        d1_keep = not_susp & (rng.random(live.size) < 0.985)
        d1_ids = live[rng.permutation(np.flatnonzero(d1_keep))]
        close = np.exp(rng.normal(3.5, 0.35, d1_ids.size))
        opn = close * np.exp(rng.normal(0.0, 0.01, d1_ids.size))
        high = np.maximum(opn, close) * (1.0 + np.abs(rng.normal(0.0, 0.008, d1_ids.size)))
        low = np.minimum(opn, close) * np.maximum(0.5, 1.0 - np.abs(rng.normal(0.0, 0.008, d1_ids.size)))
        vol = np.exp(rng.normal(12.0, 1.0, d1_ids.size))
        close[rng.random(d1_ids.size) < 0.005] = np.nan
        d1_frame = pl.DataFrame({
            "trade_date": pl.Series([d] * d1_ids.size, dtype=pl.Date),
            ii_col[D1_OHLCV]: _ii_series(d1_ids, spec.instrument_mapping),
            "open": pl.Series(opn, dtype=pl.Float64),
            "high": pl.Series(high, dtype=pl.Float64),
            "low": pl.Series(low, dtype=pl.Float64),
            "close": pl.Series(close, dtype=pl.Float64),
            "volume": pl.Series(vol, dtype=pl.Float64),
            "available_time": pl.Series([stamp(d)] * d1_ids.size, dtype=pl.String),
        })
        w.partition(D1_OHLCV, d, d1_frame, stamp(d))
        cov_sum[D1_OHLCV] += d1_ids.size / max(live.size, 1)

        # D2: mkt/microstructure (~96% coverage, independent missing subset, occasional zero volume)
        d2_keep = rng.random(live.size) < 0.96
        d2_ids = live[rng.permutation(np.flatnonzero(d2_keep))]
        spread = np.abs(rng.normal(0.0015, 0.0005, d2_ids.size)) + 1e-4
        imbalance = rng.normal(0.0, 0.4, d2_ids.size)
        trade_vol = np.exp(rng.normal(11.0, 0.9, d2_ids.size))
        signed_vol = trade_vol * imbalance * 0.25 + rng.normal(0.0, 50.0, d2_ids.size)
        if t in zero_vol_idxs and d2_ids.size > 0:
            z_count = min(3, d2_ids.size)
            trade_vol[:z_count] = 0.0
            signed_vol[:z_count] = np.where(signed_vol[:z_count] == 0.0, 100.0, signed_vol[:z_count])
            d2_zero_vol_meta.append({
                "file_day": d.isoformat(), "use_day": sessions[t + 1].isoformat(), "count": z_count,
                "instrument_ids": [int(x) for x in d2_ids[:z_count]],
            })
        d2_frame = pl.DataFrame({
            "dt": pl.Series([d.isoformat()] * d2_ids.size, dtype=pl.String),
            ii_col[D2_MICRO]: _ii_series(d2_ids, spec.instrument_mapping),
            "spread": pl.Series(spread, dtype=pl.Float64),
            "imbalance": pl.Series(imbalance, dtype=pl.Float64),
            "signed_vol": pl.Series(signed_vol, dtype=pl.Float64),
            "trade_vol": pl.Series(trade_vol, dtype=pl.Float64),
            "available_time": pl.Series([stamp(d)] * d2_ids.size, dtype=pl.String),
        })
        w.partition(D2_MICRO, d, d2_frame, stamp(d))
        cov_sum[D2_MICRO] += d2_ids.size / max(live.size, 1)

        # D3: mkt/valuation (~94% coverage, distinct persistent + daily ticker subset, YYYYMMDD int date)
        d3_persist = np.array([d3_base_mask[int(i)] for i in live], dtype=bool)
        d3_keep = d3_persist & (rng.random(live.size) < 0.979)
        d3_ids = live[rng.permutation(np.flatnonzero(d3_keep))]
        d3_date_int = int(d.strftime("%Y%m%d"))
        d3_frame = pl.DataFrame({
            "calc_date": pl.Series([d3_date_int] * d3_ids.size, dtype=pl.Int64),
            ii_col[D3_VALUATION]: _ii_series(d3_ids, spec.instrument_mapping),
            "pe": pl.Series(np.exp(rng.normal(2.7, 0.5, d3_ids.size)), dtype=pl.Float64),
            "pb": pl.Series(np.exp(rng.normal(0.7, 0.45, d3_ids.size)), dtype=pl.Float64),
            "mkt_cap": pl.Series(np.exp(rng.normal(21.0, 1.5, d3_ids.size)), dtype=pl.Float64),
            "available_time": pl.Series([stamp(d)] * d3_ids.size, dtype=pl.String),
        })
        w.partition(D3_VALUATION, d, d3_frame, stamp(d))
        cov_sum[D3_VALUATION] += d3_ids.size / max(live.size, 1)

        # D4: fund/events (sparse_event, 150-300/day, ~2-5% late known_at rows, mid-month r1 revisions)
        hi = max(spec.events_per_day_min, spec.events_per_day_max)
        ev_n = min(int(rng.integers(spec.events_per_day_min, hi + 1)), live.size)
        d4_ids = rng.choice(live, size=ev_n, replace=False)
        eps = rng.normal(1.2, 0.6, d4_ids.size)
        rev_growth = rng.normal(0.08, 0.15, d4_ids.size)
        late_mask = rng.random(d4_ids.size) < spec.late_row_rate
        if t >= use_start and not late_mask.any() and d4_ids.size > 0:
            late_mask[0] = True
        late_ts = stamp(sessions[t + 2], 12, 0)                   # visible only on use_day >= sessions[t + 3]
        known_ts = [late_ts if is_late else stamp(d) for is_late in late_mask]
        d4_late_n = int(late_mask.sum())
        d4_late_total += d4_late_n
        d4_rows_total += int(d4_ids.size)
        if d4_late_n > 0 and t >= use_start and t + 3 < phys and len(d4_late_days) < 12:
            d4_late_days.append({
                "file_day": d.isoformat(),
                "blocked_use_day": sessions[t + 1].isoformat(),
                "visible_use_day": sessions[t + 3].isoformat(),
                "late_count": d4_late_n,
                "late_ids": [int(x) for x in d4_ids[late_mask][:5]],
            })
        d4_frame = pl.DataFrame({
            "report_date": pl.Series([d] * d4_ids.size, dtype=pl.Date),
            ii_col[D4_EVENTS]: _ii_series(d4_ids, spec.instrument_mapping),
            "eps": pl.Series(eps, dtype=pl.Float64),
            "rev_growth": pl.Series(rev_growth, dtype=pl.Float64),
            "available_time": pl.Series(known_ts, dtype=pl.String),
        })
        w.partition(D4_EVENTS, d, d4_frame, stamp(d))
        d4_history[t] = d4_frame
        cov_sum[D4_EVENTS] += d4_ids.size / max(live.size, 1)

        if t in revision_publish_idxs and (t - 5) in d4_history:
            orig_t = t - 5
            orig_d = sessions[orig_t]
            base_df = d4_history[orig_t]
            rev_ts = stamp(d, 18, 0)                              # published on session t -> visible on sessions[t+1]
            rev_df = base_df.with_columns(
                (pl.col("eps") + 0.5).alias("eps"),
                (pl.col("rev_growth") + 0.05).alias("rev_growth"),
                pl.lit(rev_ts).alias("available_time"),
            )
            w.partition(D4_EVENTS, orig_d, rev_df, rev_ts, revision="r1")
            d4_revisions.append({
                "orig_day": orig_d.isoformat(),
                "publish_day": d.isoformat(),
                "before_use_day": d.isoformat(),
                "first_visible_use_day": sessions[t + 1].isoformat(),
                "revision_id": "r1",
                "snapshot_r0": f"{D4_EVENTS}:{orig_d.isoformat()}:r0",
                "snapshot_r1": f"{D4_EVENTS}:{orig_d.isoformat()}:r1",
            })

        # D5: alt/sentiment (~85% coverage, sparser ticker subset)
        d5_persist = np.array([d5_base_mask[int(i)] for i in live], dtype=bool)
        d5_keep = d5_persist & (rng.random(live.size) < 0.966)
        d5_ids = live[rng.permutation(np.flatnonzero(d5_keep))]
        d5_frame = pl.DataFrame({
            "obs_date": pl.Series([d.isoformat()] * d5_ids.size, dtype=pl.String),
            ii_col[D5_SENTIMENT]: _ii_series(d5_ids, spec.instrument_mapping),
            "sentiment": pl.Series(rng.normal(0.0, 1.0, d5_ids.size), dtype=pl.Float64),
            "buzz": pl.Series(np.exp(rng.normal(1.5, 0.8, d5_ids.size)), dtype=pl.Float64),
            "available_time": pl.Series([stamp(d)] * d5_ids.size, dtype=pl.String),
        })
        w.partition(D5_SENTIMENT, d, d5_frame, stamp(d))
        cov_sum[D5_SENTIMENT] += d5_ids.size / max(live.size, 1)

    if spec.instrument_mapping == "symbol_master":
        entries = [
            {"ticker": f"T{iid:06d}", "instrument_id": iid,
             "valid_from": valid_from[iid].isoformat(),
             "valid_to": valid_to[iid].isoformat() if valid_to[iid] is not None else None}
            for iid in sorted(valid_from)
        ]
        w.symbols(entries)

    parquet_files = sum(1 for _ in root.rglob("*.parquet"))
    parquet_bytes = sum(p.stat().st_size for p in root.rglob("*.parquet"))
    use_days = [sessions[i].isoformat() for i in range(use_start, phys)]
    manifest = {
        "status": "complete",
        "params": asdict(spec),
        "actual_data_kind": "synthetic",
        "physical_sessions": phys,
        "use_days_count": len(use_days),
        "use_days_first": use_days[0],
        "use_days_last": use_days[-1],
        "listing_drift_total": total_new,
        "delist_total": delist_total,
        "final_active_tickers": len(active),
        "coverage_observed": {f: round(cov_sum[f] / max(cov_days, 1), 4) for f in ALL_FAMILIES},
        "d4_rows_total": d4_rows_total,
        "d4_late_rows_total": d4_late_total,
        "d4_late_row_rate": round(d4_late_total / max(d4_rows_total, 1), 4),
        "d4_revisions": d4_revisions,
        "d4_late_sample_days": d4_late_days,
        "d2_zero_vol_days": d2_zero_vol_meta,
        "parquet_files": parquet_files,
        "parquet_bytes": parquet_bytes,
        "generate_s": round(time.perf_counter() - t0, 3),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (root / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
