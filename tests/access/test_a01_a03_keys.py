"""TC03 A01 (family keys, duplicates, business vs physical time), A02 (exact map vs join oracle), A03 (as-of)."""
from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mock.tc03 import Writer, stamp
from quant_engine.access import FamilyError, FamilyRegistry, parse_family
from quant_engine.api import Refusal, Status

from . import oracle
from .helpers import ROOT, plan_ctx, probe_meta

MARKET = ("tc03/market", ("close", "volume", "turnover"))


def _assert_matches(series, want: dict[int, tuple], t: int = -1) -> None:
    """Values and key coverage of one decision row equal the oracle's id -> values."""
    ids = series.axis.ids
    assert set(ids[series.key_coverage[t]].tolist()) == set(want)
    for pos in np.flatnonzero(series.key_coverage[t]):
        got, exp = series.values[t][pos], np.asarray(want[int(ids[pos])], dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(exp))
        np.testing.assert_array_equal(got[~np.isnan(got)], exp[~np.isnan(exp)])
    assert np.isnan(series.values[t][~series.key_coverage[t]]).all()


@pytest.mark.acceptance("A01", variant="key_mapping")
def test_a01_keys_dtypes_order_and_time(tc03_root, access_evidence):
    """Different di/ii column names and dtypes map to (day, instrument_id); rows out of key order are fine."""
    S = oracle.sessions(tc03_root)
    di = S[12]
    meta = probe_meta((*MARKET, 2), ("tc03/risk", ("beta", "size"), 1), ("tc03/flow", ("net_flow",), 1))
    plan, ctx = plan_ctx(tc03_root, meta, di)
    assert plan.status == Status.FRESH
    market = ctx.read("tc03/market", lookback=2, fields=MARKET[1])
    risk = ctx.read("tc03/risk", fields=("beta", "size"))
    flow = ctx.read("tc03/flow.net_flow")
    data_day = S[11]
    # business time: decision rows are data days; physical file days follow each family's shift (LT-002)
    assert market.dates == (S[10], S[11]) and market.file_days == (S[10], S[11])
    assert risk.dates == (data_day,) and risk.file_days == (S[10],)          # di_shift_back_days = 1
    assert market.dtype == "float32,float64,int64"
    cutoff = plan.cutoff
    for k, d in enumerate(market.file_days):
        _assert_matches(market, oracle.daily(tc03_root, MARKET[0], d, cutoff, MARKET[1]), k)
    _assert_matches(risk, oracle.daily(tc03_root, "tc03/risk", S[10], cutoff, ("beta", "size")))
    _assert_matches(flow, oracle.daily(tc03_root, "tc03/flow", S[11], cutoff, ("net_flow",)))
    raw = pl.read_parquet(next(tc03_root.glob(f"tc03/market/date={S[11].isoformat()}/*.parquet")))
    assert raw["ticker"].to_list() != sorted(raw["ticker"].to_list())     # the file really is out of key order
    access_evidence("a01_key_mapping.json", {"use_day": di, "families": {
        "tc03/market": {"di_index": "trade_date (Date)", "ii_index": "ticker", "file_days": market.file_days},
        "tc03/risk": {"di_index": "date (int yyyymmdd)", "ii_index": "instrument", "file_days": risk.file_days},
        "tc03/flow": {"di_index": "dt (text)", "ii_index": "code", "file_days": flow.file_days}},
        "dtypes": market.dtype, "oracle": "tests/access/oracle.py daily()"})


@pytest.mark.acceptance("A01", variant="symbol_master")
def test_a01_ticker_change_delisting_listing(tc03_root):
    """ii -> instrument_id through the dated master: renamed ticker keeps its id, delisted id leaves, new id enters."""
    S = oracle.sessions(tc03_root)
    meta = probe_meta((*MARKET, 1))
    events = json.loads((tc03_root / "run_manifest.json").read_text())["symbol_events"]
    change = date.fromisoformat(events["ticker_change"]["on"])
    for day in (S[S.index(change) - 1], change):
        plan, ctx = plan_ctx(tc03_root, meta, S[S.index(day) + 1])
        close = ctx.read("tc03/market.close")
        raw = pl.read_parquet(next(tc03_root.glob(f"tc03/market/date={day.isoformat()}/*.parquet")))
        tickers = set(raw["ticker"].to_list())
        assert ("T007" in tickers) == (day < change) and ("N007" in tickers) == (day >= change)
        present = set(close.axis.ids[close.key_coverage[-1]].tolist())
        assert (1007 in present) == bool({"T007", "N007"} & tickers)
    last = date.fromisoformat(events["delisting"]["last_day"])
    _, ctx = plan_ctx(tc03_root, meta, S[S.index(last) + 2])
    assert 1009 not in ctx.read("tc03/market.close").axis.ids[ctx.read("tc03/market.close").key_coverage[-1]]
    first = date.fromisoformat(events["listing"]["first_day"])
    _, ctx = plan_ctx(tc03_root, meta, S[S.index(first)])                   # data day = day before listing
    assert events["listing"]["instrument_id"] not in ctx.read("tc03/market.close").axis.ids


def _one_day_family(root: Path, name: str, spec: dict, frame: pl.DataFrame, days: list[date]) -> None:
    w = Writer(root)
    w.calendar(days)
    w.family(name, spec)
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for t, i in (("AA", 1), ("BB", 2), ("CC", 3))])
    w.partition(name, days[1], frame, stamp(days[1]))


DAYS = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)]


@pytest.mark.acceptance("A01", variant="duplicate_key_policy")
def test_a01_duplicates_refused_only_on_full_declared_key(tmp_path):
    d = DAYS[1]
    # daily family, key (di, ii): a repeated ticker is refused (quarantine), never de-duplicated
    dup = pl.DataFrame({"day": [d] * 3, "tk": ["AA", "BB", "AA"], "v": [1.0, 2.0, 3.0], "available_time": [stamp(d)] * 3})
    _one_day_family(tmp_path / "daily", "t/x", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0}, dup, DAYS)
    with pytest.raises(Refusal) as err:
        plan_ctx(tmp_path / "daily", probe_meta(("t/x", ("v",), 1)), DAYS[2])
    assert err.value.evidence == {"source": "t/x", "duplicate_ids": [1]}
    # event family, key (di, ii, seq) with tie-breaker seq: repeated (di, ii) is legal, the highest seq wins
    ev = pl.DataFrame({"day": [d] * 4, "tk": ["AA", "AA", "BB", "CC"], "seq": [2, 1, 1, 7], "v": [20.0, 10.0, 5.0, 7.0],
                       "available_time": [stamp(d)] * 4})
    spec = {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0, "key": ["day", "tk", "seq"],
            "tie_breaker": "seq"}
    _one_day_family(tmp_path / "event", "t/e", spec, ev, DAYS)
    _, ctx = plan_ctx(tmp_path / "event", probe_meta(("t/e", ("v",), 1)), DAYS[2])
    ids, vals = ctx.read("t/e.v").rows()
    assert ids.tolist() == [1, 2, 3] and vals[:, 0].tolist() == [20.0, 5.0, 7.0]
    # ... but a repeated full key (same seq) is refused
    bad = ev.with_columns(pl.Series("seq", [1, 1, 1, 7]))
    _one_day_family(tmp_path / "event_dup", "t/e", spec, bad, DAYS)
    with pytest.raises(Refusal) as err:
        plan_ctx(tmp_path / "event_dup", probe_meta(("t/e", ("v",), 1)), DAYS[2])
    assert err.value.evidence["duplicate_full_key"] == [1]


@pytest.mark.acceptance("A01", variant="business_vs_physical_time")
def test_a01_di_column_is_not_rewritten(tmp_path):
    """A daily row whose di value differs from its file day is refused, not moved; unknown tickers are refused."""
    d = DAYS[1]
    frame = pl.DataFrame({"day": [d, DAYS[0]], "tk": ["AA", "BB"], "v": [1.0, 2.0], "available_time": [stamp(d)] * 2})
    _one_day_family(tmp_path / "di", "t/x", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0}, frame, DAYS)
    with pytest.raises(Refusal) as err:
        plan_ctx(tmp_path / "di", probe_meta(("t/x", ("v",), 1)), DAYS[2])
    assert err.value.evidence["di_mismatch_rows"] == 1
    frame = pl.DataFrame({"day": [d, d], "tk": ["AA", "ZZ"], "v": [1.0, 2.0], "available_time": [stamp(d)] * 2})
    _one_day_family(tmp_path / "tk", "t/x", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0}, frame, DAYS)
    with pytest.raises(Refusal) as err:
        plan_ctx(tmp_path / "tk", probe_meta(("t/x", ("v",), 1)), DAYS[2])
    assert err.value.evidence["unknown_instruments"] == 1


NON_SEED_FAMILIES = {"analyst/eps", "barra/basis"} | {
    f"barra/{region}/{kind}" for region in ("JP", "TW", "CN") for kind in ("exposure", "weight", "basis")
}


@pytest.mark.acceptance("A01", variant="registry_validation")
def test_a01_family_json_validation_and_seed_conversion():
    with pytest.raises(FamilyError, match="'di_index' is required"):
        parse_family("x/y", {"ii_index": "t", "di_shift_back_days": 0}, "x/y.json")
    with pytest.raises(FamilyError, match="'di_shift_back_days'"):
        parse_family("x/y", {"di_index": "d", "ii_index": "t", "di_shift_back_days": -1}, "x/y.json")
    with pytest.raises(FamilyError, match="'lag' is not a Data Family member"):
        parse_family("x/y", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0, "lag": 1}, "x/y.json")
    with pytest.raises(FamilyError, match="tie_breaker"):
        parse_family("x/y", {"di_index": "d", "ii_index": "t", "di_shift_back_days": 0, "tie_breaker": "seq"}, "x/y.json")
    seed = json.loads((ROOT / "configs" / "datasets.json").read_text())["datasets"]
    families = FamilyRegistry.load(ROOT / "configs" / "families")
    assert set(families.families) == set(seed) | NON_SEED_FAMILIES
    for name, old in seed.items():
        fam = families[name]
        assert (fam.di_shift_back_days, fam.grain, fam.expected_update) == (
            old["di_shift_back_days"], old["grain"], old.get("expected_update", "each_sample"))
        assert list(fam.key) == old.get("key", ["date", "instrument_id"])


@pytest.mark.acceptance("A02")
def test_a02_exact_maps_match_canonical_join(tc03_root, access_evidence):
    """Random DIs, random family subsets and orders, changing universes: ctx.read == independent join oracle."""
    S = oracle.sessions(tc03_root)
    rng = random.Random(20261218)
    pool = [("tc03/market", ("close", "volume")), ("tc03/risk", ("beta",)), ("tc03/flow", ("net_flow",)),
            ("tc03/events", ("size",))]
    checked = []
    for _ in range(24):
        di = S[rng.randrange(3, 29)]
        picks = rng.sample(pool, rng.randint(1, len(pool)))
        lookback = rng.randint(1, 3)
        meta = probe_meta(*[(f, c, lookback) for f, c in picks])
        plan, ctx = plan_ctx(tc03_root, meta, di)
        if ctx is None:
            checked.append({"use_day": di, "status": plan.status.value})
            continue
        for fam, cols in rng.sample(picks, len(picks)):
            s = ctx.read(fam, lookback=lookback, fields=cols)
            for k, d in enumerate(s.file_days):
                if fam == "tc03/events":
                    want = _events_oracle(tc03_root, d, plan.cutoff)
                else:
                    want = oracle.daily(tc03_root, fam, d, plan.cutoff, cols)
                _assert_matches(s, want, k)
        checked.append({"use_day": di, "families": [f for f, _ in picks], "lookback": lookback,
                        "axis_n": ctx.axis.size})
    assert sum("families" in c for c in checked) >= 15
    access_evidence("a02_exact_map.json", {"cases": checked, "oracle": "full read + dict join per row"})


def _events_oracle(root, d, cutoff):
    best = {}
    for r in oracle.rows(root, "tc03/events", oracle.chosen_version(root, "tc03/events", d, cutoff), cutoff,
                         ("size", "seq")):
        if r["id"] not in best or r["seq"] > best[r["id"]][1]:
            best[r["id"]] = (r["size"], r["seq"])
    return {i: (v[0],) for i, v in best.items()}


@pytest.mark.acceptance("A03")
def test_a03_backward_asof_bitemporal(tc03_root, access_evidence):
    """Sparse reports: as-of on report_date, versions by known time, revisions, tolerance and predecessors."""
    S = oracle.sessions(tc03_root)
    fam = json.loads((tc03_root / "families" / "tc03" / "fundamental.json").read_text())
    tol = fam["asof_tolerance_sessions"]
    cases, expired = [], 0
    for i in range(6, 29):
        meta = probe_meta(("tc03/fundamental", ("eps", "bvps"), 6))
        plan, ctx = plan_ctx(tc03_root, meta, S[i])
        if ctx is None:
            continue
        s = ctx.read("tc03/fundamental", lookback=6, fields=("eps", "bvps"))
        latest = S[i - 2]                                   # data day S[i-1], shift 1
        assert s.file_days[-1] == latest and s.time_semantics == "asof_backward"
        want = oracle.asof(tc03_root, "tc03/fundamental", latest, list(s.file_days), plan.cutoff, tol, ("eps", "bvps"))
        for k in range(len(s.file_days)):
            _assert_matches(s, want[k], k)
        unbounded = oracle.asof(tc03_root, "tc03/fundamental", latest, list(s.file_days), plan.cutoff, None, ("eps",))
        expired += sum(len(set(u) - set(w)) for u, w in zip(unbounded, want))
        cases.append({"use_day": S[i], "asof_days": s.file_days, "covered": s.key_coverage.sum(axis=1).tolist()})
    # the late r1 of report day S[5] (eps + 100) is invisible before its known time and used after it
    meta = probe_meta(("tc03/fundamental", ("eps",), 1))
    before = plan_ctx(tc03_root, meta, S[7])[1].read("tc03/fundamental.eps")     # cutoff S[7] 08:30 < r1 (S[8] 11:00)
    after = plan_ctx(tc03_root, meta, S[9])[1].read("tc03/fundamental.eps")
    assert before.lineage[-1].endswith(":r0") and after.lineage[-1].endswith(":r1")
    assert np.nanmax(after.values) > 50 > np.nanmax(before.values)
    # file day S[10] re-states report day S[5] (eps 9.0, known S[11]): it outranks the older r1 for as-of S[5..9]
    s = plan_ctx(tc03_root, probe_meta(("tc03/fundamental", ("eps",), 6)), S[12])[1].read(
        "tc03/fundamental.eps", lookback=6)
    restated = [list(s.axis.ids).index(i) for i in (1000, 1001, 1002)]
    assert s.file_days[0] == S[5] and (s.values[0, restated, 0] == 9.0).all()
    assert expired > 0      # the tolerance really removed stale states (they are not carried forever)
    access_evidence("a03_asof.json", {"tolerance_sessions": tol, "cases": cases, "states_expired_by_tolerance": expired,
                                      "oracle": "tests/access/oracle.py asof(): brute force over every legal row"})
