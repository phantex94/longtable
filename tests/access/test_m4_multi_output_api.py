"""M4 unit, mask, cross-sectional helper, and compute-side +/-inf -> NaN tests."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from mock.tc03 import Writer, stamp
from quant_engine.access import (
    Alpha, AlphaMeta, FamilyRegistry, ReadDecl, load_alpha,
    xs_demean, xs_rank, xs_zscore,
)
from quant_engine.api import (
    Calendar, Catalog, Dag, Engine, Operator, OutputStore, Reason, Refusal, Status, run_use_day,
)
from quant_engine.runtime import run_operator

from .helpers import S5_DAYS, plan_ctx, s5_fixture
from .test_a04_a06_policies import _fill_fixture

ROOT = Path(__file__).resolve().parents[2]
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


def test_with_values_shapes_masks_and_validation(tmp_path):
    root = _multi_day_fixture(tmp_path / "fx")
    meta = AlphaMeta("probe", "1", "L1", ("o0",), (
        ReadDecl("m/a", ("x", "y"), lookback=3),
        ReadDecl("m/b", ("z",), lookback=3),
    ))
    _, ctx = plan_ctx(root, meta, DAYS[3])
    a, b = ctx.align(ctx.read("m/a", lookback=3, fields=("x", "y")),
                     ctx.read("m/b", lookback=3, fields=("z",)),
                     coverage="union", fill_value=0.0)
    w, n, _ = a.values.shape
    assert (w, n) == (3, 5)
    pos = {i: list(a.axis.ids).index(i) for i in range(1, 6)}  # A=1, B=2, C=3, D=4, E=5

    # 1D [N] -> latest decision row (W=1, C=1)
    vec = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    s1 = a.with_values(vec, fields=("sig",))
    assert s1.values.shape == (1, 5, 1)
    assert s1.dates == (a.dates[-1],) and s1.file_days == (a.file_days[-1],)
    assert s1.lineage == a.lineage and s1.axis == a.axis
    assert s1.fields == ("sig",)
    assert s1.observed_valid[0, pos[1], 0] and not s1.filled[0, pos[1], 0]
    assert not s1.observed_valid[0, pos[2], 0] and s1.filled[0, pos[2], 0]        # x was NaN->filled on B
    assert not s1.observed_valid[0, pos[3], 0] and not s1.filled[0, pos[3], 0]    # derived NaN on C
    assert s1.structural_absent[0, pos[4], 0] and s1.filled[0, pos[4], 0]         # D absent in m/a, filled

    # 2D [N, C] with C == C_self (fields inherited automatically)
    mat2 = np.column_stack([vec, vec * 2.0])
    s2 = a.with_values(mat2)
    assert s2.values.shape == (1, 5, 2) and s2.fields == ("x", "y")
    assert not s2.observed_valid[0, pos[2], 0] and s2.observed_valid[0, pos[2], 1]  # per-column masks kept

    # 2D [N, 10] multi-output with explicit fields
    mat10 = np.tile(np.arange(1, 6, dtype=np.float64)[:, None], (1, 10))
    outs = tuple(f"sig_{j:02d}" for j in range(10))
    s10 = a.with_values(mat10, fields=outs)
    assert s10.values.shape == (1, 5, 10) and s10.fields == outs
    assert s10.structural_absent[0, pos[4]].all()
    assert not s10.structural_absent[0, pos[1]].any()

    # 3D [W, N, C] preserves full window
    cube = a.values * 2.0
    s3 = a.with_values(cube)
    assert s3.values.shape == (3, 5, 2) and s3.dates == a.dates and s3.file_days == a.file_days

    # Validation refusals
    for bad_vals, kw in (
        (np.ones(4), {"fields": ("sig",)}),                      # wrong N
        (np.ones((5, 0)), {"fields": ()}),                       # C == 0
        (np.ones((2, 5, 2)), {}),                                # wrong W
        (np.ones((1, 1, 5, 2)), {}),                             # 4D
        (np.ones((5, 3)), {}),                                   # C != len(self.fields) without fields
        (np.ones((5, 3)), {"fields": ("a", "b")}),               # field count mismatch
        (np.ones((5, 2)), {"fields": ("a", "a")}),               # duplicate fields
        (["not", "a", "num", "x", "y"], {"fields": ("a",)}),     # non-numeric
    ):
        with pytest.raises(Refusal) as err:
            a.with_values(bad_vals, **kw)
        assert err.value.reason == Reason.INVALID_INPUT


def test_multi_field_ctx_emit_preserves_domain_and_masks_downstream(tmp_path):
    root, days = _fill_fixture(tmp_path / "fill")
    reg = FamilyRegistry.load(root / "families")

    class MultiEmit(Alpha):
        def compute(self, ctx):
            a, z = ctx.align(ctx.read("f/a", fields=("x", "y")), ctx.read("f/b.z"),
                             coverage="union", fill_values=[0, 0])
            # Emit with columns reversed relative to meta.outputs to verify name-based reordering
            rev = a.with_values(np.column_stack([a.last()[:, 1], a.last()[:, 0]]), fields=("y", "x"))
            ctx.emit(rev)

    class KeywordEmit(Alpha):
        def compute(self, ctx):
            a, z = ctx.align(ctx.read("f/a", fields=("x", "y")), ctx.read("f/b.z"),
                             coverage="union", fill_values=[0, 0])
            ctx.emit(x=a.field("x"), y=a.field("y"))

    seen = {}

    class Downstream(Alpha):
        def compute(self, ctx):
            seen["both"] = s = ctx.read("multi", fields=("x", "y"))
            ctx.emit(s.field("x"))

    multi = MultiEmit(AlphaMeta("multi", "1", "L1", ("x", "y"), (ReadDecl("f/a", ("x", "y")), ReadDecl("f/b", ("z",)))))
    kw = KeywordEmit(AlphaMeta("kw", "1", "L1", ("x", "y"), (ReadDecl("f/a", ("x", "y")), ReadDecl("f/b", ("z",)))))
    down = Downstream(AlphaMeta("down", "1", "L2", ("out",), (ReadDecl("multi", ("x", "y"), kind="alpha"),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((multi.spec(reg), kw.spec(reg), down.spec())), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, days[2])
    assert {k: r.status for k, r in rec.items()} == {"multi": Status.FRESH, "kw": Status.FRESH, "down": Status.FRESH}

    f_multi = eng.store.read(rec["multi"]).sort("instrument_id")
    f_kw = eng.store.read(rec["kw"]).sort("instrument_id")
    assert f_multi.columns == f_kw.columns
    for col in f_multi.columns:
        assert f_multi[col].to_list() == f_kw[col].to_list(), col

    # Downstream L2 inherits per-column filled and structural absence accurately
    s = seen["both"]
    pos = {t: list(s.axis.ids).index(i) for i, t in enumerate("PQRS", start=1)}
    assert s.observed_invalid[0, pos["Q"], 0] and s.filled[0, pos["Q"], 0] and not s.structural_absent[0, pos["Q"], 0]
    assert s.structural_absent[0, pos["S"], 0] and s.filled[0, pos["S"], 0]
    assert s.observed_valid[0, pos["P"], 0] and not s.filled[0, pos["P"], 0]


def test_example_multi_output_alpha_runs_end_to_end(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    reg = FamilyRegistry.load(root / "families")
    alpha = load_alpha(ROOT / "alphas" / "example_multi_output.json")
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((alpha.spec(reg),)), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, S5_DAYS[2])["example_multi_output"]
    assert rec.status == Status.FRESH and rec.row_count == 5
    df = eng.store.read(rec).sort("instrument_id")
    assert df["sum_raw"].to_list() == [10.0, 22.0, 33.0, 4.0, 50.0]
    assert abs(sum(df["sum_dm"].to_list())) < 1e-12
    assert abs(np.std(df["sum_z"].to_numpy()) - 1.0) < 1e-12
    for col in ("sum_raw", "sum_dm", "sum_z"):
        assert f"{col}__filled" in df.columns and f"{col}__absent" in df.columns


def test_ctx_emit_refuses_bad_arguments(tmp_path):
    root = s5_fixture(tmp_path / "s5")
    meta = AlphaMeta("bad", "1", "L1", ("x", "y"), (ReadDecl("example/a", ("value",)),))
    _, ctx = plan_ctx(root, meta, S5_DAYS[2])
    a = ctx.read("example/a.value")
    with pytest.raises(Refusal):
        ctx.emit(a)                                              # 1-col series for 2-output meta
    with pytest.raises(Refusal):
        ctx.emit(a, x=a)                                         # both positional and kwargs
    with pytest.raises(Refusal):
        ctx.emit(np.ones((a.axis.size, 2)))                      # raw ndarray instead of AlignedSeries
    with pytest.raises(Refusal):
        ctx.emit(a.with_values(np.ones((a.axis.size, 2)), fields=("x", "wrong")))


def test_last_readonly_and_observed_views(tmp_path):
    root = _multi_day_fixture(tmp_path / "fx")
    meta = AlphaMeta("probe", "1", "L1", ("o",), (
        ReadDecl("m/a", ("x",), lookback=2),
        ReadDecl("m/b", ("z",), lookback=2),
    ))
    _, ctx = plan_ctx(root, meta, DAYS[3])
    a_obs, _ = ctx.align(ctx.read("m/a.x", lookback=2), ctx.read("m/b.z", lookback=2),
                         coverage="union", fill_value=0.0, sample="observed")
    a_inc = a_obs.with_sample_policy("include_filled")
    last = a_obs.last()
    assert last.shape == (5, 1) and not last.flags.writeable and np.shares_memory(last, a_obs.values)
    with pytest.raises(ValueError, match="read-only"):
        last[0, 0] = 999.0
    # Calling last() did not make a_obs.values read-only
    assert a_obs.values.flags.writeable

    pos = {i: list(a_obs.axis.ids).index(i) for i in range(1, 6)}
    obs_arr = a_obs.observed()
    inc_arr = a_inc.observed()
    # B (id=2) was NaN->filled, D (id=4) was absent->filled
    assert np.isnan(obs_arr[-1, pos[2], 0]) and np.isnan(obs_arr[-1, pos[4], 0])
    assert inc_arr[-1, pos[2], 0] == 0.0 and inc_arr[-1, pos[4], 0] == 0.0
    assert obs_arr[-1, pos[1], 0] == a_obs.values[-1, pos[1], 0]


def test_xs_helpers_domain_and_nonfinite_isolation(tmp_path):
    # Pure array checks: 1D [N], 2D [N, C], 3D [W, N, C]
    base = np.array([10.0, 20.0, 20.0, 40.0])
    polluted = np.array([10.0, 20.0, 20.0, 40.0, 1e12, -1e12, np.inf, -np.inf, np.nan])
    mask = np.array([True, True, True, True, False, False, True, True, True])

    dm_ref = base - base.mean()
    zs_ref = dm_ref / base.std()
    rk_ref = (rankdata(base, method="average") - 1.0) / (base.size - 1.0)

    dm = xs_demean(polluted, mask=mask)
    zs = xs_zscore(polluted, mask=mask)
    rk = xs_rank(polluted, mask=mask)
    np.testing.assert_array_equal(dm[:4], dm_ref)
    np.testing.assert_array_equal(zs[:4], zs_ref)
    np.testing.assert_array_equal(rk[:4], rk_ref)
    assert np.isnan(dm[4:]).all() and np.isnan(zs[4:]).all() and np.isnan(rk[4:]).all()

    # Constant, single-valid, and empty cross-sections never produce +/-inf
    const = np.array([5.0, 5.0, 5.0])
    np.testing.assert_array_equal(xs_demean(const), [0.0, 0.0, 0.0])
    assert np.isnan(xs_zscore(const)).all()
    np.testing.assert_array_equal(xs_rank(const), [0.5, 0.5, 0.5])

    single = np.array([7.0, np.nan, np.inf])
    assert xs_demean(single)[0] == 0.0 and np.isnan(xs_demean(single)[1:]).all()
    assert np.isnan(xs_zscore(single)).all()
    assert xs_rank(single)[0] == 0.5 and np.isnan(xs_rank(single)[1:]).all()

    empty = np.array([np.nan, np.inf])
    assert np.isnan(xs_demean(empty)).all() and np.isnan(xs_zscore(empty)).all() and np.isnan(xs_rank(empty)).all()

    # 2D [N, C] and 3D [W, N, C] array support + mask broadcasting
    mat2 = np.column_stack([polluted, polluted * -2.0])
    assert xs_demean(mat2, mask=mask).shape == (9, 2)
    np.testing.assert_array_equal(xs_rank(mat2, mask=mask)[:4, 0], rk_ref)
    cube3 = np.stack([mat2, mat2 + 100.0])
    assert xs_zscore(cube3, mask=mask).shape == (2, 9, 2)
    np.testing.assert_allclose(xs_zscore(cube3, mask=mask)[1, :4, 0], zs_ref, rtol=1e-12, atol=1e-12)

    # AlignedSeries methods & exported functions strictly exclude filled/absent/out-of-domain rows
    root = _multi_day_fixture(tmp_path / "fx")
    meta = AlphaMeta("probe", "1", "L1", ("o",), (
        ReadDecl("m/a", ("x",), lookback=2),
        ReadDecl("m/b", ("z",), lookback=2),
    ))
    _, ctx = plan_ctx(root, meta, DAYS[3])
    # Fill missing/absent cells with a huge constant 1e9 under sample="observed"
    a_huge, _ = ctx.align(ctx.read("m/a.x", lookback=2), ctx.read("m/b.z", lookback=2),
                          coverage="union", fill_value=1e9, sample="observed")
    a_nan, _ = ctx.align(ctx.read("m/a.x", lookback=2), ctx.read("m/b.z", lookback=2),
                         coverage="union", fill_value=None, sample="observed")
    for fn, meth in ((xs_demean, "xs_demean"), (xs_rank, "xs_rank"), (xs_zscore, "xs_zscore")):
        got_fn = fn(a_huge)
        got_meth = getattr(a_huge, meth)()
        ref = fn(a_nan)
        np.testing.assert_array_equal(got_fn.values, ref.values)
        np.testing.assert_array_equal(got_meth.values, ref.values)
        assert got_fn.domain.shape == a_huge.domain.shape
        # Filled cells B (id=2) and D (id=4) must stay NaN and not pollute A, C, E
        pos = {i: list(a_huge.axis.ids).index(i) for i in range(1, 6)}
        assert np.isnan(got_fn.values[-1, pos[2], 0]) and np.isnan(got_fn.values[-1, pos[4], 0])
        assert np.isfinite(got_fn.values[-1, [pos[1], pos[3], pos[5]], 0]).all()

    with pytest.raises(Refusal):
        xs_demean(a_huge, mask=np.ones(3, dtype=bool))


def test_compute_inf_sanitization_isolates_bad_column_in_10_output_group(tmp_path):
    root = _multi_day_fixture(tmp_path / "fx")
    reg = FamilyRegistry.load(root / "families")
    outs = tuple(f"sig_{j:02d}" for j in range(10))

    class TenOutputWithInf(Alpha):
        def compute(self, ctx):
            a, b = ctx.align(ctx.read("m/a.x"), ctx.read("m/b.z"), coverage="union", fill_value=0.0)
            mat = np.column_stack([a.last()[:, 0] + j for j in range(10)])
            if ctx.data_day == DAYS[2]:
                mat[0, 9] = np.inf
                mat[1, 9] = -np.inf
                mat[2, 9] = np.inf
            ctx.emit(a.with_values(mat, fields=self.meta.outputs))

    class Down(Alpha):
        def compute(self, ctx):
            s = ctx.read("ten", fields=("sig_00", "sig_09"))
            ctx.emit(s)

    ten = TenOutputWithInf(AlphaMeta("ten", "1", "L1", outs, (
        ReadDecl("m/a", ("x",)), ReadDecl("m/b", ("z",)),
    )))
    down = Down(AlphaMeta("down", "1", "L2", ("sig_00", "sig_09"), (
        ReadDecl("ten", ("sig_00", "sig_09"), kind="alpha"),
    )))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((ten.spec(reg), down.spec())), OutputStore(tmp_path / "out"))

    # Healthy day: no inf_sanitized key in diagnostics
    r_ok = run_use_day(eng, DAYS[2])
    assert r_ok["ten"].status == Status.FRESH
    assert "inf_sanitized" not in r_ok["ten"].diagnostics

    # Bad day: 3 +/-inf cells in sig_09 -> sanitized to NaN, group stays FRESH, siblings healthy
    r_bad = run_use_day(eng, DAYS[3])
    rec = r_bad["ten"]
    assert rec.status == Status.FRESH
    assert rec.diagnostics["inf_sanitized"] == {"sig_09": 3}
    assert rec.diagnostics["inf_sanitized_total"] == 3
    assert r_bad["down"].status == Status.FRESH

    df = eng.store.read(rec).sort("instrument_id")
    for c in outs[:9]:
        assert np.isfinite(df[c].to_numpy()).all(), c
    sig9 = df["sig_09"].to_numpy()
    assert not np.isinf(sig9).any()
    assert int(np.isnan(sig9).sum()) == 3
    assert df["sig_09__filled"].to_numpy()[:3].tolist() == [False, False, False]

    # Idempotent replay on committed sanitized receipt succeeds without conflict
    assert eng.run("ten", DAYS[3]) == rec

    # Out-of-domain +/-inf is NOT counted in inf_sanitized
    class OutOfDomainInf(Alpha):
        def compute(self, ctx):
            a, _ = ctx.align(ctx.read("m/a.x"), ctx.read("m/b.z"), coverage="intersection", fill_value=None)
            vec = a.last()[:, 0].copy()
            vec[~a.domain[-1]] = np.inf
            ctx.emit(a.with_values(vec, fields=self.meta.outputs))

    ood = OutOfDomainInf(AlphaMeta("ood", "1", "L1", ("v",), (ReadDecl("m/a", ("x",)), ReadDecl("m/b", ("z",)))))
    eng2 = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                  Dag((ood.spec(reg),)), OutputStore(tmp_path / "out2"))
    rec2 = run_use_day(eng2, DAYS[3])["ood"]
    assert rec2.status == Status.FRESH and "inf_sanitized" not in rec2.diagnostics


def test_emit_rows_and_keyword_emit_also_sanitize_inf(tmp_path):
    root = _multi_day_fixture(tmp_path / "fx")
    reg = FamilyRegistry.load(root / "families")

    class KwInf(Alpha):
        def compute(self, ctx):
            a = ctx.read("m/a.x")
            bad = a.with_values(np.where(a.axis.ids == 1, np.inf, 1.0), fields=("bad",))
            good = a.with_values(np.ones(a.axis.size), fields=("good",))
            ctx.emit(good=good, bad=bad)

    class RowsInf(Alpha):
        def compute(self, ctx):
            a = ctx.read("m/a.x")
            ids, vals = a.rows()
            mat = np.column_stack([vals[:, 0], np.full(ids.size, -np.inf)])
            ctx.emit_rows(ids, mat)

    kw = KwInf(AlphaMeta("kw_inf", "1", "L1", ("good", "bad"), (ReadDecl("m/a", ("x",)),)))
    rows = RowsInf(AlphaMeta("rows_inf", "1", "L1", ("ok", "bad_col"), (ReadDecl("m/a", ("x",)),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((kw.spec(reg), rows.spec(reg))), OutputStore(tmp_path / "out"))
    recs = run_use_day(eng, DAYS[3])
    assert recs["kw_inf"].status == Status.FRESH
    assert recs["kw_inf"].diagnostics["inf_sanitized"] == {"bad": 1}
    assert recs["kw_inf"].diagnostics["inf_sanitized_total"] == 1
    assert recs["rows_inf"].status == Status.FRESH
    assert recs["rows_inf"].diagnostics["inf_sanitized"] == {"bad_col": 4}
    assert recs["rows_inf"].diagnostics["inf_sanitized_total"] == 4


def test_upstream_raw_inf_still_refuses_with_column_names(tmp_path):
    # 1. Daily raw partition (DataAccess.block)
    root = tmp_path / "raw_daily"
    w = Writer(root)
    w.calendar(DAYS[:3])
    w.symbols([{"ticker": t, "instrument_id": i, "valid_from": "2020-01-01", "valid_to": None}
               for i, t in enumerate(["A", "B"], start=1)])
    w.family("d/px", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0})
    w.family("d/sp", {"di_index": "day", "ii_index": "tk", "di_shift_back_days": 0, "grain": "sparse_event"})
    d, at = DAYS[1], stamp(DAYS[1])
    w.partition("d/px", d, pl.DataFrame({
        "day": [d, d], "tk": ["A", "B"], "ok_col": [1.0, 2.0], "bad_daily": [np.inf, 2.0],
        "available_time": [at, at],
    }), at)
    w.partition("d/sp", d, pl.DataFrame({
        "day": [d, d], "tk": ["A", "B"], "ok_s": [1.0, 2.0], "bad_sparse": [1.0, -np.inf],
        "available_time": [at, at],
    }), at)
    reg = FamilyRegistry.load(root / "families")

    class ReadDaily(Alpha):
        def compute(self, ctx):
            ctx.emit(ctx.read("d/px", fields=("ok_col", "bad_daily")))

    class ReadSparse(Alpha):
        def compute(self, ctx):
            ctx.emit(ctx.read("d/sp", fields=("ok_s", "bad_sparse")))

    a_daily = ReadDaily(AlphaMeta("a_daily", "1", "L1", ("ok_col", "bad_daily"),
                                  (ReadDecl("d/px", ("ok_col", "bad_daily")),)))
    a_sparse = ReadSparse(AlphaMeta("a_sparse", "1", "L1", ("ok_s", "bad_sparse"),
                                    (ReadDecl("d/sp", ("ok_s", "bad_sparse")),)))
    eng = Engine(Catalog(root, reg), Calendar.from_json(root / "calendar.json"),
                 Dag((a_daily.spec(reg), a_sparse.spec(reg))), OutputStore(tmp_path / "out"))
    rec = run_use_day(eng, DAYS[2])
    assert rec["a_daily"].status == Status.QUARANTINED
    assert rec["a_daily"].diagnostics["evidence"]["inf_columns"] == ["bad_daily"]
    assert rec["a_daily"].diagnostics["evidence"]["inf_by_column"] == {"bad_daily": 1}
    assert rec["a_sparse"].status == Status.QUARANTINED
    assert rec["a_sparse"].diagnostics["evidence"]["inf_columns"] == ["bad_sparse"]
    assert rec["a_sparse"].diagnostics["evidence"]["inf_by_column"] == {"bad_sparse": 1}

    # 2. Direct non-context Operator refusal includes offending output column names
    def bad_op(*_):
        return np.array([1, 2]), np.array([[1.0, np.inf], [2.0, -np.inf]])

    with pytest.raises(Refusal) as err:
        run_operator(None, Operator("raw_op", "1", bad_op), {}, outputs=("healthy", "broken_col"))
    assert err.value.reason == Reason.INVALID_INPUT
    assert err.value.evidence["inf_columns"] == ["broken_col"]
    assert err.value.evidence["inf_by_column"] == {"broken_col": 2}

    # 3. Legacy load_aligned_day raw-input refusal includes offending column names
    from quant_engine.api import AlphaSpec, resolve_day
    from quant_engine.runtime import load_aligned_day

    root_id = tmp_path / "raw_legacy"
    w2 = Writer(root_id)
    w2.calendar(DAYS[:3])
    w2.family("d/leg", {"di_index": "day", "ii_index": "instrument_id", "di_shift_back_days": 0,
                        "instrument_mapping": "identity"})
    w2.partition("d/leg", d, pl.DataFrame({
        "day": [d, d], "instrument_id": [1, 2], "ok_c": [1.0, 2.0], "bad_legacy": [np.inf, 2.0],
        "available_time": [at, at],
    }), at)
    reg2 = FamilyRegistry.load(root_id / "families")
    spec = AlphaSpec("leg", "L1", 1, (reg2.spec("d/leg", ("ok_c", "bad_legacy")),), (), ("o",),
                     Operator("noop", "1", bad_op))
    cat2, cal2 = Catalog(root_id, reg2), Calendar.from_json(root_id / "calendar.json")
    plan2 = resolve_day(DAYS[2], spec, cat2, cal2)
    with pytest.raises(Refusal) as err2:
        load_aligned_day(plan2, spec, cat2)
    assert err2.value.reason == Reason.INVALID_INPUT
    assert err2.value.evidence["inf_columns"] == ["bad_legacy"]
    assert err2.value.evidence["inf_by_column"] == {"bad_legacy": 1}
