"""R01 hand calculation, R13 eligibility/numerics, R10 spec mixing — kernel level and invalid fixture."""
from __future__ import annotations

import numpy as np
import pytest

from quant_engine.api import Reason, Refusal, Status
from quant_engine.models.ridge import (
    Contribution,
    SeriesSpec,
    WindowState,
    canonical_reduce,
    daily_gram,
    predict,
    solve_ridge,
    split,
)
from reference.oracles import raw_ridge

from .helpers import attempts, checkpoints, ckpt_n_used, oracle_of
from .oracle import ORACLES

X1, Y1, W1 = np.array([[1.0, 0], [0, 1]]), np.array([1.0, 2]), np.array([1.0, 2])
X2, Y2, W2 = np.array([[1.0, 1], [2, 1]]), np.array([3.0, 4]), np.array([1.0, 1])
S_HAND = np.array([[6, 3, 4, 12], [3, 4, 4, 11], [4, 4, 5, 12], [12, 11, 12, 34]], dtype=float)


def _c(key, day, x, y, w, spec="hand"):
    j, n, _ = daily_gram(x, y, w)
    return Contribution(key, day, spec, n, j)


@pytest.mark.acceptance("R01")
def test_r01_two_day_hand_calculation(ridge_evidence):
    c1, c2 = _c("d1", "2020-01-01", X1, Y1, W1), _c("d2", "2020-01-02", X2, Y2, W2)
    p1, p2 = split(c1.j), split(c2.j)
    close = lambda a, b: np.allclose(a, b, atol=1e-12, rtol=0)     # sqrt(w)^2 rounds in the last bit
    assert close(p1["G"], [[1, 0], [0, 2]]) and close(p1["h"], [1, 4])
    assert close([p1["r"], p1["s"]], [9, 3])
    assert close(p2["G"], [[5, 3], [3, 2]]) and close(p2["h"], [11, 7])
    assert close([p2["r"], p2["s"]], [25, 2])
    state = WindowState(2)
    delta = state.update([c1, c2])
    assert delta == {"enter": ["d1", "d2"], "leave": []}
    s = canonical_reduce([c2, c1], 2)
    assert close(state.s, S_HAND) and close(s, S_HAND)
    beta, report = solve_ridge(s, 1.0)
    assert np.allclose(beta, [27 / 26, 41 / 26], atol=1e-14, rtol=0)
    assert c1.n_used + c2.n_used == 4 and close(split(s)["s"], 5)          # n_used is not the weight sum
    assert predict(np.array([[2.0, -1.0]]), beta)[0] == pytest.approx(0.5, abs=1e-14)
    delta = state.update([c2])                                          # rolling L=1: J1 leaves
    assert delta == {"enter": [], "leave": ["d1"]} and close(state.s, c2.j)
    beta_roll, _ = solve_ridge(state.s, 1.0)
    assert np.allclose(beta_roll, [4 / 3, 1.0], atol=1e-14, rtol=0)
    ref = ORACLES.raw_ridge(np.vstack([X1, X2]), np.r_[Y1, Y2], np.r_[W1, W2], 1.0)[0]
    assert np.allclose(beta, ref, atol=1e-12)
    ridge_evidence("r01_hand.json", {"S": S_HAND.tolist(), "beta_expanding": beta.tolist(),
                                     "beta_rolling": beta_roll.tolist(), "predict": 0.5, "n_used": 4,
                                     "weight_sum": 5.0, "solve": report})


@pytest.mark.acceptance("R13")
def test_r13_eligibility_and_numerics(full_run, ridge_evidence):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 3))
    y = x @ [0.5, -1.0, 2.0] + rng.normal(0, 0.1, 40)
    w = np.exp(rng.normal(0, 0.5, 40))
    w[:5] = 0.0
    x[5, 1] = np.nan
    j, n, mask = daily_gram(x, y, w)
    assert n == 34 and not mask[:6].any()                               # zero weight and NaN rows out
    ref, n_ref = ORACLES.raw_daily_statistic(x, y, w)
    assert n_ref == n and np.allclose(j, ref, atol=1e-8, rtol=1e-10)
    for bad in ("neg", "inf_w", "inf_x"):
        xx, ww = x.copy(), w.copy()
        if bad == "neg":
            ww[7] = -1.0
        elif bad == "inf_w":
            ww[7] = np.inf
        else:
            xx[7, 0] = np.inf
        with pytest.raises(Refusal):
            daily_gram(xx, y, ww)
    empty_j, empty_n, _ = daily_gram(np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    assert empty_n == 0 and not empty_j.any()
    collinear = np.column_stack([x[:, 0], x[:, 0], np.ones(40)])       # duplicate and constant columns
    jc, _, _ = daily_gram(collinear, y, w)
    for lam in (0.1, 1.0, 10.0):
        beta, rep = solve_ridge(jc, lam)
        ref_beta = ORACLES.raw_ridge(collinear, y, w, lam)[0]
        assert np.allclose(beta, ref_beta, atol=1e-9, rtol=1e-9) and rep["relative_residual"] <= 1e-10
    with pytest.raises(Refusal):
        solve_ridge(jc, 0.0)
    # invalid fixture: negative weight is an error that blocks every expanding fit containing that day
    lab = full_run("invalid")
    exp = attempts(lab, "expanding_lam1")
    assert exp and all(a["status"] == "BLOCKED" for a in exp)
    assert all(any("invalid_input" in r for r in a["reasons"]) or "history" in str(a["reasons"]) for a in exp)
    alpha = lab.engine().store
    l2 = [r for r in alpha.receipts() if r.output_group == "l2_expanding_lam1"]
    assert {r.status for r in l2} == {Status.UNAVAILABLE}
    neg_day = lab.calendar.sessions[1].isoformat()
    roll = checkpoints(lab, "rolling_lam1")
    for ck in roll:                                                     # rolling recovers once day 1 left
        assert ck.diagnostics["window_start"] > neg_day
    # empty committed snapshot (timing day 7): used with n_used 0, not dropped and not faked
    timing = full_run("timing")
    o = oracle_of(timing)
    empty_day = timing.calendar.sessions[7].isoformat()
    rows = [ckpt_n_used(timing, ck)[empty_day] for ck in checkpoints(timing, "expanding_lam1")
            if empty_day in ckpt_n_used(timing, ck)]
    if rows:
        assert set(rows) == {0}
    ridge_evidence("r13_numerics.json", {"zero_weight_and_nan_rows_excluded": 6, "n_used": n,
                                         "invalid_expanding_attempts": len(exp),
                                         "invalid_rolling_fits": len(roll), "empty_day_rows": rows,
                                         "oracle_features_empty_day": o.features_at(8).height})


@pytest.mark.acceptance("R10", variant="kernel")
def test_r10_spec_mixing_refused():
    a = _c("d1", "2020-01-01", X1, Y1, W1, spec="spec_a")
    b = _c("d2", "2020-01-02", X2, Y2, W2, spec="spec_b")
    with pytest.raises(Refusal):
        canonical_reduce([a, b], 2)
    state = WindowState(2)
    state.update([a])
    with pytest.raises(Refusal):
        state.update([b])
    s = canonical_reduce([a], 2)
    betas = {lam: solve_ridge(s, lam)[0] for lam in (0.1, 1.0, 10.0)}   # one J, three lambdas
    for lam, beta in betas.items():
        g, h = split(s)["G"], split(s)["h"]
        assert np.allclose((g + lam * np.eye(2)) @ beta, h, atol=1e-12)


def test_close_lambdas_have_distinct_series():
    assert SeriesSpec("rolling", 1.).name != SeriesSpec("rolling", 1.0000001).name


def test_zero_residual_cannot_certify_ill_conditioned_gram():
    x, y, w = np.array([[1e5, 1e5]]), np.array([1e5]), np.ones(1)
    np.testing.assert_allclose(raw_ridge(x, y, w, 1.)[0], [0.5, 0.5], atol=1e-9, rtol=0)
    with pytest.raises(Refusal, match=Reason.INVALID_INPUT.value):
        solve_ridge(daily_gram(x, y, w)[0], 1.)
