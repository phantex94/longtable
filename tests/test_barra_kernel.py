"""B-tests on hand-built matrices: masked projection, routes, certificates, caches (profile independent)."""
from __future__ import annotations

import mpmath
import numpy as np
import pytest

from quant_engine.operators.barra import FactorCache, NoCache, Policy, prepare_basis, residualize
from reference.oracles import basis_wls_residual, raw_wls_residual

from .barra_helpers import BUDGET

POLICY = Policy()


def basis_of(x, w, identity="hand"):
    return prepare_basis(np.arange(x.shape[0]), x, w, identity, POLICY)


def synthetic(n, p, m, coverage, groups, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    x[:, 0] = 1.0
    w = np.exp(rng.normal(0, .6, n))
    y = x @ rng.normal(size=(p, m)) + rng.normal(0, .3, (n, m))
    masks = [rng.random(n) < coverage for _ in range(groups)]
    for j in range(m):
        y[~masks[j % groups], j] = np.nan
    return x, w, y


def check_against_references(basis, x, w, y, e):
    """Every published column within budget of the stored-Q_I SVD and of the raw SX_I WLS."""
    worst = 0.0
    for j in range(y.shape[1]):
        ref_q = basis_wls_residual(basis.q, basis.sqrt_w, y[:, j])
        ref_raw = raw_wls_residual(x, w, y[:, j])
        valid = np.isfinite(y[:, j])
        assert np.array_equal(np.isfinite(e[:, j]), valid)
        s = basis.sqrt_w[valid]
        for ref in (ref_q, ref_raw):
            wdiff = np.linalg.norm(s * (e[valid, j] - ref.residual[valid])) / max(np.linalg.norm(s * y[valid, j]), 1e-30)
            rdiff = np.linalg.norm(e[valid, j] - ref.residual[valid]) / max(np.linalg.norm(y[valid, j]), 1e-30)
            worst = max(worst, wdiff, rdiff)
    assert worst <= BUDGET, worst
    return worst


@pytest.mark.acceptance("B03", variant="hand_counterexample")
@pytest.mark.parametrize("path", ["B1", "B2", "B3"])
def test_hand_counterexample_q_i_is_not_orthonormal(path):
    """Q=(1,1,1)/sqrt3, first two valid, y=(1,3), w=1: naive Q_I Q_I^T gives (-1/3,5/3); correct (-1,1)."""
    basis = basis_of(np.ones((3, 1)), np.ones(3))
    y = np.array([[1.0], [3.0], [np.nan]])
    res = residualize(basis, y, path=path, policy=POLICY, cache=FactorCache())
    np.testing.assert_allclose(res.residual[:2, 0], [-1.0, 1.0], rtol=0, atol=1e-14)
    assert np.isnan(res.residual[2, 0])
    q = basis.q
    naive = y[:2, 0] - q[:2] @ (q[:2].T @ y[:2, 0])
    np.testing.assert_allclose(naive, [-1 / 3, 5 / 3], atol=1e-14)


@pytest.mark.acceptance("B01", variant="kernel")
@pytest.mark.parametrize("path", ["B1", "B2", "B3"])
def test_complete_mask_matches_references(path):
    x, w, y = synthetic(300, 6, 5, 1.0, 1)
    basis = basis_of(x, w)
    assert basis.ortho_defect < 1e-13
    res = residualize(basis, y, path=path, policy=POLICY, cache=FactorCache())
    assert {c.route for c in res.columns} == {"DIRECT"}
    check_against_references(basis, x, w, y, res.residual)


@pytest.mark.acceptance("B02", variant="kernel")
def test_same_mask_shares_one_factor_and_equals_single_solves():
    x, w, y = synthetic(200, 5, 6, .9, 2)
    basis = basis_of(x, w)
    for path in ("B2", "B3"):
        res = residualize(basis, y, path=path, policy=POLICY, cache=FactorCache())
        assert res.counts["mask_groups"] == 2 and res.counts["factorizations"] == 2
        single = np.column_stack([residualize(basis, y[:, [j]], path=path, policy=POLICY).residual[:, 0]
                                  for j in range(6)])
        np.testing.assert_allclose(res.residual, single, rtol=0, atol=1e-13)
    assert residualize(basis, y, path="B1", policy=POLICY).counts["factorizations"] == 6


@pytest.mark.acceptance("B04", variant="kernel")
def test_dense_95_complement_agrees_with_direct():
    x, w, y = synthetic(400, 8, 12, .95, 3)
    basis = basis_of(x, w)
    dense = residualize(basis, y, path="B3", policy=POLICY, cache=FactorCache())
    direct = residualize(basis, y, path="B2", policy=POLICY, cache=FactorCache())
    assert {c.route for c in dense.columns} == {"COMPLEMENT"}
    assert {c.route for c in direct.columns} == {"DIRECT"}
    assert max(c.cert_weighted for c in dense.columns) <= POLICY.certificate_safety * BUDGET
    ok = np.isfinite(y)
    assert np.abs(dense.residual[ok] - direct.residual[ok]).max() <= 1e-12 * np.abs(y[ok]).max()
    check_against_references(basis, x, w, y, dense.residual)


@pytest.mark.acceptance("B05", variant="kernel")
def test_sparse_10_uses_compact_path():
    x, w, y = synthetic(2000, 5, 8, .1, 4)
    basis = basis_of(x, w)
    res = residualize(basis, y, path="B3", policy=POLICY, cache=FactorCache())
    assert res.counts["complement"] == 0 and res.counts["direct"] == 8   # gathered Q_I, no dense GEMM
    check_against_references(basis, x, w, y, res.residual)


@pytest.mark.acceptance("B06", variant="leverage_complement_refused")
def test_missing_high_leverage_row_refuses_complement_gram():
    x, w, y = synthetic(300, 4, 4, 1.0, 1)
    x[:, -1] = 0.0
    x[0, -1] = 1e4
    y[0, :] = np.nan                                       # every alpha misses the leverage row
    basis = basis_of(x, w)
    assert basis.rank == 4
    res = residualize(basis, y, path="B3", policy=POLICY, cache=FactorCache())
    assert {c.route for c in res.columns} == {"SVD"} and {c.rank for c in res.columns} == {3}
    for c in res.columns:
        assert "ineligible" in c.note
    check_against_references(basis, x, w, y, res.residual)


def _mp_projection_rank(a, rcond=1e-12):
    with mpmath.workdps(100):
        s = mpmath.svd_r(mpmath.matrix(a.tolist()), compute_uv=False)
        return sum(1 for v in s if v > rcond * s[0])


@pytest.mark.acceptance("B06", variant="rotated_weak_direction")
@pytest.mark.parametrize("ratio,expect_rank", [(1e-8, 3), (5e-13, 2), (1e-15, 2)])
def test_rotated_weak_direction_is_adjudicated(ratio, expect_rank):
    """Q_I with a rotated weak direction: float SVD only when settled, else 80 digits; rank vs independent mp."""
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.normal(size=(12, 3)))
    v, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a = u @ np.diag([1.0, 0.5, ratio]) @ v.T
    basis = basis_of(a, np.ones(12))
    assert basis.rank == expect_rank == _mp_projection_rank(a)
    if ratio != 1e-15:
        assert basis.route == "HIGH_PRECISION"
    tight = Policy(mp_max_size=10)
    if basis.route == "HIGH_PRECISION":
        from quant_engine.api import Refusal
        with pytest.raises(Refusal) as err:
            prepare_basis(np.arange(12), a, np.ones(12), "hand", tight)
        assert err.value.evidence["numeric"] == "basis_rank_unsettled"


@pytest.mark.acceptance("B06", variant="masked_weak_direction")
def test_masked_weak_direction_goes_high_precision_or_quarantine():
    """Masking leaves a Q_I direction with sigma ratio ~1e-7: never a Gram route."""
    rng = np.random.default_rng(5)
    n = 14
    x = rng.normal(size=(n, 3))
    x[:, 2] = 0.0
    x[0, 2], x[1, 2] = 1.0, 1e-7          # row 0 masked out: the third direction survives only weakly
    y = rng.normal(size=(n, 2))
    y[0, :] = np.nan
    basis = basis_of(x, np.ones(n))
    res = residualize(basis, y, path="B3", policy=POLICY, cache=FactorCache())
    assert {c.route for c in res.columns} == {"HIGH_PRECISION"}
    check_against_references(basis, x, np.ones(n), y, res.residual)
    capped = residualize(basis, y, path="B3", policy=Policy(mp_max_size=10), cache=FactorCache())
    assert {c.route for c in capped.columns} == {"QUARANTINE"}
    assert np.isnan(capped.residual).all()


@pytest.mark.acceptance("B07", variant="kernel")
def test_small_empty_and_exact_zero_statuses():
    x, w, y = synthetic(50, 5, 3, 1.0, 1)
    y[3:, 0] = np.nan                    # n_I = 3 < r = 5
    y[:, 1] = np.nan                     # empty mask
    basis = basis_of(x, w)
    res = residualize(basis, y, path="B3", policy=POLICY, cache=FactorCache())
    c0, c1, c2 = res.columns
    assert c0.route == "SVD" and c0.rank == 3 and c0.n_valid == 3
    np.testing.assert_allclose(res.residual[:3, 0], 0.0, atol=1e-12)
    assert c1.route == "EMPTY" and np.isnan(res.residual[:, 1]).all()
    assert c2.route == "DIRECT"
    zero = basis_of(np.zeros((50, 5)), w)
    assert zero.route == "EXACT_ZERO" and zero.rank == 0
    res0 = residualize(zero, y, path="B3", policy=POLICY)
    assert {c.route for c in res0.columns} == {"EXACT_ZERO", "EMPTY"}
    ok = np.isfinite(y)
    assert np.array_equal(res0.residual[ok], y[ok])


@pytest.mark.acceptance("B10", variant="kernel")
def test_factor_cache_on_off_and_identity_miss():
    x, w, y = synthetic(300, 6, 8, .9, 2)
    basis = basis_of(x, w, "day1")
    cache = FactorCache()
    a = residualize(basis, y, path="B3", policy=POLICY, cache=cache)
    b = residualize(basis, y, path="B3", policy=POLICY, cache=cache)
    off = residualize(basis, y, path="B3", policy=POLICY, cache=NoCache())
    assert a.counts["factorizations"] == 2 and b.counts["factorizations"] == 0 and b.counts["factor_cache_hits"] == 2
    assert np.array_equal(a.residual, b.residual, equal_nan=True)
    assert np.array_equal(a.residual, off.residual, equal_nan=True)
    other = basis_of(x, w * 1.5, "day1-weight-r1")
    c = residualize(other, y, path="B3", policy=POLICY, cache=cache)
    assert c.counts["factorizations"] == 2 and c.counts["factor_cache_hits"] == 0


@pytest.mark.acceptance("B10", variant="policy_label_exact")
def test_policy_label_separates_close_floats():
    a, b = Policy(gram_ratio_floor=1e-8), Policy(gram_ratio_floor=1.0000004e-8)
    assert a != b and a.label != b.label
    assert Policy().label == Policy().label
