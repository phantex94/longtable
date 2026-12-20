"""Barra modes and numerical guards against an independent raw weighted least-squares solve."""
from dataclasses import replace

import numpy as np
import pytest
from loguru import logger

from quant_engine.operators.barra import FactorCache, Policy, prepare_basis, residualize
from quant_engine.operators.barra.operator import reference_path


@pytest.fixture
def sample():
    i = np.arange(13)
    x = np.column_stack((np.ones(i.size), i - 5.0))
    w = 0.5 + i / 10
    y = np.column_stack((np.sin(i), np.cos(i), i ** 2))
    y[1, [0, 2]] = np.nan
    y[2, 1] = np.nan
    y[3, 1] = -0.0
    return x, w, y, prepare_basis(i, x, w, "sample", Policy())


def oracle(x, w, y):
    s = np.sqrt(w)
    beta = np.linalg.lstsq(s[:, None] * x, s * y, rcond=None)[0]
    return y - x @ beta


@pytest.mark.parametrize("path", ["B0", "B1", "B2", "B3"])
@pytest.mark.parametrize("bundle", ["per_column", "common_intersection"])
@pytest.mark.parametrize("mode,zero", [("finite", "preserve_zero"), ("nonzero", "preserve_zero"), ("nonzero", "nan")])
def test_masks_match_weighted_least_squares(sample, path, bundle, mode, zero):
    x, w, y, basis = sample
    policy = Policy(decomp_mode=mode, zero_output=zero, bundle_mask=bundle)
    result = reference_path(x, w, y, policy) if path == "B0" else residualize(basis, y, path=path, policy=policy)
    masks = np.isfinite(y) if mode == "finite" else (y > 0) | (y < 0)
    if bundle == "common_intersection":
        masks = np.tile(masks.all(axis=1)[:, None], (1, y.shape[1]))
        if path != "B0":
            assert result.counts["factorizations"] == result.counts["mask_groups"] == 1
    elif path in ("B2", "B3"):
        assert result.counts["factorizations"] == result.counts["mask_groups"] == 2
    expected = np.full_like(y, np.nan)
    for j, rows in enumerate(masks.T):
        expected[rows, j] = oracle(x[rows], w[rows], y[rows, j])
        assert result.columns[j].n_valid == rows.sum()
        assert result.columns[j].n_excluded == (~rows).sum()
    if mode == "nonzero" and zero == "preserve_zero":
        expected[y == 0] = 0.0
    assert result.counts["excluded"] == (~masks).sum()
    np.testing.assert_allclose(result.residual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mask_back", [True, False])
def test_padding_reuses_whole_basis_and_only_then_masks_back(sample, mask_back):
    x, w, y, basis = sample
    policy = Policy(decomp_mode="padding", mask_back_padded=mask_back)
    result = residualize(basis, y, path="B3", policy=policy)
    assert result.counts["factorizations"] == 0 and result.counts["mask_groups"] == 1
    assert result.counts["padded"] == 3 and result.counts["excluded"] == 0
    assert all(c.n_padded == 1 and c.n_valid == x.shape[0] for c in result.columns)
    expected = np.column_stack([oracle(x, w, np.nan_to_num(col)) for col in y.T])
    if mask_back:
        expected[np.isnan(y)] = np.nan
    else:
        assert np.all(result.residual[np.isnan(y)] != 0)
        np.testing.assert_allclose(x.T @ (w[:, None] * result.residual), 0, atol=1e-11)
    np.testing.assert_allclose(result.residual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(reference_path(x, w, y, policy).residual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["finite", "nonzero", "padding"])
def test_collinear_columns_clamped_in_mixed_bundle(sample, mode):
    x, w, y, basis = sample
    signal = x @ [20, 1]
    block = np.column_stack((x[:, 0], signal, signal + 1e-10 * y[:, 0], y[:, 1]))
    block[1, 2] = signal[1]
    warnings = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        result = residualize(basis, block, path="B3", policy=Policy(decomp_mode=mode, collinear_tol=1e-10))
    finally:
        logger.remove(sink)
    assert all(c.route == "COLLINEAR_ZERO" and c.r2_explained == 1.0 for c in result.columns[:3])
    assert sum("COLLINEAR_ZERO" in message for message in warnings) == 3
    assert result.counts["collinear_zero"] == 3
    np.testing.assert_array_equal(result.residual[:, :3], 0.0)
    assert np.nanmax(np.abs(result.residual[:, 3])) > 0
    assert np.linalg.norm(oracle(x, w, block[:, 2])) < 1e-10 * np.linalg.norm(signal)


@pytest.mark.parametrize("mode", ["finite", "nonzero"])
def test_no_degrees_of_freedom_is_distinct_from_empty(sample, mode):
    x, w, y, basis = sample
    y[:] = np.nan if mode == "finite" else 0.0
    y[0, 1:] = 1.0
    y[1, 2] = 2.0
    result = residualize(basis, y, path="B3", policy=Policy(decomp_mode=mode))
    assert [c.route for c in result.columns] == ["EMPTY", "UNDERDETERMINED", "UNDERDETERMINED"]
    assert [c.n_valid for c in result.columns] == [0, 1, basis.rank]
    assert np.isnan(result.residual[:, 1:]).all()
    assert result.counts["factorizations"] == 0
    for j in (1, 2):
        np.testing.assert_allclose(oracle(x[:j], w[:j], y[:j, j]), 0, atol=1e-13)


@pytest.mark.parametrize("path", ["B1", "B2", "B3"])
def test_scales_each_column_before_weighting_and_certifying(sample, path):
    x, w, y, basis = sample
    scale = np.array([1e-200, 1e-15, 1.0, 1e15, 1e200])
    signal = np.nan_to_num(y[:, 1])
    block = signal[:, None] * scale
    with np.errstate(over="raise", under="raise", invalid="raise"):
        result = residualize(basis, block, path=path, policy=Policy())
    expected = oracle(x, w, signal)
    for col in (result.residual / scale).T:
        np.testing.assert_allclose(col, expected, atol=1e-13, rtol=0)


def test_common_mask_excludes_outliers_before_scales_are_computed(sample):
    x, w, y, basis = sample
    y = np.nan_to_num(y[:, :2]) * 1e-200
    y[0] = (1e200, np.nan)
    result = residualize(basis, y, path="B3", policy=Policy(bundle_mask="common_intersection"))
    assert np.isnan(result.residual[0]).all()
    expected = oracle(x[1:], w[1:], y[1:, 0] / 1e-200)
    np.testing.assert_allclose(result.residual[1:, 0] / 1e-200, expected, atol=1e-13, rtol=0)


def test_solve_policy_is_part_of_cache_key_even_when_masks_match(sample):
    _, _, y, basis = sample
    block = np.nan_to_num(y[:, [1]]) + 2
    default = Policy()
    policies = [default, replace(default, decomp_mode="nonzero"), replace(default, zero_output="nan"),
                replace(default, bundle_mask="common_intersection"), replace(default, mask_back_padded=True),
                replace(default, collinear_tol=1e-10)]
    cache = FactorCache()
    for policy in policies:
        result = residualize(basis, block, path="B3", policy=policy, cache=cache)
        assert result.counts["factorizations"] == 1 and result.counts["factor_cache_hits"] == 0
