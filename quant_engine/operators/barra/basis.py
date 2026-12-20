"""Daily weighted Barra basis on the legal risk axis: Q, sqrt(w), actual G0, rank audit.

Rank contract: sigma_j > rcond * sigma_max (strict). Ratios that float64 cannot
settle go to an 80-digit mpmath SVD within the MVP size cap, else quarantine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mpmath
import numpy as np

from ...records import Reason, Refusal

EPS = np.finfo(np.float64).eps
RCOND = 1e-12
AMBIGUITY_FACTOR = 100.0   # ratios in [rcond / factor, WEAK_RATIO) are not settled by float64
WEAK_RATIO = 1e-4          # a kept direction weaker than this loses float64 subspace accuracy
MP_DPS = 80
MP_MAX_SIZE = 13_000       # legacy contract MVP cap on A.size for the high-precision route
MP_MAX_COLS = 16


@dataclass(frozen=True)
class Policy:
    """Frozen numerical policy; its label is part of every cache key and output version."""
    rcond: float = RCOND
    weighted_budget: float = 1e-8
    raw_budget: float = 1e-8
    certificate_safety: float = 0.1     # a fast route publishes only below safety * budget
    gram_ratio_floor: float = 1e-8      # Gram route needs lambda_min >= floor * lambda_max
    mp_max_size: int = MP_MAX_SIZE
    mp_max_cols: int = MP_MAX_COLS
    dense_coverage: float = 0.5          # B3: mask groups at or above this coverage use dense GEMM
    decomp_mode: Literal["finite", "nonzero", "padding"] = "finite"
    bundle_mask: Literal["per_column", "common_intersection"] = "per_column"
    zero_output: Literal["preserve_zero", "nan"] = "preserve_zero"
    mask_back_padded: bool = False
    collinear_tol: float = 1e-12

    def __post_init__(self) -> None:
        if self.decomp_mode not in ("finite", "nonzero", "padding"):
            raise ValueError("decomp_mode must be finite, nonzero or padding")
        if self.bundle_mask not in ("per_column", "common_intersection"):
            raise ValueError("bundle_mask must be per_column or common_intersection")
        if self.zero_output not in ("preserve_zero", "nan"):
            raise ValueError("zero_output must be preserve_zero or nan")
        if not isinstance(self.mask_back_padded, bool):
            raise ValueError("mask_back_padded must be boolean")
        if not 0 <= self.collinear_tol < 1:
            raise ValueError("collinear_tol must be in [0, 1)")

    @property
    def solver_label(self) -> str:
        return (f"rcond={self.rcond!r},wb={self.weighted_budget!r},rb={self.raw_budget!r},"
                f"safety={self.certificate_safety!r},gram_floor={self.gram_ratio_floor!r},"
                f"mp={self.mp_max_size}x{self.mp_max_cols},dense={self.dense_coverage!r},dtype=float64")

    @property
    def label(self) -> str:
        return (f"{self.solver_label},decomp_mode={self.decomp_mode},bundle_mask={self.bundle_mask},"
                f"zero_output={self.zero_output},"
                f"mask_back_padded={self.mask_back_padded},collinear_tol={self.collinear_tol!r}")


@dataclass(frozen=True)
class LegacyPolicy(Policy):
    """Replay the original unscaled, finite-only L1 operator and its route schema."""

    def __post_init__(self):
        super().__post_init__()
        if (self.decomp_mode != "finite" or self.bundle_mask != "per_column" or self.mask_back_padded
                or self.zero_output != "preserve_zero" or self.collinear_tol != Policy.collinear_tol):
            raise ValueError("legacy replay requires the original finite-only contract")

    @property
    def label(self) -> str:
        return self.solver_label


@dataclass(frozen=True)
class Basis:
    """One day's prepared basis; every cached factor is bound to `identity`."""
    identity: str
    axis_ids: np.ndarray      # int64 [N] legal risk axis, sorted
    q: np.ndarray             # float64 [N, r], left singular vectors of sqrt(w) X
    sqrt_w: np.ndarray        # float64 [N]
    g0: np.ndarray            # float64 [r, r], actual Q^T Q (not assumed identity)
    rank: int
    route: str                # SVD | HIGH_PRECISION | EXACT_ZERO | EMPTY_AXIS
    ortho_defect: float       # max |G0 - I|
    sigma_ratio: tuple[float, ...]
    weighted_x: np.ndarray | None = None          # float64 [N, p], raw sqrt(w) X for exposure audit
    weighted_x_row_norm: np.ndarray | None = None # float64 [N], row L2 norms of weighted_x


def rank_verdict(sigma: np.ndarray, rcond: float) -> tuple[int, bool]:
    """(rank, settled) under sigma_j > rcond * sigma_0; unsettled ratios need high precision."""
    if sigma.size == 0 or sigma[0] == 0.0:
        return 0, True
    ratio = sigma / sigma[0]
    rank = int(np.sum(ratio > rcond))
    unsettled = (ratio >= rcond / AMBIGUITY_FACTOR) & (ratio < WEAK_RATIO)
    return rank, not bool(unsettled.any())


def mp_left_basis(a: np.ndarray, rcond: float) -> tuple[np.ndarray, int, list[float]]:
    """80-digit SVD of the stored float64 matrix: (U_k rounded to float64, rank, ratios)."""
    with mpmath.workdps(MP_DPS):
        m = mpmath.matrix(a.tolist())
        u, s, _ = mpmath.svd_r(m, full_matrices=False, compute_uv=True)
        sig = [s[i] for i in range(min(a.shape))]
        if not sig or sig[0] == 0:
            return np.zeros((a.shape[0], 0)), 0, [0.0] * len(sig)
        ratios = [x / sig[0] for x in sig]
        if any(abs(r - rcond) < mpmath.mpf(10) ** (-60) for r in ratios):
            raise Refusal(Reason.INVALID_INPUT, {"numeric": "rank_tie_at_threshold"})
        rank = sum(1 for r in ratios if r > rcond)
        uk = np.array([[float(u[i, j]) for j in range(rank)] for i in range(a.shape[0])], dtype=np.float64)
        return uk.reshape(a.shape[0], rank), rank, [float(r) for r in ratios]


def legal_axis(exposure: np.ndarray, weight: np.ndarray, present: np.ndarray,
               weight_present: np.ndarray | None = None) -> np.ndarray:
    """bool [N]: row in exposure and weight, all exposures finite, weight > 0; negative visible weight refused."""
    w = np.asarray(weight, dtype=np.float64)
    w_present = np.ones(w.shape, dtype=bool) if weight_present is None else np.asarray(weight_present, dtype=bool)
    if np.isinf(w[w_present]).any():
        raise Refusal(Reason.INVALID_INPUT, {"barra": "inf_weight", "rows": int(np.isinf(w[w_present]).sum())})
    w_visible = w_present & np.isfinite(w)
    if (w[w_visible] < 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"barra": "negative_weight", "rows": int((w[w_visible] < 0).sum())})
    known = np.asarray(present, dtype=bool) & np.isfinite(w)
    return known & np.isfinite(exposure).all(axis=1) & (np.nan_to_num(w, nan=0.0) > 0)


def prepare_basis(axis_ids: np.ndarray, x: np.ndarray, w: np.ndarray, identity: str,
                  policy: Policy) -> Basis:
    """Weighted thin SVD of sqrt(w) X on the legal axis; rank audited, G0 computed."""
    n, p = x.shape
    sqrt_w = np.sqrt(w)
    if n == 0:
        empty_a = np.zeros((0, p))
        return Basis(identity, axis_ids, np.zeros((0, 0)), sqrt_w, np.zeros((0, 0)), 0, "EMPTY_AXIS", 0.0, (),
                     empty_a, np.zeros(0))
    a = np.ascontiguousarray(sqrt_w[:, None] * x)
    row_norm = np.linalg.norm(a, axis=1)
    if not a.any():
        return Basis(identity, axis_ids, np.zeros((n, 0)), sqrt_w, np.zeros((0, 0)), 0, "EXACT_ZERO", 0.0, (),
                     a, row_norm)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    rank, settled = rank_verdict(s, policy.rcond)
    route = "SVD"
    ratios = tuple(float(v) for v in s / s[0])
    if settled:
        q = np.ascontiguousarray(u[:, :rank])
    elif a.size <= policy.mp_max_size and p <= policy.mp_max_cols:
        q, rank, mp_ratios = mp_left_basis(a, policy.rcond)
        route, ratios = "HIGH_PRECISION", tuple(mp_ratios)
    else:
        raise Refusal(Reason.INVALID_INPUT, {"numeric": "basis_rank_unsettled", "sigma_ratio": list(ratios),
                                             "size": int(a.size), "mp_cap": [policy.mp_max_size, policy.mp_max_cols]})
    g0 = q.T @ q
    defect = float(np.abs(g0 - np.eye(rank)).max()) if rank else 0.0
    return Basis(identity, axis_ids, q, sqrt_w, g0, rank, route, defect, ratios, a, row_norm)
