"""Ridge numerics: daily augmented Gram J_t, window deltas, canonical reduction, checked solve.

J_t = Z^T W Z with Z = [X, 1, y] on common valid rows; sum-loss, no intercept,
lambda added once at solve time. Pure NumPy/SciPy, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ...records import Reason, Refusal

GRAM_ATOL, GRAM_RTOL = 1e-8, 1e-10
SOLVE_RESIDUAL_MAX = 1e-10
SOLVE_FORWARD_ERROR_MAX = 1e-9


@dataclass(frozen=True)
class Contribution:
    """Immutable daily statistic of one sample_data_day under one feature spec."""
    key: str                # readable identity: day + label/weight revisions
    day: str                # sample_data_day (ISO)
    spec: str               # feature spec id (feature order, label/weight datasets, mask policy)
    n_used: int
    j: np.ndarray           # float64 [K+2, K+2]


def daily_gram(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """J_t, n_used and the common valid-row mask; inf or negative weight is refused."""
    x, y, w = (np.asarray(a, dtype=np.float64) for a in (x, y, w))
    if x.ndim != 2 or y.shape != (x.shape[0],) or w.shape != y.shape:
        raise Refusal(Reason.INVALID_INPUT, {"shape": [list(x.shape), list(y.shape), list(w.shape)]})
    for name, arr in (("x", x), ("y", y), ("w", w)):
        if np.isinf(arr).any():
            raise Refusal(Reason.INVALID_INPUT, {"inf_values": name, "count": int(np.isinf(arr).sum())})
    if (w < 0).any():
        raise Refusal(Reason.INVALID_INPUT, {"negative_weight_rows": int((w < 0).sum())})
    mask = np.isfinite(x).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    z = np.column_stack([x[mask], np.ones(int(mask.sum())), y[mask]])
    z *= np.sqrt(w[mask])[:, None]
    j = z.T @ z
    j = np.triu(j) + np.triu(j, 1).T          # exact symmetry
    return j, int(mask.sum()), mask


def split(j: np.ndarray) -> dict[str, np.ndarray | float]:
    """Named blocks of an augmented Gram: G, h, p, weight_sum s, q, label_square r."""
    k = j.shape[0] - 2
    return {"G": j[:k, :k], "h": j[:k, k + 1], "p": j[:k, k], "s": float(j[k, k]),
            "q": float(j[k, k + 1]), "r": float(j[k + 1, k + 1])}


def _same_spec(items: list[Contribution]) -> str:
    specs = {c.spec for c in items}
    if len(specs) > 1:
        raise Refusal(Reason.INVALID_INPUT, {"mixed_feature_specs": sorted(specs)})
    return specs.pop() if specs else ""


def fold(items: list[Contribution], k: int) -> np.ndarray:
    """Left fold in the given order (the only summation primitive)."""
    total = np.zeros((k + 2, k + 2))
    for c in items:
        if c.j.shape != total.shape:
            raise Refusal(Reason.INVALID_INPUT, {"contribution": c.key, "shape": list(c.j.shape)})
        total = total + c.j
    return total


def canonical_reduce(items: list[Contribution], k: int, *, packs: dict | None = None) -> np.ndarray:
    """Fixed order: days ascending within a month, months ascending; a pack counts only if its keys match exactly."""
    _same_spec(items)
    months: dict[str, list[Contribution]] = {}
    for c in sorted(items, key=lambda c: (c.day, c.key)):
        months.setdefault(c.day[:7], []).append(c)
    total = np.zeros((k + 2, k + 2))
    for month in sorted(months):
        days = months[month]
        pack = (packs or {}).get(month)
        block = pack[1] if pack is not None and pack[0] == tuple(c.key for c in days) else fold(days, k)
        total = total + block
    return total


@dataclass
class WindowState:
    """Running window sum S over a set of contribution keys (FIFO enter/leave)."""
    k: int
    spec: str = ""
    members: dict[str, Contribution] = field(default_factory=dict)
    s: np.ndarray | None = None

    def update(self, target: list[Contribution]) -> dict:
        """S_new = S_old + sum(enter) - sum(leave), by key-set difference; returns the delta."""
        spec = _same_spec(target)
        if self.members and target and spec != self.spec:
            raise Refusal(Reason.INVALID_INPUT, {"window_spec": self.spec, "incoming_spec": spec})
        new = {c.key: c for c in target}
        enter = sorted(set(new) - set(self.members))
        leave = sorted(set(self.members) - set(new))
        s = np.zeros((self.k + 2, self.k + 2)) if self.s is None else self.s
        for key in enter:
            s = s + new[key].j
        for key in leave:
            s = s - self.members[key].j                 # the same version that entered
        self.members, self.s, self.spec = new, s, spec or self.spec
        return {"enter": enter, "leave": leave}


def gram_close(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, atol=GRAM_ATOL, rtol=GRAM_RTOL))


def solve_ridge(s: np.ndarray, lam: float) -> tuple[np.ndarray, dict]:
    """(G + lambda I) beta = h by Cholesky, with empty-window, symmetry, PD, residual and conditioning checks."""
    if not np.isfinite(lam) or lam <= 0:
        raise Refusal(Reason.INVALID_INPUT, {"lambda": lam})
    parts = split(s)
    if not np.isfinite(parts["s"]) or parts["s"] <= 0.0:
        raise Refusal(Reason.INVALID_INPUT, {"empty_window": True, "weight_sum": parts["s"]})
    g, h = parts["G"], parts["h"]
    k = g.shape[0]
    a = g + lam * np.eye(k)
    if not np.isfinite(a).all() or not np.isfinite(h).all():
        raise Refusal(Reason.INVALID_INPUT, {"nonfinite_system": True})
    asym = float(np.max(np.abs(a - a.T), initial=0.0))
    if asym > 1e-12 * max(1.0, float(np.max(np.abs(a)))):
        raise Refusal(Reason.INVALID_INPUT, {"asymmetry": asym})
    try:
        factor = cho_factor(a, lower=True, check_finite=True)
        beta = cho_solve(factor, h)
        cond = float(np.linalg.cond(a))
    except np.linalg.LinAlgError as exc:
        raise Refusal(Reason.INVALID_INPUT, {"cholesky": str(exc)}) from exc
    residual = float(np.linalg.norm(a @ beta - h) / max(np.linalg.norm(h), 1.0))
    if not np.isfinite(beta).all() or not np.isfinite(residual) or residual > SOLVE_RESIDUAL_MAX:
        raise Refusal(Reason.INVALID_INPUT, {"solve_relative_residual": residual})
    fwd_err = cond * max(residual, float(np.finfo(np.float64).eps))
    if not np.isfinite(cond) or fwd_err > SOLVE_FORWARD_ERROR_MAX:
        raise Refusal(Reason.INVALID_INPUT, {
            "ill_conditioned_normal_equations": True,
            "condition": cond,
            "forward_error_bound": fwd_err,
            "relative_residual": residual,
        })
    return beta, {"relative_residual": residual, "condition": cond, "lambda": lam,
                  "weight_sum": parts["s"], "loss_norm": "sum", "intercept": 0.0}


def predict(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Row-wise X beta; a row with any missing feature stays NaN (never zero-filled)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape[0], np.nan)
    ok = np.isfinite(x).all(axis=1)
    out[ok] = x[ok] @ beta
    return out
