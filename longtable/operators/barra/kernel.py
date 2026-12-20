"""Masked residualization kernels B1 (per column), B2 (mask groups), B3 (dense GEMM).

Every fast result is published only under an a-posteriori forward-error
certificate; otherwise SVD of Q_I, then 80-digit SVD within the cap, then QUARANTINE.
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .basis import EPS, Basis, LegacyPolicy, Policy, mp_left_basis, rank_verdict

logger = logging.getLogger(__name__)

PATHS = ("B1", "B2", "B3")
ROUTES = ("DIRECT", "COMPLEMENT", "SVD", "HIGH_PRECISION", "EMPTY", "EXACT_ZERO",
          "COLLINEAR_ZERO", "UNDERDETERMINED", "QUARANTINE")


@dataclass
class ColumnReport:
    column: int
    group: int
    route: str
    n_valid: int
    rank: int
    cert_weighted: float
    cert_raw: float
    note: str = ""
    raw_exposure: float = 0.0
    n_excluded: int = 0
    n_padded: int = 0
    r2_explained: float | None = None


@dataclass
class KernelResult:
    residual: np.ndarray                  # float64 [N_axis, M]; NaN outside each column's valid set
    columns: list[ColumnReport]
    counts: dict
    stage_ms: dict


@dataclass(frozen=True)
class Factor:
    """Prepared operator of one exact mask; never holds a right-hand side."""
    mode: str                             # gram | svd | mp | zero | quarantine
    rank: int
    vecs: np.ndarray | None = None        # gram: eigenvectors of G_I
    lam: np.ndarray | None = None         # gram: eigenvalues of G_I
    sigma_floor: float = 0.0              # gram: certified lower bound of sigma_min(Q_I)
    uk: np.ndarray | None = None          # svd / mp: kept left singular vectors of Q_I
    angle: float = 0.0                    # svd / mp: subspace error bound
    evidence: dict = field(default_factory=dict)


class FactorCache:
    """LRU of factors keyed by basis identity, rank, mode, exact mask length and bytes, and policy."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max_entries
        self._items: OrderedDict = OrderedDict()
        self.hits = 0
        self.builds = 0

    def get(self, key, build):
        if key in self._items:
            self._items.move_to_end(key)
            self.hits += 1
            return self._items[key]
        value = build()
        self.builds += 1
        self._items[key] = value
        if len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return value


class NoCache(FactorCache):
    """Cache off: every factor is rebuilt (used by B1 and by the cache on/off parity test)."""

    def get(self, key, build):
        self.builds += 1
        return build()


def gram_factor(g: np.ndarray, n_terms: int, policy: Policy) -> Factor | None:
    """Eigen-factor of a Gram matrix if its certified spectrum allows the normal equations."""
    r = g.shape[0]
    lam, vecs = np.linalg.eigh(g)
    lam_max = float(lam[-1])
    delta = (4.0 * np.sqrt(n_terms) + r) * EPS * max(1.0, lam_max)
    floor = float(lam[0]) - delta
    need = max(policy.gram_ratio_floor * lam_max, (policy.rcond ** 2) * float(np.trace(g)))
    if not floor > need:
        return None
    return Factor("gram", r, vecs=vecs, lam=lam, sigma_floor=float(np.sqrt(floor)))


def svd_factor(qi: np.ndarray, policy: Policy) -> Factor:
    """Stable SVD of Q_I (never the Gram pseudo-inverse); unsettled rank goes to 80 digits or quarantine."""
    n, r = qi.shape
    if not qi.any():
        return Factor("zero", 0)
    u, s, _ = np.linalg.svd(qi, full_matrices=False)
    rank, settled = rank_verdict(s, policy.rcond)
    gamma = 4.0 * np.sqrt(n) * EPS
    if settled:
        gap = s[rank - 1] - (s[rank] if rank < s.size else 0.0) if rank else 1.0
        return Factor("svd", rank, uk=np.ascontiguousarray(u[:, :rank]), angle=float(gamma * s[0] / gap))
    if qi.size <= policy.mp_max_size and r <= policy.mp_max_cols:
        uk, rank, ratios = mp_left_basis(qi, policy.rcond)
        return Factor("mp", rank, uk=uk, angle=float(gamma), evidence={"mp_sigma_ratio": ratios})
    return Factor("quarantine", rank, evidence={"numeric": "rank_unsettled", "sigma_ratio": (s / s[0]).tolist(),
                                                "size": int(qi.size)})


def _norms(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a, axis=0)


def apply_gram(qi: np.ndarray, f: Factor, z: np.ndarray, h: np.ndarray | None = None):
    """Residual r = z - Q_I c with G_I c = h, and its certified absolute bound per column."""
    h = qi.T @ z if h is None else h
    c = f.vecs @ ((f.vecs.T @ h) / f.lam[:, None])
    r = z - qi @ c
    gamma = 4.0 * np.sqrt(max(qi.shape[0], 1)) * EPS
    g = qi.T @ r
    bound = (_norms(g) + gamma * _norms(r)) / f.sigma_floor + gamma * (_norms(z) + _norms(c))
    return r, bound


def apply_svd(f: Factor, z: np.ndarray, *, ortho_defect: float | None = None):
    """Residual against the kept left singular subspace and its bound per column."""
    if f.rank == 0:
        return z.copy(), np.full(z.shape[1], EPS) * _norms(z)
    uk = f.uk
    r = z - uk @ (uk.T @ z)
    gamma = 4.0 * np.sqrt(uk.shape[0]) * EPS
    if ortho_defect is None:
        ortho_defect = float(np.abs(uk.T @ uk - np.eye(f.rank)).max())
    defect = ortho_defect * f.rank
    g = uk.T @ r
    bound = (_norms(g) + gamma * _norms(r)) / max(1.0 - defect, 0.5) + (f.angle + gamma) * _norms(z)
    return r, bound


def certified(bound, z, y, s, policy: Policy):
    """(ok mask, weighted cert, raw cert) against safety * budget, denominators per ACCEPTANCE §A."""
    cw = bound / np.maximum(_norms(z), 1e-30)
    craw = (bound / s.min()) / np.maximum(_norms(y), 1e-30)
    ok = (cw <= policy.certificate_safety * policy.weighted_budget) & \
         (craw <= policy.certificate_safety * policy.raw_budget)
    return ok, cw, craw


def _raw_exposure(basis: Basis, rows: np.ndarray, r: np.ndarray, z: np.ndarray,
                  raw_proj: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Normalized raw exposure ||A_I^T r|| / (||A_I||_F * max(||z||, 1e-30)) and ||A_I||_F."""
    if basis.weighted_x is None or basis.weighted_x.shape[1] == 0:
        return np.zeros(r.shape[1]), 0.0
    a_norm = (float(np.linalg.norm(basis.weighted_x_row_norm[rows]))
              if basis.weighted_x_row_norm is not None else float(np.linalg.norm(basis.weighted_x[rows])))
    if a_norm == 0.0:
        return np.zeros(r.shape[1]), 0.0
    proj = basis.weighted_x[rows].T @ r if raw_proj is None else raw_proj
    return _norms(proj) / (a_norm * np.maximum(_norms(z), 1e-30)), a_norm


def _raw_exposure_limit(policy: Policy) -> float:
    return policy.certificate_safety * policy.weighted_budget


def mask_groups(valid: np.ndarray) -> list[tuple[np.ndarray, list[int], bytes]]:
    """Columns grouped by exact packed mask bytes (first-seen order)."""
    groups: dict[bytes, list[int]] = {}
    for j in range(valid.shape[1]):
        groups.setdefault(np.packbits(valid[:, j]).tobytes(), []).append(j)
    return [(valid[:, cols[0]].copy(), cols, key) for key, cols in groups.items()]


def decomposition_inputs(y: np.ndarray, policy: Policy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the bundle's regression masks before computing each column's scale."""
    valid = np.isfinite(y)
    if isinstance(policy, LegacyPolicy):
        return y, valid, np.ones(y.shape[1])
    scaled = np.array(y, dtype=np.float64, copy=True)
    if policy.decomp_mode == "padding":
        scaled[~valid] = 0.0
        valid.fill(True)
    else:
        if policy.decomp_mode == "nonzero":
            valid &= y != 0
        if policy.bundle_mask == "common_intersection":
            valid[:] = valid.all(axis=1, keepdims=True)
        scaled[~valid] = np.nan
    scale = np.max(np.abs(scaled), axis=0, where=valid, initial=0.0)
    scale[scale == 0] = 1.0
    scaled /= scale
    return scaled, valid, scale


def finish_decomposition(y: np.ndarray, policy: Policy, residual: np.ndarray, columns: list[ColumnReport],
                         scaled: np.ndarray, scale: np.ndarray, sqrt_w: np.ndarray) -> dict:
    """Check weighted collinearity in normalized units, then restore units and output masks."""
    if isinstance(policy, LegacyPolicy):
        return {}
    for col in columns:
        j = col.column
        raw = y[:, j]
        out = residual[:, j]
        col.n_excluded = y.shape[0] - col.n_valid
        if policy.decomp_mode == "padding":
            col.n_padded = int((~np.isfinite(raw)).sum())
        if col.route in ("UNDERDETERMINED", "QUARANTINE"):
            continue
        rows = np.isfinite(scaled[:, j])
        if col.route == "EXACT_ZERO":
            out[rows] = np.where(np.isfinite(raw[rows]), raw[rows], 0.0)
            col.r2_explained = 0.0
        elif col.n_valid:
            s = sqrt_w[rows]
            z_norm = np.linalg.norm(s * scaled[rows, j])
            if z_norm:
                ratio = float(np.linalg.norm(s * out[rows]) / z_norm)
                col.r2_explained = 1.0 - ratio ** 2
                if ratio <= policy.collinear_tol:
                    col.route = "COLLINEAR_ZERO"
                    out[rows] = 0.0
                    logger.warning("Barra COLLINEAR_ZERO column=%s n_valid=%s residual_ratio=%s",
                                   j, col.n_valid, ratio)
            out *= scale[j]
        if policy.decomp_mode == "nonzero" and policy.zero_output == "preserve_zero":
            out[raw == 0] = 0.0
        if policy.decomp_mode == "padding" and policy.mask_back_padded:
            out[~np.isfinite(raw)] = np.nan
    return {"excluded": sum(c.n_excluded for c in columns), "padded": sum(c.n_padded for c in columns)}


class _Run:
    """One kernel call: shared state, timers and reports."""

    def __init__(self, basis: Basis, y: np.ndarray, policy: Policy, cache: FactorCache):
        self.b, self.policy, self.cache = basis, policy, cache
        self.y, self.valid, self.scale = decomposition_inputs(y, policy)
        self.out = np.full(y.shape, np.nan)
        self.reports: dict[int, ColumnReport] = {}
        self.ms = dict.fromkeys(("gram_ms", "rhs_ms", "solve_ms", "verify_ms"), 0.0)
        self.hits0, self.builds0 = cache.hits, cache.builds

    def tick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        self.ms[name] += (now - t0) * 1e3
        return now

    def key(self, mode: str, rows: np.ndarray, packed: bytes | None = None):
        packed = np.packbits(rows).tobytes() if packed is None else packed
        return (self.b.identity, self.b.rank, mode, rows.size, packed, self.policy.label)

    def report(self, cols, group, route, n, rank, cw=None, craw=None, note="", raw_expo=None):
        for k, j in enumerate(cols):
            self.reports[j] = ColumnReport(j, group, route, n, rank,
                                           float(cw[k]) if cw is not None else 0.0,
                                           float(craw[k]) if craw is not None else 0.0, note,
                                           float(raw_expo[k]) if raw_expo is not None else 0.0)

    def trivial(self, rows, cols, group) -> bool:
        """Resolve empty, underdetermined and zero-design groups without fitting."""
        n = int(rows.sum())
        if n == 0 or self.b.route == "EMPTY_AXIS":
            self.report(cols, group, "EMPTY", n, 0)
            return True
        if n <= self.b.rank and not isinstance(self.policy, LegacyPolicy):
            self.report(cols, group, "UNDERDETERMINED", n, self.b.rank, note="n_valid <= basis.rank")
            return True
        if self.b.rank == 0:
            s_i = self.b.sqrt_w[rows]
            z = s_i[:, None] * self.y[np.ix_(rows, cols)]
            expo, a_norm = _raw_exposure(self.b, rows, z, z)
            if a_norm > 0.0:
                self.report(cols, group, "QUARANTINE", n, 0, note="lost_risk_direction", raw_expo=expo)
                return True
            self.out[np.ix_(rows, cols)] = self.y[np.ix_(rows, cols)]
            self.report(cols, group, "EXACT_ZERO", n, 0, raw_expo=expo)
            return True
        return False

    def publish(self, rows, cols, r, s_i):
        self.out[np.ix_(rows, cols)] = r / s_i[:, None]

    def padded(self):
        """Use the complete stored left singular basis directly for every right-hand side."""
        b = self.b
        rows = np.ones(b.axis_ids.size, dtype=bool)
        cols = list(range(self.y.shape[1]))
        if self.trivial(rows, cols, 0):
            return
        t0 = time.perf_counter()
        z = b.sqrt_w[:, None] * self.y
        r, bound = apply_svd(Factor("svd", b.rank, uk=b.q), z, ortho_defect=b.ortho_defect)
        t0 = self.tick("solve_ms", t0)
        ok, cw, craw = certified(bound, z, self.y, b.sqrt_w, self.policy)
        expo, _ = _raw_exposure(b, rows, r, z, b.weighted_x.T @ r if b.weighted_x is not None else None)
        ok &= expo <= _raw_exposure_limit(self.policy)
        self.tick("verify_ms", t0)
        good = np.flatnonzero(ok).tolist()
        np.divide(r, b.sqrt_w[:, None], out=self.out, where=ok[None, :])
        self.report(good, 0, "DIRECT", rows.size, b.rank, cw[ok], craw[ok], "full_axis", expo[ok])
        if not ok.all():
            self.robust(rows, np.flatnonzero(~ok).tolist(), 0, note="full_axis_uncertified")

    def confirm_raw_zeros(self, rows, packed, rank, y, z, r, bound):
        """Check tiny masked residuals against the design before rounding in Q can become signal."""
        if isinstance(self.policy, LegacyPolicy) or self.b.weighted_x is None or rows.all():
            return
        threshold = self.policy.collinear_tol * _norms(z)
        size = _norms(r)
        zero_ok, _, _ = certified(bound + size, z, y, self.b.sqrt_w[rows], self.policy)
        candidates = np.flatnonzero(zero_ok & (size > threshold))
        if not candidates.size:
            return
        raw = self.cache.get(self.key("raw_svd", rows, packed),
                             lambda: svd_factor(self.b.weighted_x[rows], self.policy))
        if raw.mode not in ("svd", "mp") or raw.rank != rank:
            return
        residual, error = apply_svd(raw, z[:, candidates])
        confirmed = candidates[_norms(residual) + error <= threshold[candidates]]
        bound[confirmed] += size[confirmed]
        r[:, confirmed] = 0.0

    def robust(self, rows, cols, group, packed=None, note=""):
        """SVD of Q_I, then 80 digits, then QUARANTINE; certificate and raw exposure checked before publish."""
        t0 = time.perf_counter()
        qi = self.b.q[rows]
        s_i = self.b.sqrt_w[rows]
        y = self.y[np.ix_(rows, cols)]
        z = s_i[:, None] * y
        f = self.cache.get(self.key("svd", rows, packed), lambda: svd_factor(qi, self.policy))
        t0 = self.tick("gram_ms", t0)
        if f.mode == "zero":
            expo, a_norm = _raw_exposure(self.b, rows, z, z)
            self.tick("verify_ms", t0)
            if a_norm > 0.0:
                self.report(cols, group, "QUARANTINE", int(rows.sum()), 0, note="lost_risk_direction", raw_expo=expo)
                return
            self.publish(rows, cols, z, s_i)
            self.report(cols, group, "EXACT_ZERO", int(rows.sum()), 0, note=note, raw_expo=expo)
            return
        if f.mode == "quarantine":
            self.report(cols, group, "QUARANTINE", int(rows.sum()), f.rank, note=str(f.evidence))
            return
        r, bound = apply_svd(f, z)
        t0 = self.tick("solve_ms", t0)
        self.confirm_raw_zeros(rows, packed, f.rank, y, z, r, bound)
        ok_q, cw, craw = certified(bound, z, y, s_i, self.policy)
        expo, _ = _raw_exposure(self.b, rows, r, z)
        ok_expo = expo <= _raw_exposure_limit(self.policy)
        ok = ok_q & ok_expo
        self.tick("verify_ms", t0)
        route = "HIGH_PRECISION" if f.mode == "mp" else "SVD"
        good = [c for c, k in zip(cols, ok) if k]
        if good:
            idx = np.flatnonzero(ok)
            self.publish(rows, good, r[:, idx], s_i)
            self.report(good, group, route, int(rows.sum()), f.rank, cw[idx], craw[idx], note, expo[idx])
        bad = np.flatnonzero(~ok)
        if bad.size and f.mode == "svd" and qi.size <= self.policy.mp_max_size and \
                qi.shape[1] <= self.policy.mp_max_cols:
            uk, rank, _ = mp_left_basis(qi, self.policy.rcond)
            self.cache.builds += 1                     # counted as a factorization, not cached
            hp = type(f)("mp", rank, uk=uk, angle=4.0 * np.sqrt(qi.shape[0]) * EPS)
            r2, b2 = apply_svd(hp, z[:, bad])
            self.confirm_raw_zeros(rows, packed, rank, y[:, bad], z[:, bad], r2, b2)
            ok_q2, cw2, craw2 = certified(b2, z[:, bad], y[:, bad], s_i, self.policy)
            expo2, _ = _raw_exposure(self.b, rows, r2, z[:, bad])
            ok_expo2 = expo2 <= _raw_exposure_limit(self.policy)
            ok2 = ok_q2 & ok_expo2
            for k, j in enumerate(bad):
                if ok2[k]:
                    self.publish(rows, [cols[j]], r2[:, [k]], s_i)
                    self.report([cols[j]], group, "HIGH_PRECISION", int(rows.sum()), rank,
                                cw2[[k]], craw2[[k]], note, expo2[[k]])
                else:
                    why = "raw_exposure_uncertified" if ok_q2[k] else "certificate_failed_after_high_precision"
                    self.report([cols[j]], group, "QUARANTINE", int(rows.sum()), rank, cw2[[k]], craw2[[k]],
                                why, expo2[[k]])
            return
        for j in bad:
            why = "raw_exposure_uncertified" if ok_q[j] else "certificate_failed"
            self.report([cols[j]], group, "QUARANTINE", int(rows.sum()), f.rank, cw[[j]], craw[[j]], why, expo[[j]])

    def verify_gram(self, rows, cols, group, packed, y, z, r, bound, *, complement=False, raw_proj=None):
        """Use masked SVD when the Gram error could change the collinearity decision."""
        t0 = time.perf_counter()
        s_i = self.b.sqrt_w[rows]
        ok_q, cw, craw = certified(bound, z, y, s_i, self.policy)
        expo, _ = _raw_exposure(self.b, rows, r, z, raw_proj)
        ok_expo = expo <= _raw_exposure_limit(self.policy)
        ok = ok_q & ok_expo
        if not isinstance(self.policy, LegacyPolicy):
            threshold = self.policy.collinear_tol * _norms(z)
            uncertain = (bound > 0) & (np.abs(_norms(r) - threshold) <= bound)
            ok &= ~uncertain
        self.tick("verify_ms", t0)
        idx = np.flatnonzero(ok)
        if idx.size:
            good = [cols[k] for k in idx]
            route = "COMPLEMENT" if complement and not rows.all() else "DIRECT"
            self.publish(rows, good, r[:, idx], s_i)
            self.report(good, group, route, int(rows.sum()), self.b.rank, cw[idx], craw[idx], raw_expo=expo[idx])
        bad_idx = np.flatnonzero(~ok)
        if bad_idx.size:
            bad = [cols[k] for k in bad_idx]
            source = "complement" if complement else "gram"
            if not ok_q.all():
                why = f"{source}_certificate_failed"
            elif not ok_expo.all():
                why = f"{source}_raw_exposure_failed"
            else:
                why = "collinearity_uncertain"
            self.robust(rows, bad, group, packed, note=why)

    def compact(self, rows, cols, group, packed=None):
        """Gather Q_I once, direct Gram factor (cached), multi-RHS solve, certify; else robust."""
        if self.trivial(rows, cols, group):
            return
        t0 = time.perf_counter()
        qi = self.b.q[rows]
        s_i = self.b.sqrt_w[rows]
        y = self.y[np.ix_(rows, cols)]
        z = s_i[:, None] * y
        f = self.cache.get(self.key("direct", rows, packed),
                           lambda: gram_factor(qi.T @ qi, qi.shape[0], self.policy))
        t0 = self.tick("gram_ms", t0)
        if f is None:
            self.robust(rows, cols, group, packed, note="gram_ineligible")
            return
        h = qi.T @ z
        t0 = self.tick("rhs_ms", t0)
        r, bound = apply_gram(qi, f, z, h)
        self.tick("solve_ms", t0)
        self.verify_gram(rows, cols, group, packed, y, z, r, bound)

    def dense(self, groups):
        """B3: H = Q^T Z0 in one GEMM, complement Gram per group, one GEMM projection and check."""
        b = self.b
        t0 = time.perf_counter()
        cols_all = [j for _, cols, _ in groups for j in cols]
        y = self.y[:, cols_all]
        valid = self.valid[:, cols_all]
        z0 = np.where(valid, b.sqrt_w[:, None] * np.nan_to_num(y), 0.0)  # scratch RHS only
        h = b.q.T @ z0
        t0 = self.tick("rhs_ms", t0)
        c = np.zeros_like(h)
        floors = np.zeros(len(cols_all))
        factors = []
        pos = 0
        for rows, cols, packed in groups:
            k = len(cols)
            comp = ~rows
            def build(comp=comp):
                qc = b.q[comp]
                return gram_factor(b.g0 - qc.T @ qc, b.q.shape[0], self.policy)
            f = self.cache.get(self.key("complement", rows, packed), build)
            factors.append(f)
            if f is not None:
                sl = slice(pos, pos + k)
                c[:, sl] = f.vecs @ ((f.vecs.T @ h[:, sl]) / f.lam[:, None])
                floors[sl] = f.sigma_floor
            pos += k
        t0 = self.tick("gram_ms", t0)
        r0 = np.where(valid, z0 - b.q @ c, 0.0)
        t0 = self.tick("solve_ms", t0)
        g = b.q.T @ r0
        raw_proj = b.weighted_x.T @ r0 if b.weighted_x is not None and b.weighted_x.shape[1] else None
        gamma = 4.0 * np.sqrt(b.q.shape[0]) * EPS
        pos = 0
        self.tick("verify_ms", t0)
        for (rows, cols, packed), f in zip(groups, factors):
            k = len(cols)
            sl = slice(pos, pos + k)
            pos += k
            group = self._group_ids[packed]
            if f is None:
                self.robust(rows, cols, group, packed, note="complement_gram_ineligible")
                continue
            t0 = time.perf_counter()
            z, r, y_group = z0[rows, sl], r0[rows, sl], y[rows, sl]
            bound = (_norms(g[:, sl]) + gamma * _norms(r)) / f.sigma_floor + gamma * (_norms(z) + _norms(c[:, sl]))
            self.tick("verify_ms", t0)
            self.verify_gram(rows, cols, group, packed, y_group, z, r, bound, complement=True,
                             raw_proj=None if raw_proj is None else raw_proj[:, sl])

    def counts(self, n_groups: int) -> dict:
        routes = {r: 0 for r in ROUTES}
        for rep in self.reports.values():
            routes[rep.route] += 1
        return {"columns": int(self.y.shape[1]), "mask_groups": n_groups,
                "factorizations": self.cache.builds - self.builds0,
                "factor_cache_hits": self.cache.hits - self.hits0, **{r.lower(): n for r, n in routes.items()}}


def residualize(basis: Basis, y: np.ndarray, *, path: str, policy: Policy,
                cache: FactorCache | None = None) -> KernelResult:
    """Residuals of alphas y [N_axis, M] (NaN = not observed) against one prepared basis."""
    if path not in PATHS:
        raise ValueError(f"path must be one of {PATHS}")
    if y.ndim != 2 or y.shape[0] != basis.axis_ids.size:
        raise ValueError("alpha block is not on the basis axis")
    cache = NoCache() if path == "B1" or cache is None else cache
    run = _Run(basis, y, policy, cache)
    if policy.decomp_mode == "padding":
        n_groups = 1
        run.padded()
    elif path == "B1" and policy.bundle_mask == "per_column":
        n_groups = y.shape[1]
        for j in range(y.shape[1]):
            rows = run.valid[:, j]
            run.compact(rows, [j], j)
    else:
        groups = mask_groups(run.valid)
        n_groups = len(groups)
        run._group_ids = {packed: gi for gi, (_, _, packed) in enumerate(groups)}
        dense = []
        for gi, (rows, cols, packed) in enumerate(groups):
            if run.trivial(rows, cols, gi):
                continue
            if path == "B3" and rows.mean() >= policy.dense_coverage:
                dense.append((rows, cols, packed))
            else:
                run.compact(rows, cols, gi, packed)
        if dense:
            run.dense(dense)
    columns = [run.reports[j] for j in range(y.shape[1])]
    counts = finish_decomposition(y, policy, run.out, columns, run.y, run.scale, basis.sqrt_w)
    return KernelResult(run.out, columns, {**run.counts(n_groups), **counts}, run.ms)
