"""Rolling-window single-, multi-output, and heavy alphas for Issue #5 workload benchmarks (TC-B1..B6).

All alphas read all 5 heterogeneous datasets over `backdays` through ctx.read / ctx.align.
TC-B2 (10x1) and TC-B3 (1x10 loop & vectorized) share identical 10-signal math.
HeavySingleOutputAlpha adds realistic compute-heavy cross-sectional/time-series rank, EW beta,
and multi-factor OLS residualization math for TC-B5 heavy backfill and TC-B6 alpha-parallel runs.
"""
from __future__ import annotations

import numpy as np

from ...access.alpha import Alpha, AlphaMeta, ReadDecl
from .workload_fixture import D1_OHLCV, D2_MICRO, D3_VALUATION, D4_EVENTS, D5_SENTIMENT

BASE_OUTPUTS = tuple(f"sig_{j:02d}" for j in range(10))


def workload_reads(backdays: int) -> tuple[ReadDecl, ...]:
    """Read declarations spanning all 5 heterogeneous datasets over `backdays`."""
    return (
        ReadDecl(D1_OHLCV, ("close", "open", "volume"), backdays),
        ReadDecl(D2_MICRO, ("spread", "imbalance", "signed_vol", "trade_vol"), backdays),
        ReadDecl(D3_VALUATION, ("pe", "pb", "mkt_cap"), backdays),
        ReadDecl(D4_EVENTS, ("eps", "rev_growth"), backdays),
        ReadDecl(D5_SENTIMENT, ("sentiment", "buzz"), backdays),
    )


def _read_and_align(ctx, backdays: int):
    """Read all 5 datasets and align on union coverage (zero-filled inside union)."""
    reads = [ctx.read(r.source, lookback=backdays, fields=r.fields) for r in workload_reads(backdays)]
    aligned = ctx.align(*reads, coverage="union", fill_value=0.0)
    return aligned, aligned[0].domain[-1]


def _safe_mean(arr: np.ndarray) -> np.ndarray:
    return arr.mean(axis=0)


def _safe_std(arr: np.ndarray) -> np.ndarray:
    return arr.std(axis=0)


def _compute_signal(aligned, sig_idx: int, *, horizon: int | None = None, allow_inf: bool = False) -> np.ndarray:
    """Compute one of the 10 canonical rolling-window signals on aligned [W, N, C] panels."""
    d1, d2, d3, d4, d5 = aligned
    w = d1.values.shape[0]
    h = min(w, horizon) if horizon is not None else w
    s = w - h
    close = d1.values[s:, :, 0]
    opn = d1.values[s:, :, 1]
    vol = d1.values[s:, :, 2]
    spread = d2.values[s:, :, 0]
    imb = d2.values[s:, :, 1]
    signed_v = d2.values[s:, :, 2]
    trade_v = d2.values[s:, :, 3]
    pe = d3.values[s:, :, 0]
    pb = d3.values[s:, :, 1]
    mcap = d3.values[s:, :, 2]
    eps = d4.values[s:, :, 0]
    rev_g = d4.values[s:, :, 1]
    sent = d5.values[s:, :, 0]
    buzz = d5.values[s:, :, 1]
    short_h = max(1, h // 4)
    eps_tiny = 1e-6

    with np.errstate(all="ignore"):
        if sig_idx == 0:
            # 5-dataset composite momentum + liquidity + fundamental + sentiment score
            mom = (close[-1] - _safe_mean(close)) / (_safe_std(close) + eps_tiny)
            flow = _safe_mean(imb)
            val = np.log1p(np.maximum(pe[-1], 0.0)) - _safe_mean(np.log1p(np.maximum(pe, 0.0)))
            fund = eps[-1] - _safe_mean(eps)
            alt = _safe_mean(sent)
            return 0.30 * mom + 0.20 * flow - 0.20 * val + 0.15 * fund + 0.15 * alt
        if sig_idx == 1:
            return (close[-1] - close[0]) / (np.abs(close[0]) + eps_tiny)
        if sig_idx == 2:
            intraday = (close - opn) / (np.abs(opn) + eps_tiny)
            return _safe_mean(intraday[-short_h:]) - _safe_mean(intraday)
        if sig_idx == 3:
            return _safe_mean(vol[-short_h:]) / (_safe_mean(vol) + eps_tiny) - 1.0
        if sig_idx == 4:
            return (_safe_mean(spread) - spread[-1]) / (_safe_std(spread) + eps_tiny)
        if sig_idx == 5:
            return _safe_mean(imb[-short_h:]) - _safe_mean(imb)
        if sig_idx == 6:
            return (_safe_mean(pb) - pb[-1]) / (_safe_std(pb) + eps_tiny) + 0.1 * np.log1p(np.maximum(mcap[-1], 0.0))
        if sig_idx == 7:
            return (eps[-1] - _safe_mean(eps)) + 0.5 * (rev_g[-1] - _safe_mean(rev_g))
        if sig_idx == 8:
            num = (sent * buzz).sum(axis=0)
            den = buzz.sum(axis=0) + eps_tiny
            return num / den
        if sig_idx == 9:
            # Microstructure signed-volume intensity: unguarded in TC-B4 to trigger +/-inf on zero trade_vol
            if allow_inf:
                cur_ratio = signed_v[-1] / trade_v[-1]
            else:
                cur_ratio = np.where(trade_v[-1] > 0.0, signed_v[-1] / trade_v[-1], 0.0)
            base_ratio = _safe_mean(signed_v) / (np.abs(_safe_mean(trade_v)) + eps_tiny)
            return cur_ratio - base_ratio
    raise ValueError(f"unsupported sig_idx {sig_idx}")


def _compute_all_vectorized(aligned, *, allow_inf: bool = False) -> np.ndarray:
    """Vectorized [N, 10] computation matching _compute_signal(j) for j=0..9."""
    d1, d2, d3, d4, d5 = aligned
    w, n, _ = d1.values.shape
    short_h = max(1, w // 4)
    eps_tiny = 1e-6

    # Batch rolling means & stds across stacked [W, N, 14] numeric channels in one vectorized pass
    panel = np.concatenate([d1.values, d2.values, d3.values, d4.values, d5.values], axis=2)
    full_mean = panel.mean(axis=0)        # [N, 14]
    full_std = panel.std(axis=0)          # [N, 14]
    short_mean = panel[-short_h:].mean(axis=0)
    last = panel[-1]                      # [N, 14]
    first = panel[0]

    # Channel indices: 0:close 1:open 2:vol | 3:spread 4:imb 5:signed_v 6:trade_v
    #                  7:pe 8:pb 9:mcap | 10:eps 11:rev_g | 12:sent 13:buzz
    out = np.empty((n, 10), dtype=np.float64)
    with np.errstate(all="ignore"):
        log_pe = np.log1p(np.maximum(panel[:, :, 7], 0.0))
        mom = (last[:, 0] - full_mean[:, 0]) / (full_std[:, 0] + eps_tiny)
        val = log_pe[-1] - log_pe.mean(axis=0)
        out[:, 0] = (0.30 * mom + 0.20 * full_mean[:, 4] - 0.20 * val
                     + 0.15 * (last[:, 10] - full_mean[:, 10]) + 0.15 * full_mean[:, 12])
        out[:, 1] = (last[:, 0] - first[:, 0]) / (np.abs(first[:, 0]) + eps_tiny)
        intraday = (panel[:, :, 0] - panel[:, :, 1]) / (np.abs(panel[:, :, 1]) + eps_tiny)
        out[:, 2] = intraday[-short_h:].mean(axis=0) - intraday.mean(axis=0)
        out[:, 3] = short_mean[:, 2] / (full_mean[:, 2] + eps_tiny) - 1.0
        out[:, 4] = (full_mean[:, 3] - last[:, 3]) / (full_std[:, 3] + eps_tiny)
        out[:, 5] = short_mean[:, 4] - full_mean[:, 4]
        out[:, 6] = (full_mean[:, 8] - last[:, 8]) / (full_std[:, 8] + eps_tiny) + 0.1 * np.log1p(
            np.maximum(last[:, 9], 0.0))
        out[:, 7] = (last[:, 10] - full_mean[:, 10]) + 0.5 * (last[:, 11] - full_mean[:, 11])
        out[:, 8] = (panel[:, :, 12] * panel[:, :, 13]).sum(axis=0) / (panel[:, :, 13].sum(axis=0) + eps_tiny)
        if allow_inf:
            cur_ratio = last[:, 5] / last[:, 6]
        else:
            cur_ratio = np.where(last[:, 6] > 0.0, last[:, 5] / last[:, 6], 0.0)
        out[:, 9] = cur_ratio - full_mean[:, 5] / (np.abs(full_mean[:, 6]) + eps_tiny)
    return out


class SingleOutputAlpha(Alpha):
    """Single-output 5-dataset rolling alpha (TC-B1 and TC-B2)."""

    def compute(self, ctx) -> None:
        backdays = int(ctx.params["backdays"])
        sig_idx = int(ctx.params["sig_idx"])
        horizon = ctx.params.get("horizon")
        aligned, _ = _read_and_align(ctx, backdays)
        vals = _compute_signal(aligned, sig_idx, horizon=horizon, allow_inf=False)
        ctx.emit(aligned[0].with_values(vals, fields=self.meta.outputs))


class MultiOutputLoopAlpha(Alpha):
    """Multi-output 1x10 rolling alpha using an explicit per-output loop (TC-B3 loop)."""

    def compute(self, ctx) -> None:
        backdays = int(ctx.params["backdays"])
        allow_inf = bool(ctx.params.get("allow_inf", False))
        aligned, _ = _read_and_align(ctx, backdays)
        cols = [_compute_signal(aligned, j, allow_inf=allow_inf) for j in range(10)]
        out = np.column_stack(cols)
        ctx.emit(aligned[0].with_values(out, fields=self.meta.outputs))


class MultiOutputVecAlpha(Alpha):
    """Multi-output 1x10 rolling alpha using vectorized NumPy panel ops (TC-B3 vec, TC-B4)."""

    def compute(self, ctx) -> None:
        backdays = int(ctx.params["backdays"])
        allow_inf = bool(ctx.params.get("allow_inf", False))
        aligned, _ = _read_and_align(ctx, backdays)
        out = _compute_all_vectorized(aligned, allow_inf=allow_inf)
        ctx.emit(aligned[0].with_values(out, fields=self.meta.outputs))


def make_single_alphas(count: int, backdays: int, *, prefix: str = "single") -> list[Alpha]:
    """Build `count` independent 1-output alphas; first 10 match BASE_OUTPUTS exactly."""
    reads = workload_reads(backdays)
    out = []
    for j in range(count):
        sig_idx = j % 10
        tier = j // 10
        horizon = None if tier == 0 else max(5, backdays - tier * max(2, backdays // 6))
        meta = AlphaMeta(
            name=f"{prefix}_{j:03d}", version="1", level="L1", outputs=(f"sig_{j:02d}",), reads=reads,
            params={"backdays": backdays, "sig_idx": sig_idx, "horizon": horizon},
        )
        out.append(SingleOutputAlpha(meta))
    return out


def make_multi_alpha(backdays: int, *, name: str, variant: str = "vec", allow_inf: bool = False) -> Alpha:
    """Build one 10-output alpha (variant='loop' or 'vec')."""
    cls = MultiOutputLoopAlpha if variant == "loop" else MultiOutputVecAlpha
    meta = AlphaMeta(
        name=name, version="1", level="L1", outputs=BASE_OUTPUTS, reads=workload_reads(backdays),
        params={"backdays": backdays, "allow_inf": allow_inf},
    )
    return cls(meta)


def _cs_rank_norm(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank normalized to [-0.5, 0.5] along axis=1 (instruments)."""
    order = np.argsort(x, axis=1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    idx = np.arange(x.shape[1], dtype=np.float64)
    np.put_along_axis(ranks, order, idx[None, :], axis=1)
    return ranks / max(x.shape[1] - 1, 1) - 0.5


def _ts_centered_ranks(x: np.ndarray) -> np.ndarray:
    """Per-instrument mean-centered time-series ranks along axis=0 (rolling window)."""
    order = np.argsort(x, axis=0, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    idx = np.arange(x.shape[0], dtype=np.float64)[:, None]
    np.put_along_axis(ranks, order, idx, axis=0)
    ranks -= ranks.mean(axis=0, keepdims=True)
    return ranks


def _centered_corr(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """Per-instrument correlation of two mean-centered [W, N] matrices."""
    den = np.sqrt((ra * ra).sum(axis=0) * (rb * rb).sum(axis=0)) + 1e-12
    return (ra * rb).sum(axis=0) / den


def _compute_heavy_signal(aligned, dom: np.ndarray, *, half_life: float = 20.0, variant_idx: int = 0) -> np.ndarray:
    """Compute a realistic 5-dataset rolling EW-beta + rank-corr + OLS-neutralized alpha over `dom`."""
    n_dom = int(dom.sum())
    if n_dom == 0:
        return np.empty(0, dtype=np.float64)
    if n_dom < 2:
        return np.zeros(n_dom, dtype=np.float64)

    d1, d2, d3, d4, d5 = aligned
    close = d1.values[:, dom, 0]
    spread = np.nan_to_num(d2.values[:, dom, 0], nan=0.0, posinf=0.0, neginf=0.0)
    imb = np.nan_to_num(d2.values[:, dom, 1], nan=0.0, posinf=0.0, neginf=0.0)
    signed_v = np.nan_to_num(d2.values[:, dom, 2], nan=0.0, posinf=0.0, neginf=0.0)
    trade_v = np.nan_to_num(d2.values[:, dom, 3], nan=0.0, posinf=0.0, neginf=0.0)
    pe = np.nan_to_num(d3.values[:, dom, 0], nan=0.0, posinf=0.0, neginf=0.0)
    pb = np.nan_to_num(d3.values[:, dom, 1], nan=0.0, posinf=0.0, neginf=0.0)
    mcap = np.nan_to_num(d3.values[:, dom, 2], nan=0.0, posinf=0.0, neginf=0.0)
    eps = np.nan_to_num(d4.values[:, dom, 0], nan=0.0, posinf=0.0, neginf=0.0)
    rev_g = np.nan_to_num(d4.values[:, dom, 1], nan=0.0, posinf=0.0, neginf=0.0)
    sent = np.nan_to_num(d5.values[:, dom, 0], nan=0.0, posinf=0.0, neginf=0.0)
    buzz = np.nan_to_num(d5.values[:, dom, 1], nan=0.0, posinf=0.0, neginf=0.0)

    eps_t = 1e-8
    with np.errstate(all="ignore"):
        # 1. Rolling log-returns, exponentially-weighted volatility and market beta
        valid_c = np.isfinite(close) & (close > 1e-6)
        log_c = np.where(valid_c, np.log(np.where(valid_c, close, 1.0)), 0.0)
        ret = np.where(valid_c[1:] & valid_c[:-1], np.diff(log_c, axis=0), 0.0)
        if ret.shape[0] == 0:
            return np.zeros(n_dom, dtype=np.float64)
        ew = np.exp(-np.log(2.0) * np.arange(ret.shape[0] - 1, -1, -1) / max(half_life, 1.0))
        ew = (ew / ew.sum())[:, None]
        mkt = ret.mean(axis=1, keepdims=True)
        ew_ret = (ew * ret).sum(axis=0)
        ew_mkt = float((ew * mkt).sum())
        r_c = ret - ew_ret[None, :]
        m_c = mkt - ew_mkt
        ew_vol = np.sqrt((ew * r_c * r_c).sum(axis=0) + eps_t)
        ew_cov = (ew * r_c * m_c).sum(axis=0)
        beta = ew_cov / (float((ew * m_c * m_c).sum()) + eps_t)
        idio = ret - mkt * beta[None, :]

        # 2. Cross-sectional rank-normalized idiosyncratic return panel across W-1 days
        flow = signed_v[1:] / (np.abs(trade_v[1:]) + eps_t)
        sent_w = sent[1:] * np.log1p(np.maximum(buzz[1:], 0.0))
        r_idio = _cs_rank_norm(idio)

        # 3. Rolling time-series Spearman rank correlations (idiosyncratic return vs flow & sentiment)
        tr_idio = _ts_centered_ranks(idio)
        tr_flow = _ts_centered_ranks(flow)
        tr_sent = _ts_centered_ranks(sent_w)
        corr_ret_flow = _centered_corr(tr_idio, tr_flow)
        corr_ret_sent = _centered_corr(tr_idio, tr_sent)

        # 4. Deterministic per-alpha factor mix + multi-factor OLS cross-sectional residualization
        tilt = 0.04 * ((variant_idx % 7) - 3)
        ew_r_idio = (ew * r_idio).sum(axis=0)
        ew_imb = (ew * imb[1:]).sum(axis=0)
        ew_sent = (ew * sent_w).sum(axis=0)
        val_z = np.log1p(np.maximum(pe[-1], 0.0)) - np.log1p(np.maximum(pe, 0.0)).mean(axis=0)
        fund_s = (eps[-1] - eps.mean(axis=0)) + 0.5 * (rev_g[-1] - rev_g.mean(axis=0))
        raw_sig = ((0.30 + tilt) * ew_r_idio + (0.15 - 0.5 * tilt) * ew_imb + 0.15 * ew_sent
                   + (0.15 + 0.5 * tilt) * corr_ret_flow + 0.10 * corr_ret_sent
                   - 0.08 * val_z + 0.07 * fund_s)

        X = np.column_stack([
            np.ones(n_dom, dtype=np.float64),
            beta,
            ew_vol,
            np.log1p(np.maximum(mcap[-1], 0.0)),
            np.log1p(np.maximum(pe[-1], 0.0)),
            pb[-1],
            spread.mean(axis=0),
            np.log1p(np.maximum(buzz.mean(axis=0), 0.0)),
        ])
        x_mu = X[:, 1:].mean(axis=0, keepdims=True)
        x_sd = X[:, 1:].std(axis=0, keepdims=True) + eps_t
        X[:, 1:] = (X[:, 1:] - x_mu) / x_sd
        xtx = X.T @ X
        xtx[1:, 1:] += 1e-6 * np.eye(X.shape[1] - 1)
        coef = np.linalg.solve(xtx, X.T @ raw_sig)
        resid = raw_sig - X @ coef
        return (resid - resid.mean()) / (resid.std() + eps_t)


class HeavySingleOutputAlpha(Alpha):
    """Compute-heavy 5-dataset rolling alpha (EW beta, rank correlation, OLS residualization)."""

    def compute(self, ctx) -> None:
        backdays = int(ctx.params["backdays"])
        half_life = float(ctx.params["half_life"])
        variant_idx = int(ctx.params["variant_idx"])
        aligned, dom = _read_and_align(ctx, backdays)
        full = np.full(ctx.axis.size, np.nan, dtype=np.float64)
        full[dom] = _compute_heavy_signal(aligned, dom, half_life=half_life, variant_idx=variant_idx)
        ctx.emit(aligned[0].with_values(full, fields=self.meta.outputs))


def make_heavy_single_alphas(count: int, backdays: int, *, prefix: str = "heavy") -> list[Alpha]:
    """Build `count` distinct compute-heavy 1-output rolling alphas across all 5 datasets."""
    reads = workload_reads(backdays)
    out = []
    for j in range(count):
        half_life = float(max(4, min(backdays // 2, 10 + 3 * (j % 10))))
        meta = AlphaMeta(
            name=f"{prefix}_{j:03d}", version="1", level="L1", outputs=(f"heavy_{j:02d}",), reads=reads,
            params={"backdays": backdays, "half_life": half_life, "variant_idx": j},
        )
        out.append(HeavySingleOutputAlpha(meta))
    return out
