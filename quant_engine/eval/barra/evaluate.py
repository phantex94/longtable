"""Per-column error table against the independent references in reference/oracles.py.

Primary: stored-Q_I direct SVD (rcond 1e-12 on Q_I). Business check: raw SX_I SVD;
its rank contract is not equivalent, so rank agreement is reported, not gated.
"""
from __future__ import annotations

import numpy as np

from reference.oracles import basis_wls_residual, mask_error, raw_wls_residual

from ...operators.barra.operator import DayReport

ERROR_FIELDS = ("use_day", "path", "column", "route", "n_valid", "rank_q", "rank_ref_q", "rank_raw",
                "rank_agreement", "weighted_err_q_svd", "raw_err_q_svd", "weighted_err_raw_wls",
                "raw_err_raw_wls", "q_orthogonality_rel", "raw_exposure_rel", "within_budget_q_svd",
                "within_budget_raw_wls", "cert_weighted", "cert_raw")


def _errors(e, ref, s, y, valid):
    """(weighted, raw) relative errors; None when published and reference masks differ."""
    try:
        return (mask_error(s * e, s * ref, s * np.nan_to_num(y), valid),
                mask_error(e, ref, np.nan_to_num(y), valid))
    except AssertionError:
        return None, None


def evaluate_day(report: DayReport, budget: float = 1e-8) -> list[dict]:
    """One row per alpha column; needs a runner with keep_arrays=True."""
    a = report.arrays
    x, w, y, e, basis = a["x"], a["w"], a["y"], a["residual"], a["basis"]
    s = basis.sqrt_w if basis is not None else np.sqrt(w)
    rows = []
    for col in report.columns:
        j = col["column"]
        row = dict.fromkeys(ERROR_FIELDS, "")
        row.update(use_day=report.use_day, path=report.path, column=j, route=col["route"],
                   n_valid=col["n_valid"], rank_q=col["rank"], cert_weighted=col["cert_weighted"],
                   cert_raw=col["cert_raw"])
        if col["route"] == "QUARANTINE" or x.shape[0] == 0:
            rows.append(row)
            continue
        valid = np.isfinite(y[:, j])
        ref_raw = raw_wls_residual(x, w, y[:, j], rcond=1e-12)
        wr, rr = _errors(e[:, j], ref_raw.residual, s, y[:, j], valid)
        r = s[valid] * e[valid, j]
        z = s[valid] * y[valid, j]
        zn = max(np.linalg.norm(z), 1e-30)
        a_raw = s[valid, None] * x[valid]
        an = float(np.linalg.norm(a_raw))
        expo = float(np.linalg.norm(a_raw.T @ r) / (an * zn)) if valid.any() and an > 0.0 else 0.0
        if basis is not None:
            q = basis.q if basis.rank else np.zeros((x.shape[0], 1))
            ref_q = basis_wls_residual(q, s, y[:, j], rcond=1e-12)
            wq, rq = _errors(e[:, j], ref_q.residual, s, y[:, j], valid)
            ortho = float(np.linalg.norm(basis.q[valid].T @ r) / zn) if basis.rank and valid.any() else 0.0
            rank_ref_q = ref_q.rank
            agree = str(ref_q.rank == ref_raw.rank == col["rank"]).lower() if col["route"] not in ("EMPTY", "EXACT_ZERO") else "true"
            ok_q = str(wq is not None and wq <= budget and rq <= budget).lower()
        else:
            wq = rq = ortho = rank_ref_q = ok_q = ""
            agree = str(ref_raw.rank == col["rank"]).lower() if col["route"] not in ("EMPTY", "EXACT_ZERO") else "true"
        row.update(rank_ref_q=rank_ref_q, rank_raw=ref_raw.rank, rank_agreement=agree,
                   weighted_err_q_svd=wq, raw_err_q_svd=rq, weighted_err_raw_wls=wr, raw_err_raw_wls=rr,
                   q_orthogonality_rel=ortho, raw_exposure_rel=expo, within_budget_q_svd=ok_q,
                   within_budget_raw_wls=str(wr is not None and wr <= budget and rr <= budget).lower())
        rows.append(row)
    return rows
