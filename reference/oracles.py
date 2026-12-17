"""Small independent NumPy references, intentionally not optimized.

Reference uses SVD of the original weighted design or stored Q_I rather than
masked Gram. It is suitable for benign numerical fixtures. Near-rank-threshold
cases require the separate high-precision adjudication in references/.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Projection:
    residual: np.ndarray
    mask: np.ndarray
    rank: int
    status: str


def _valid_matrix(x, w, y, extra_mask=None):
    x=np.asarray(x,dtype=np.float64)
    w=np.asarray(w,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or w.shape!=(x.shape[0],) or y.shape!=w.shape:
        raise ValueError("inconsistent shape")
    if np.isinf(x).any() or np.isinf(w).any() or np.isinf(y).any():
        raise ValueError("inf is not NaN missingness")
    if (w<0).any():
        raise ValueError("negative sample weight")
    valid=np.isfinite(x).all(axis=1)&np.isfinite(w)&np.isfinite(y)&(w>0)
    if extra_mask is not None:
        e=np.asarray(extra_mask,dtype=bool)
        if e.shape!=valid.shape:
            raise ValueError("invalid explicit eligibility mask")
        valid &= e
    return x,w,y,valid


def _project_design(a, z, rcond):
    if rcond < 0:
        raise ValueError("negative rank threshold")
    u,s,_=np.linalg.svd(a,full_matrices=False)
    rank=int(np.sum(s>rcond*s[0])) if s.size else 0
    r=z-u[:,:rank]@(u[:,:rank].T@z)
    return r,rank


def raw_wls_residual(x,w,y,*,mask=None,rcond=1e-12):
    """Independent raw SX_I reference; rank cutoff applied to raw design."""
    x,w,y,valid=_valid_matrix(x,w,y,mask)
    out=np.full(y.shape,np.nan,dtype=np.float64)
    if not valid.any():
        return Projection(out,valid,0,"EMPTY")
    sw=np.sqrt(w[valid])
    a=x[valid]*sw[:,None]
    z=y[valid]*sw
    r,rank=_project_design(a,z,rcond)
    out[valid]=r/sw
    status="EXACT_ZERO" if not a.any() else "REFERENCE"
    return Projection(out,valid,rank,status)


def basis_wls_residual(q,sqrt_w,y,*,mask=None,rcond=1e-12):
    """Independent stored-Q_I SVD. Uses actual stored sqrt_w, not sqrt(s²).

    The cutoff is defined on Q_I, which is not automatically equivalent to
    the same relative threshold on the original weighted risk matrix.
    """
    q=np.asarray(q,dtype=np.float64)
    s=np.asarray(sqrt_w,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if q.ndim!=2 or s.shape!=(q.shape[0],) or y.shape!=s.shape:
        raise ValueError("inconsistent stored basis shape")
    if np.isinf(q).any() or np.isinf(s).any() or np.isinf(y).any() or (s<0).any():
        raise ValueError("invalid stored basis, weight, or alpha")
    valid=np.isfinite(q).all(axis=1)&np.isfinite(s)&np.isfinite(y)&(s>0)
    if mask is not None:
        extra=np.asarray(mask,dtype=bool)
        if extra.shape!=valid.shape:
            raise ValueError("invalid explicit eligibility mask")
        valid &= extra
    out=np.full(y.shape,np.nan,dtype=np.float64)
    if not valid.any():
        return Projection(out,valid,0,"EMPTY")
    a=q[valid]
    z=s[valid]*y[valid]
    r,rank=_project_design(a,z,rcond)
    out[valid]=r/s[valid]
    return Projection(out,valid,rank,"EXACT_ZERO" if not a.any() else "REFERENCE")


def raw_ridge(x,y,w,lam,*,mask=None):
    """Sum-loss WLS Ridge, no intercept; independent augmented least squares."""
    if not np.isfinite(lam) or lam<=0:
        raise ValueError("lam must be finite and positive")
    x,w,y,valid=_valid_matrix(x,w,y,mask)
    if not valid.any():
        raise ValueError("no eligible training rows")
    s=np.sqrt(w[valid])
    a=x[valid]*s[:,None]
    b=y[valid]*s
    k=x.shape[1]
    aug_a=np.vstack([a,np.sqrt(lam)*np.eye(k)])
    aug_b=np.r_[b,np.zeros(k)]
    beta=np.linalg.lstsq(aug_a,aug_b,rcond=None)[0]
    return beta,valid


def raw_daily_statistic(x,y,w,*,mask=None):
    """Reference augmentation by explicit rank-one sums, not engine kernel."""
    x,w,y,valid=_valid_matrix(x,w,y,mask)
    k=x.shape[1]
    result=np.zeros((k+2,k+2),dtype=np.float64)
    for i in np.flatnonzero(valid):
        z=np.r_[x[i],1.0,y[i]]
        result += w[i]*np.outer(z,z)
    return result,int(valid.sum())


def mask_error(actual, reference, scale, mask):
    """Masks compare exactly. Error denominator never uses optimal residual."""
    a=np.asarray(actual); b=np.asarray(reference); s=np.asarray(scale)
    valid=np.asarray(mask,dtype=bool)
    if a.shape!=b.shape or a.shape!=valid.shape or s.shape!=a.shape:
        raise ValueError("shape mismatch")
    if not np.array_equal(np.isnan(a),np.isnan(b)):
        raise AssertionError("NaN masks differ")
    if not np.isfinite(a[valid]).all() or not np.isfinite(b[valid]).all():
        raise AssertionError("nonfinite valid residual")
    return float(np.linalg.norm(a[valid]-b[valid])/max(np.linalg.norm(s[valid]),1e-30))
