"""TC04 multi-value case (LTQE-5): analyst EPS forecasts as a segmented block (see README.md)."""
from .alphas import ALPHAS_DIR, load_multivalue_alpha, load_multivalue_alphas, trimmed_mean

__all__ = ["ALPHAS_DIR", "load_multivalue_alpha", "load_multivalue_alphas", "trimmed_mean"]
