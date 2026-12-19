"""Process memory, thread settings and reproducibility metadata."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import resource
import shutil
import subprocess
import sys

from .config import ROOT

STAGES = ("open", "prepare", "plan", "preflight", "read", "align", "kernel", "frame", "write", "verify", "commit", "fsync",
          "receipt_index", "output_read")
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "POLARS_MAX_THREADS", "NUMEXPR_NUM_THREADS")
PACKAGES = ("numpy", "polars", "pyarrow", "dask", "scipy", "pytest", "psutil", "threadpoolctl")
BENCH_PACKAGES = ("numpy", "polars", "pyarrow", "dask", "distributed", "scipy", "mpmath", "pyyaml", "psutil")


def peak_rss_mb() -> float:
    """Peak resident set of this process (ru_maxrss: bytes on macOS, KiB on Linux)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 2**10


def children_peak_rss_mb() -> float:
    """Peak resident set of the largest terminated child process (ru_maxrss)."""
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 2**10


def current_rss_mb() -> float:
    """Live resident set of this process right now (MB)."""
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def cluster_aggregate_rss_mb(client) -> float:
    """Simultaneous live resident set of driver + every active Dask worker process (MB)."""
    workers = client.run(current_rss_mb)
    return current_rss_mb() + sum(float(v) for v in workers.values())


def current_or_peak_rss_mb() -> float:
    try:
        return current_rss_mb()
    except Exception:
        return peak_rss_mb()


def blas_env(threads: int) -> dict:
    return {k: str(threads) for k in BLAS_ENV}


def current_thread_env() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in BLAS_ENV}


def _versions(packages=PACKAGES) -> dict[str, str | None]:
    out = {}
    for name in packages:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment(*, packages=BENCH_PACKAGES) -> dict:
    import psutil
    from threadpoolctl import threadpool_info
    return {"os": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "cpu": platform.processor(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1), "versions": _versions(packages),
            "blas": [p.get("internal_api") for p in threadpool_info()], "threadpools": threadpool_info()}


def _environment() -> dict:
    """Preserve the core acceptance manifest's package list and worker fields."""
    info = environment(packages=PACKAGES)
    info.pop("cpu")
    return {**info, "worker_threads": None}


def _git_revision() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() or None
