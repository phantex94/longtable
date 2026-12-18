"""Folders the engine creates carry a marker; only those (or empty folders) may ever be cleared.

A user path given as a fixture, store or --out folder is never deleted unless the engine made it.
"""
from __future__ import annotations

import shutil
from pathlib import Path

MARKER = ".quant_engine_owned"


class NotOwned(RuntimeError):
    """Refusal to clear a non-empty folder the engine did not create."""


def owned(path: Path) -> bool:
    return (Path(path) / MARKER).is_file()


def clear(path: Path) -> None:
    """Remove `path` if it is absent, an empty folder or an engine-made folder; refuse anything else."""
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        raise NotOwned(f"refusing to delete symlink {path}: not created by quant_engine")
    if path.is_dir() and owned(path):
        shutil.rmtree(path)
        return
    if path.is_dir() and not any(path.iterdir()):
        path.rmdir()
        return
    raise NotOwned(f"refusing to delete {path}: not created by quant_engine (no {MARKER}) and not empty")


def ensure_target(path: Path) -> Path:
    """Create (or accept) an empty or already engine-owned target folder; refuse non-empty unowned paths."""
    path = Path(path)
    if path.is_symlink():
        raise NotOwned(f"refusing to write into symlink {path}: not owned by quant_engine")
    if path.exists():
        if not path.is_dir():
            raise NotOwned(f"refusing to use {path}: exists and is not a directory")
        if not owned(path) and any(path.iterdir()):
            raise NotOwned(f"refusing to write into {path}: non-empty and not created by quant_engine (no {MARKER})")
    else:
        path.mkdir(parents=True)
    mark(path)
    return path


def fresh(path: Path) -> Path:
    """An empty engine-made folder at `path` (an existing one must be engine-made or empty)."""
    path = Path(path)
    clear(path)
    path.mkdir(parents=True)
    mark(path)
    return path


def mark(path: Path) -> Path:
    """Record that the engine made `path` (after a generator that needs an empty target wrote into it)."""
    path = Path(path)
    if path.is_dir():
        (path / MARKER).write_text("created by quant_engine; safe to delete\n")
    return path
