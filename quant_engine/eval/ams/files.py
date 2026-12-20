"""Serialize writers and publish complete JSON snapshots on the destination filesystem."""
from __future__ import annotations

import fcntl
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from ...utils.config import ConfigError


@contextmanager
def writer(root: Path):
    descriptor = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def encode(data: dict) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def decode(path: Path, content: bytes | None = None) -> dict:
    """Refuse ambiguous JSON declarations, including duplicate approvals and nonfinite numbers."""
    def mapping(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"duplicate key {name!r}")
            result[name] = value
        return result

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"expected a finite number, got {value}")
        return parsed

    try:
        data = json.loads(path.read_bytes() if content is None else content, object_pairs_hook=mapping,
                          parse_float=number, parse_constant=number)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


@contextmanager
def pending(path: Path, content: bytes):
    temp = path.with_name(f".{path.name}.pending-{os.getpid()}")
    with temp.open("xb") as stream:
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            yield temp
        finally:
            temp.unlink(missing_ok=True)


def publish(path: Path, content: bytes) -> None:
    with pending(path, content) as temp:
        temp.replace(path)
