"""Disposable in-process caches of one run / shard / worker (LT-003 §6).

Losing an entry costs time, never correctness: every key names the
authoritative snapshot and layout it was built from, and nothing is persisted.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


def _nbytes(value: Any, seen: set[int]) -> int:
    if isinstance(value, np.ndarray):
        key = id(value)
        if key in seen:
            return 0
        seen.add(key)
        return int(value.nbytes)
    if isinstance(value, (tuple, list)):
        return sum(_nbytes(v, seen) for v in value)
    if isinstance(value, dict):
        return sum(_nbytes(v, seen) for v in value.values())
    if hasattr(value, "__dataclass_fields__"):
        return sum(_nbytes(getattr(value, f), seen) for f in value.__dataclass_fields__)
    return 0


def nbytes_of(value: Any) -> int:
    """Approximate held bytes of arrays, tuples and dataclasses of arrays (deduplicating shared arrays)."""
    return _nbytes(value, set())


@dataclass
class RingStats:
    hits: int = 0
    misses: int = 0
    builds: int = 0
    evictions: int = 0
    rebuilds: int = 0          # builds of a key that was held before and evicted or invalidated
    held_bytes: int = 0
    peak_bytes: int = 0


@dataclass
class Ring:
    """LRU cache with a byte budget and bounded eviction history; budget 0 disables holding."""
    name: str
    budget_bytes: int
    evicted_limit: int = 4096
    stats: RingStats = field(default_factory=RingStats)
    _items: OrderedDict = field(default_factory=OrderedDict)
    _sizes: dict = field(default_factory=dict)
    _evicted: OrderedDict = field(default_factory=OrderedDict)

    def _remember_evicted(self, key: tuple) -> None:
        if self.evicted_limit <= 0:
            return
        self._evicted[key] = None
        self._evicted.move_to_end(key)
        while len(self._evicted) > self.evicted_limit:
            self._evicted.popitem(last=False)

    def get(self, key: tuple, build: Callable[[], Any], *, valid: Callable[[Any], bool] | None = None) -> Any:
        if key in self._items and (valid is None or valid(self._items[key])):
            self._items.move_to_end(key)
            self.stats.hits += 1
            return self._items[key]
        self.stats.misses += 1
        value = build()
        self.stats.builds += 1
        if key in self._items or key in self._evicted:
            self.stats.rebuilds += 1
        self.put(key, value)
        return value

    def peek(self, key: tuple) -> Any | None:
        """Held value or None; refreshes recency, counts nothing (callers count their own hits)."""
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: tuple, value: Any) -> None:
        size = nbytes_of(value)
        if self.budget_bytes <= 0 or size > self.budget_bytes:
            self._remember_evicted(key)
            return
        self._evicted.pop(key, None)
        if key in self._items:
            self.stats.held_bytes -= self._sizes[key]
        self._items[key] = value
        self._items.move_to_end(key)
        self._sizes[key] = size
        self.stats.held_bytes += size
        while self.stats.held_bytes > self.budget_bytes:
            old, _ = self._items.popitem(last=False)
            self.stats.held_bytes -= self._sizes.pop(old)
            self.stats.evictions += 1
            self._remember_evicted(old)
        self.stats.peak_bytes = max(self.stats.peak_bytes, self.stats.held_bytes)

    @property
    def remaining_bytes(self) -> int:
        """Free byte headroom before the next insertion would evict an entry."""
        return max(0, self.budget_bytes - self.stats.held_bytes)

    def size_of(self, key: tuple) -> int:
        """Held byte size of `key`, or 0 if absent."""
        return self._sizes.get(key, 0)

    def clear(self) -> None:
        """Drop cached snapshots without resetting cumulative counters."""
        self._items.clear()
        self._sizes.clear()
        self.stats.held_bytes = 0

    def __contains__(self, key: tuple) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)
