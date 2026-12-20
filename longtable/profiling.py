"""Exclusive wall-time sections: a nested section's time is subtracted from its parent.

One Stopwatch is shared by an Engine's catalog, planner and store, so the
stage totals of one run add up to the measured wall time minus untimed glue.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter


class Stopwatch:
    """Exclusive milliseconds and call counts per named section."""

    def __init__(self):
        self.ms: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._children: list[float] = []

    @contextmanager
    def section(self, name: str):
        start = perf_counter()
        self._children.append(0.0)
        try:
            yield
        finally:
            nested = self._children.pop()
            total = perf_counter() - start
            self.ms[name] += (total - nested) * 1e3
            self.calls[name] += 1
            if self._children:
                self._children[-1] += total

    def snapshot(self) -> dict[str, float]:
        return dict(self.ms)

    def since(self, before: dict[str, float]) -> dict[str, float]:
        """Per-section ms accumulated after `before` (a snapshot)."""
        return {k: v - before.get(k, 0.0) for k, v in self.ms.items() if v - before.get(k, 0.0) > 0}

    def reset(self) -> None:
        self.ms.clear()
        self.calls.clear()
