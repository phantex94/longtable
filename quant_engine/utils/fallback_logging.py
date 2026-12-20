"""Commit-time fallback events and operation-scoped reuse summaries."""
from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from ..records import DayPlan, Reason, Receipt, Status


class _StderrHandler(logging.StreamHandler):
    """Resolve sys.stderr dynamically so capture harnesses (capsys/capfd) see emitted lines."""

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _value):
        pass


class _UtcFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return datetime.fromtimestamp(record.created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


_log = logging.getLogger("quant_engine.fallback")
_log.setLevel(logging.INFO)
_log.propagate = False
if not _log.handlers:
    _handler = _StderrHandler()
    _handler.setFormatter(_UtcFormatter("%(asctime)s | %(levelname)s | %(message)s"))
    _log.addHandler(_handler)


@dataclass
class _Counts:
    new: set[tuple[Path, str]] = field(default_factory=set)
    reused: set[tuple[Path, str]] = field(default_factory=set)


_current: ContextVar[_Counts | None] = ContextVar("fallback_counts", default=None)


@contextmanager
def operation():
    """Summarize verified reuse once, excluding outputs committed within this call."""
    active = _current.get()
    if active is not None:
        yield active
        return
    counts = _Counts()
    token = _current.set(counts)
    try:
        yield counts
        count = len(counts.reused - counts.new)
        if count:
            _log.info("FALLBACK reuse count=%s", count)
    finally:
        _current.reset(token)


def worker(fn):
    """Send private accounting alongside a worker result, even for synchronous Dask."""
    @wraps(fn)
    def collect(*args, **kwargs):
        counts = _Counts()
        token = _current.set(counts)
        try:
            return fn(*args, **kwargs), counts
        finally:
            _current.reset(token)
    return collect


def gather(results):
    """Merge worker keys into the driver operation and restore original result shapes."""
    with operation() as counts:
        values = []
        for result, part in results:
            counts.new.update(part.new)
            counts.reused.update(part.reused)
            values.append(result)
        return values


def reused(root: Path, receipt: Receipt) -> None:
    if receipt.kind == "alpha" and receipt.status == Status.FALLBACK:
        with operation() as counts:
            counts.reused.add((root.resolve(), receipt.key))


def trigger(plan: DayPlan) -> dict:
    sources = []
    for need in plan.needs:
        if need.ready:
            continue
        days = [day.isoformat() for day in need.file_days]
        # Daily window resolution stops at the first unavailable file.
        failed_day = days[len(need.chosen)] if len(need.chosen) < len(days) else None
        sources.append({"dataset": need.spec.dataset, "file_days": days,
                        "failed_file_day": failed_day, "reason": need.reason})
    parents = [{"output_group": p.alpha, "status": p.status, "reason": p.fallback_reason}
               for p in plan.parents if p.status != Status.FRESH]
    result: dict = {"sources": sources, "parents": parents}
    if plan.fallback_reason == Reason.MODEL_NOT_READY:
        result["model"] = plan.fallback_reason
    return result


def _warning(event: dict) -> str:
    fields = ("output_group", "requested_di", "resolved_di", "fallback_depth", "fallback_reason",
              "snapshot", "commit_seq", "model_ref", "origin_data_day", "region", "model_id", "factor_count")
    message = " ".join(f"{key}={event[key]}" for key in fields if event[key] is not None)
    cause = event["trigger"]
    if cause is None:
        message += " trigger=unknown"
        cause = {}
    for source in cause.get("sources", ()):
        message += f" source={source['dataset']}@{source['failed_file_day'] or '?'}({source['reason']})"
    for parent in cause.get("parents", ()):
        message += f" parent={parent['output_group']}({parent['status']})"
    return message.replace("\n", "\\n").replace("\r", "\\r")


def published(root: Path, receipt: Receipt, trigger: dict | None) -> None:
    """Called under the store lock only after the unique receipt is durable."""
    if receipt.kind != "alpha" or receipt.status != Status.FALLBACK:
        return
    counts = _current.get()
    if counts is not None:
        counts.new.add((root.resolve(), receipt.key))
    event = {
        "region": receipt.region, "model_id": receipt.model_id, "factor_count": receipt.factor_count,
        "output_group": receipt.output_group, "requested_di": receipt.requested_di,
        "resolved_di": receipt.resolved_di, "fallback_depth": receipt.fallback_depth,
        "fallback_reason": receipt.fallback_reason, "snapshot": receipt.snapshot,
        "commit_seq": receipt.commit_seq, "model_ref": receipt.model_ref,
        "timestamp": datetime.now(timezone.utc).isoformat(), "trigger": trigger,
        "origin_data_day": receipt.origin_data_day, "source_file_days": receipt.source_file_days,
        "source_snapshots": receipt.source_snapshots, "parents": receipt.parents,
    }
    _log.warning("FALLBACK %s", _warning(event))
    try:
        with (root / "fallback.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    except (OSError, ValueError, TypeError) as exc:
        _log.error("fallback.jsonl append failed for %s in %s: %s", receipt.key, root, exc)
