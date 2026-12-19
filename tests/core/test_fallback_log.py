"""Fallback audit ordering, retry, concurrency and write failure."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from quant_engine.api import OutputStore, Reason, Refusal, Status, frames_identical
from quant_engine.storage import InjectedCrash

from .helpers import _draft, _frame


def _stage_fallback(store, group="signal", snapshot="snap", value=1.0):
    draft = replace(_draft(group, "2020-01-06", snapshot), status=Status.FALLBACK, fallback_depth=1,
                    fallback_reason=Reason.MISSING_PARTITION.value, resolved_di="2020-01-03",
                    origin_data_day="2020-01-02", source_file_days={"carried": ["2020-01-02"]})
    return store.stage_fast(draft, _frame(draft.use_day, value))


def _check_fallback_log(store, expected):
    events = [json.loads(line) for line in (store.root / "fallback.jsonl").read_text().splitlines()]
    assert len(events) == len(expected)
    for event, receipt in zip(events, expected):
        assert event["trigger"] is None  # No requested-day plan at the direct store API.
        for field in ("output_group", "requested_di", "snapshot", "commit_seq", "source_file_days"):
            assert event[field] == getattr(receipt, field)


def test_fallback_log_mixed_batch_and_retry(tmp_path, capfd):
    store = OutputStore(tmp_path / "store")
    first = store.commit(_stage_fallback(store))
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    batch = [_stage_fallback(store, snapshot=s) for s in ("snap", "revision", "revision", "snap")]
    batch.append(store.stage(_draft("healthy", first.use_day), _frame(first.use_day, 2.0)))
    receipts = store.commit_batch(batch)
    err = capfd.readouterr().err
    assert err.count("WARNING | FALLBACK ") == 1 and "snapshot=revision" in err
    assert err.count("FALLBACK reuse count=1") == 1
    _check_fallback_log(store, [first, receipts[1]])

    other = OutputStore(tmp_path / "other")
    independent = other.commit(_stage_fallback(other))
    _check_fallback_log(other, [independent])
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    _check_fallback_log(store, [first, receipts[1]])


@pytest.mark.parametrize("crash_at", ["after_stage", "after_publish"])
def test_fallback_log_only_after_successful_commit(tmp_path, capfd, crash_at):
    store = OutputStore(tmp_path, crash_at=crash_at)
    with pytest.raises(InjectedCrash):
        store.commit(_stage_fallback(store))
    assert not store.receipts() and "FALLBACK" not in capfd.readouterr().err
    recovered = OutputStore(tmp_path)
    first = recovered.commit(_stage_fallback(recovered))
    assert capfd.readouterr().err.count("WARNING | FALLBACK ") == 1
    with pytest.raises(Refusal, match=Reason.CONTENT_CONFLICT.value):
        recovered.commit_batch([_stage_fallback(recovered, "new"), _stage_fallback(recovered, value=5.0)])
    assert "FALLBACK" not in capfd.readouterr().err
    _check_fallback_log(recovered, [first])


def test_fallback_log_concurrent_batches(tmp_path, capfd):
    ready = Barrier(2)

    def publish(group):
        store = OutputStore(tmp_path)
        batch = [_stage_fallback(store), _stage_fallback(store, group)]
        ready.wait(timeout=10)
        return store.commit_batch(batch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(publish, ("left", "right"))
    assert left[0] == right[0]
    err = capfd.readouterr().err
    assert err.count("WARNING | FALLBACK ") == 3 and err.count("FALLBACK reuse count=1") == 1
    store = OutputStore(tmp_path)
    receipts = store.receipts()
    assert sorted(r.output_group for r in receipts) == ["left", "right", "signal"]
    _check_fallback_log(store, receipts)


def test_fallback_log_io_failure_preserves_publication(tmp_path, capfd):
    store = OutputStore(tmp_path)
    (tmp_path / "fallback.jsonl").mkdir()
    receipt = store.commit(_stage_fallback(store))
    err = capfd.readouterr().err
    assert "ERROR | fallback.jsonl" in err and err.count("WARNING | FALLBACK ") == 1
    reopened = OutputStore(tmp_path)
    assert reopened.receipts() == [receipt]
    assert frames_identical(reopened.read(receipt), _frame(receipt.use_day, 1.0))
    assert reopened.commit(_stage_fallback(reopened)) == receipt
    err = capfd.readouterr().err
    assert "FALLBACK reuse count=1" in err and "WARNING" not in err and "ERROR" not in err
