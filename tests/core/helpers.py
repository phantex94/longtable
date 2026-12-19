"""Receipt drafts and frames shared by storage and fallback tests."""
import polars as pl

from quant_engine.api import Receipt, Status


def _draft(group: str, day: str, snapshot: str = "snap", kind: str = "alpha", diag: dict | None = None) -> Receipt:
    return Receipt(output_group=group, use_day=day, requested_di=day, resolved_di=day, origin_data_day=day,
                   status=Status.FRESH, fallback_depth=0, fallback_reason=None, source_file_days={},
                   source_snapshots=[], cutoff=f"{day}T08:30:00+08:00", parents=[], operator_version="op@1",
                   model_ref=None, path=None, row_count=0, commit_seq=0, snapshot=snapshot, release_gate=[],
                   kind=kind, diagnostics=diag or {"binding": {"pad": "x" * 1024}})


def _frame(day: str, val: float) -> pl.DataFrame:
    return pl.DataFrame({"use_day": [day, day], "instrument_id": [1, 2], "v": [val, val + 1.0]})
