"""Stage 0. Publish immutable daily Barra bases in an engine-owned input catalog."""
from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ...access import Alpha, AlphaMeta, DataAccess, ReadDecl
from ...catalog import Catalog
from ...owned import ensure_target
from ...planner import Dag, Planner
from ...records import PartitionRef, Reason, Refusal, Status
from ...temporal import Calendar
from .basis import Basis, Policy, legal_axis, prepare_basis

EXPOSURE, WEIGHT, BASIS = "barra/exposure", "barra/weight", "barra/basis"


@dataclass(frozen=True)
class BasisAsset:
    basis: Basis
    exposure_snapshot: str
    weight_snapshot: str
    available_time: datetime
    rcond: float

    def matches(self, ids, x, w) -> bool:
        b = self.basis
        return (np.array_equal(b.axis_ids, ids) and np.array_equal(b.sqrt_w, np.sqrt(w))
                and np.array_equal(b.weighted_x, b.sqrt_w[:, None] * x))


def risk_inputs(exposure, weight):
    """Select the same positive-weight sample for inline and persisted decompositions."""
    x, w = exposure.values[-1], weight.values[-1, :, 0]
    present = exposure.key_coverage[-1] & weight.key_coverage[-1]
    axis = legal_axis(x, w, present, weight_present=weight.key_coverage[-1])
    return axis, x[axis], w[axis]


def _basis_identity(snapshot, partition, exposure, weight, rcond):
    """Qualify catalog-local partition IDs for use in a shared factor cache."""
    return (f"snapshot={snapshot}|basis={partition}|exposure={exposure}"
            f"|weight={weight}|rcond={rcond!r}")


def _table(asset: BasisAsset, day: date) -> pa.Table:
    b = asset.basis
    n = len(b.axis_ids)
    audit = dict(basis_id=b.identity, exposure_snapshot=asset.exposure_snapshot,
                 weight_snapshot=asset.weight_snapshot, available_time=asset.available_time.isoformat(),
                 rcond=asset.rcond, rank=b.rank, route=b.route, ortho_defect=b.ortho_defect,
                 sigma_ratio=b.sigma_ratio, g0=b.g0.tolist(), factors=b.weighted_x.shape[1])
    fields = {"date": pa.array([day] * n, type=pa.date32()), "instrument_id": b.axis_ids,
              "available_time": pa.array([audit["available_time"]] * n, type=pa.string()),
              "sqrt_w": b.sqrt_w, "weighted_x_row_norm": b.weighted_x_row_norm}
    for name, matrix in (("q", b.q), ("weighted_x", b.weighted_x)):
        fields.update({f"{name}_{j:02d}": col for j, col in enumerate(matrix.T)})
    return pa.table(fields, metadata={"barra": json.dumps(audit, allow_nan=False)})


def load_basis(catalog: Catalog, ref: PartitionRef, cutoff: datetime) -> BasisAsset:
    """Load one complete visible partition without refitting or rounding its stored coordinates."""
    chosen, reason = catalog.resolve(BASIS, ref.file_day, cutoff)
    if ref != chosen:
        raise Refusal(reason or Reason.CONTENT_CONFLICT, {"basis": ref.snapshot_id})
    try:
        table = pq.ParquetFile(catalog.path(ref)).read(use_threads=False)
        catalog.read_log.append((ref.snapshot_id, "basis"))
        audit = json.loads(table.schema.metadata[b"barra"])
        rank, p = audit["rank"], audit["factors"]
        ids = table["instrument_id"].to_numpy()
        s = table["sqrt_w"].to_numpy()
        norms = table["weighted_x_row_norm"].to_numpy()
        n = len(ids)
        if not 0 <= rank <= min(n, p) or p <= 0 or p + rank + 5 != table.num_columns:
            raise ValueError("invalid basis dimensions")

        def matrix(name, width):
            if not width:
                return np.empty((n, 0))
            return np.column_stack([table[f"{name}_{j:02d}"].to_numpy() for j in range(width)])

        q, a = matrix("q", rank), matrix("weighted_x", p)
        g0 = np.asarray(audit["g0"], dtype=np.float64).reshape(rank, rank)
        defect = float(audit["ortho_defect"])
        if (audit["basis_id"] != ref.snapshot_id or audit["available_time"] != ref.available_time.isoformat()
                or n != ref.row_count or ids.dtype != np.int64
                or not table["date"].equals(pa.chunked_array([pa.array([ref.file_day] * n, type=pa.date32())]))
                or not table["available_time"].equals(pa.chunked_array([
                    pa.array([audit["available_time"]] * n, type=pa.string())]))
                or not (ids[1:] > ids[:-1]).all() or not (s > 0).all()
                or not all(v.dtype == np.float64 and np.isfinite(v).all() for v in (s, norms, q, a, g0))
                or not np.allclose(q.T @ q, g0, atol=1e-13, rtol=0)
                or not np.allclose(g0, np.eye(rank), atol=1e-10, rtol=0)
                or not np.allclose(np.linalg.norm(a, axis=1), norms, rtol=1e-13, atol=0)
                or not np.isfinite(defect) or defect != np.max(np.abs(g0 - np.eye(rank)), initial=0.0)
                or audit["route"] not in ("SVD", "HIGH_PRECISION", "EXACT_ZERO", "EMPTY_AXIS")
                or (rank == 0 and a.any())):
            raise ValueError("inconsistent daily basis")
        identity = _basis_identity(catalog.snapshot, ref.snapshot_id, audit["exposure_snapshot"],
                                   audit["weight_snapshot"], audit["rcond"])
        basis = Basis(identity, ids, q, s, g0, rank, audit["route"], defect,
                      tuple(audit["sigma_ratio"]), a, norms)
        return BasisAsset(basis, audit["exposure_snapshot"], audit["weight_snapshot"], ref.available_time,
                          audit["rcond"])
    except (OSError, KeyError, TypeError, ValueError, OverflowError, pa.ArrowException) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"basis": ref.snapshot_id, "error": str(exc)}) from exc


def _publish(catalog, plan, ids, x, w, policy) -> str:
    exposure, weight = (need.chosen[0] for need in plan.needs)
    day = exposure.file_day
    if day != weight.file_day or day != plan.data_day:
        raise Refusal(Reason.INVALID_INPUT, {"basis": "exposure and weight require the same unshifted day"})
    if catalog.entries(BASIS, day):
        ref, reason = catalog.resolve(BASIS, day, plan.cutoff)
        if ref is None:
            raise Refusal(reason, {"basis_day": day.isoformat()})
        old = load_basis(catalog, ref, plan.cutoff)
        if (old.exposure_snapshot != exposure.snapshot_id or old.weight_snapshot != weight.snapshot_id
                or old.rcond != policy.rcond or not old.matches(ids, x, w)):
            raise Refusal(Reason.CONTENT_CONFLICT, {"basis": ref.snapshot_id})
        return old.basis.identity

    identity = f"{BASIS}:{day}:r0"
    basis = prepare_basis(ids, x, w, identity, policy)
    asset = BasisAsset(basis, exposure.snapshot_id, weight.snapshot_id, plan.cutoff, policy.rcond)
    folder = ensure_target(catalog.root / BASIS)
    path = folder / f"{day}.parquet"
    line = dict(dataset=BASIS, file_day=day.isoformat(), revision_id="r0", status="committed",
                path=path.relative_to(catalog.root).as_posix(), row_count=len(ids),
                snapshot_id=identity, available_time=plan.cutoff.isoformat())
    table = _table(asset, day)
    if path.exists():
        if not pq.ParquetFile(path).read().equals(table, check_metadata=True):
            raise Refusal(Reason.CONTENT_CONFLICT, {"uncommitted_basis": identity})
    else:
        with path.open("xb") as handle:
            pq.write_table(table, handle)
            handle.flush()
            os.fsync(handle.fileno())
    with (catalog.root / "partitions.jsonl").open("a") as manifest:
        manifest.write(json.dumps(line) + "\n")
        manifest.flush()
        os.fsync(manifest.fileno())
    return _basis_identity(catalog.snapshot, identity, exposure.snapshot_id, weight.snapshot_id, policy.rcond)


def precompute_bases(catalog: Catalog, calendar: Calendar, start: date, end: date, *,
                     p: int, policy: Policy = Policy()) -> list[str]:
    """Persist inclusive risk days at the next session's cutoff and return their qualified basis identities."""
    if start > end or p < 1 or catalog.registry[BASIS].di_shift_back_days != 1:
        raise ValueError("expected ordered dates, positive p and a one-session basis shift")
    factors = tuple(f"x_{k:02d}" for k in range(p))
    reads = (ReadDecl(EXPOSURE, factors), ReadDecl(WEIGHT, ("w",)))
    spec = Alpha(AlphaMeta("prepare_barra", "1", "L1", ("sqrt_w",), reads)).spec(catalog.registry)
    root = ensure_target(catalog.root)
    published = []
    with (root / "basis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog.refresh()
        access = DataAccess(catalog, calendar)
        planner = Planner(catalog, calendar, Dag((spec,)))
        try:
            for day in calendar.sessions_between(start, end):
                plan = planner.resolve_one(spec.name, calendar.next_td(day))
                if plan.status != Status.FRESH:
                    raise Refusal(plan.fallback_reason, {"basis_day": day.isoformat()})
                ctx = access.context(plan, spec)
                exposure, weight = ctx.align(*(ctx.read(r.source, fields=r.fields) for r in reads), coverage="union")
                axis, x, w = risk_inputs(exposure, weight)
                published.append(_publish(catalog, plan, ctx.axis.ids[axis], x, w, policy))
        finally:
            catalog.refresh()
    return published
