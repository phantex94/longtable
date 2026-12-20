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

from ...access import Alpha, AlphaMeta, DataAccess, FamilyRegistry, ReadDecl
from ...catalog import Catalog
from ...owned import ensure_target
from ...planner import Dag, Planner
from ...records import BarraRegionSpec, PartitionRef, Reason, Refusal, RegionSpec, Status
from ...temporal import Calendar
from ...utils.config import resolve_region
from .basis import Basis, Policy, legal_axis, prepare_basis

EXPOSURE, WEIGHT, BASIS = "barra/exposure", "barra/weight", "barra/basis"


def risk_model(spec: RegionSpec | None, p: int | None) -> BarraRegionSpec:
    """Use positional columns only for a synthetic profile with an explicit width."""
    if spec:
        if p is not None and (type(p) is not int or p != spec.barra.factor_count):
            raise Refusal(Reason.INVALID_INPUT, {**spec.trace, "requested_factor_count": p})
        return spec.barra
    if type(p) is not int or p < 1:
        raise ValueError("a positive p is required for DEFAULT")
    return BarraRegionSpec("DEFAULT", p, tuple(f"x_{k:02d}" for k in range(p)), EXPOSURE, WEIGHT, BASIS)


def risk_reads(model: BarraRegionSpec) -> tuple[ReadDecl, ReadDecl]:
    return ReadDecl(model.exposure_family, model.factors), ReadDecl(model.weight_family, ("w",))


def check_risk_families(registry: FamilyRegistry, spec: RegionSpec) -> None:
    """Validate declarations before Stage 0 or an inline L1 can select a partition."""
    model = spec.barra
    for name in (model.exposure_family, model.weight_family):
        registry.require_region(name, spec.region)
        if registry[name].di_shift_back_days != 0:
            raise Refusal(Reason.INVALID_INPUT, {**spec.trace, "unshifted_risk_required": name})
    fields = registry[model.exposure_family].fields
    if fields is not None and tuple(fields) != model.factors:
        raise Refusal(Reason.INVALID_INPUT, {**spec.trace, "barra": "family factor columns mismatch"})
    if model.basis_family in registry:
        registry.require_region(model.basis_family, spec.region)


def check_exposure(catalog: Catalog, ref: PartitionRef, spec: RegionSpec) -> None:
    """Check all physical value columns before accepting a projected exposure array."""
    family = catalog.registry[spec.barra.exposure_family]
    keys = {*family.key, family.known_at, "revision_id"}
    columns = tuple(c for c in catalog.columns(ref) if c not in keys)
    if columns != spec.barra.factors:
        raise Refusal(Reason.INVALID_INPUT, {**spec.trace, "exposure": ref.snapshot_id, "factor_columns": columns})


def model_identity(spec: RegionSpec | None, p: int) -> str:
    region, model = (spec.region, spec.barra.model_id) if spec else ("DEFAULT", "DEFAULT")
    return f"region={region}|model_id={model}|factor_count={p}"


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


def _basis_identity(snapshot, partition, exposure, weight, rcond, spec, p):
    """Qualify catalog-local partition IDs for use in a shared factor cache."""
    return (f"snapshot={snapshot}|basis={partition}|exposure={exposure}"
            f"|weight={weight}|rcond={rcond!r}|{model_identity(spec, p)}")


def _table(asset: BasisAsset, day: date, spec: RegionSpec | None) -> pa.Table:
    b = asset.basis
    n = len(b.axis_ids)
    audit = dict(basis_id=b.identity, exposure_snapshot=asset.exposure_snapshot,
                 weight_snapshot=asset.weight_snapshot, available_time=asset.available_time.isoformat(),
                 rcond=asset.rcond, rank=b.rank, route=b.route, ortho_defect=b.ortho_defect,
                 sigma_ratio=b.sigma_ratio, g0=b.g0.tolist(), factors=b.weighted_x.shape[1])
    if spec:
        audit.update(spec.trace, factor_names=spec.barra.factors)
    fields = {"date": pa.array([day] * n, type=pa.date32()), "instrument_id": b.axis_ids,
              "available_time": pa.array([audit["available_time"]] * n, type=pa.string()),
              "sqrt_w": b.sqrt_w, "weighted_x_row_norm": b.weighted_x_row_norm}
    fields.update({f"q_{j:02d}": col for j, col in enumerate(b.q.T)})
    fields.update(zip(_design_columns(spec, b.weighted_x.shape[1]), b.weighted_x.T, strict=True))
    return pa.table(fields, metadata={"barra": json.dumps(audit, allow_nan=False)})


def _design_columns(spec: RegionSpec | None, p: int) -> tuple[str, ...]:
    names = spec.barra.factors if spec else (f"{j:02d}" for j in range(p))
    return tuple(f"weighted_x_{name}" for name in names)


def load_basis(catalog: Catalog, ref: PartitionRef, cutoff: datetime, *, region: str = "DEFAULT",
               region_spec: RegionSpec | None = None, verify_math: bool = False) -> BasisAsset:
    """Load one complete visible partition without refitting or rounding its stored coordinates."""
    spec = resolve_region(region, region_spec)
    family = spec.barra.basis_family if spec else BASIS
    catalog.registry.require_region(family, spec.region if spec else "DEFAULT")
    if ref.dataset != family:
        raise Refusal(Reason.INVALID_INPUT, {"basis_family": ref.dataset, "expected": family})
    chosen, reason = catalog.resolve(family, ref.file_day, cutoff)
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
        if (type(rank) is not int or type(p) is not int or not 0 <= rank <= min(n, p)
                or p <= 0 or p + rank + 5 != table.num_columns):
            raise ValueError("invalid basis dimensions")
        if spec and (p != spec.barra.factor_count or any(audit.get(k) != v for k, v in spec.trace.items())
                     or audit.get("factor_names") != list(spec.barra.factors)):
            raise ValueError("basis region, model or factors mismatch")
        if not spec and audit.get("region", "DEFAULT") != "DEFAULT":
            raise ValueError("regional basis requires a region binding")
        design = _design_columns(spec, p)
        if tuple(table.column_names[-p:]) != design:
            raise ValueError("basis factor columns mismatch")
        q = np.column_stack([table[f"q_{j:02d}"].to_numpy() for j in range(rank)]) if rank else np.empty((n, 0))
        a = np.column_stack([table[c].to_numpy() for c in design])
        g0 = np.asarray(audit["g0"], dtype=np.float64).reshape(rank, rank)
        defect = float(audit["ortho_defect"])
        if (audit["basis_id"] != ref.snapshot_id or audit["available_time"] != ref.available_time.isoformat()
                or n != ref.row_count or ids.dtype != np.int64
                or s.shape != (n,) or norms.shape != (n,) or q.shape != (n, rank) or a.shape != (n, p)
                or audit["route"] not in ("SVD", "HIGH_PRECISION", "EXACT_ZERO", "EMPTY_AXIS")):
            raise ValueError("inconsistent daily basis")
        if verify_math and (
                not table["date"].equals(pa.chunked_array([pa.array([ref.file_day] * n, type=pa.date32())]))
                or not table["available_time"].equals(pa.chunked_array([
                    pa.array([audit["available_time"]] * n, type=pa.string())]))
                or not (ids[1:] > ids[:-1]).all() or not (s > 0).all()
                or not all(v.dtype == np.float64 and np.isfinite(v).all() for v in (s, norms, q, a, g0))
                or not np.allclose(q.T @ q, g0, atol=1e-13, rtol=0)
                or not np.allclose(g0, np.eye(rank), atol=1e-10, rtol=0)
                or not np.allclose(np.linalg.norm(a, axis=1), norms, rtol=1e-13, atol=0)
                or not np.isfinite(defect) or defect != np.max(np.abs(g0 - np.eye(rank)), initial=0.0)
                or (rank == 0 and a.any())):
            raise ValueError("inconsistent daily basis")
        identity = _basis_identity(catalog.snapshot, ref.snapshot_id, audit["exposure_snapshot"],
                                   audit["weight_snapshot"], audit["rcond"], spec, p)
        basis = Basis(identity, ids, q, s, g0, rank, audit["route"], defect,
                      tuple(audit["sigma_ratio"]), a, norms)
        return BasisAsset(basis, audit["exposure_snapshot"], audit["weight_snapshot"], ref.available_time,
                          audit["rcond"])
    except (OSError, KeyError, TypeError, ValueError, OverflowError, pa.ArrowException) as exc:
        raise Refusal(Reason.INVALID_INPUT, {"basis": ref.snapshot_id, "error": str(exc)}) from exc


def _publish(catalog, plan, ids, x, w, policy, spec) -> str:
    exposure, weight = (need.chosen[0] for need in plan.needs)
    day = exposure.file_day
    if day != weight.file_day or day != plan.data_day:
        raise Refusal(Reason.INVALID_INPUT, {"basis": "exposure and weight require the same unshifted day"})
    family = spec.barra.basis_family if spec else BASIS
    if catalog.entries(family, day):
        ref, reason = catalog.resolve(family, day, plan.cutoff)
        if ref is None:
            raise Refusal(reason, {"basis_day": day.isoformat()})
        old = load_basis(catalog, ref, plan.cutoff, region_spec=spec, verify_math=True)
        if (old.exposure_snapshot != exposure.snapshot_id or old.weight_snapshot != weight.snapshot_id
                or old.rcond != policy.rcond or not old.matches(ids, x, w)):
            raise Refusal(Reason.CONTENT_CONFLICT, {"basis": ref.snapshot_id})
        return old.basis.identity

    identity = f"{family}:{day}:r0"
    basis = prepare_basis(ids, x, w, identity, policy)
    asset = BasisAsset(basis, exposure.snapshot_id, weight.snapshot_id, plan.cutoff, policy.rcond)
    folder = ensure_target(catalog.root / family)
    path = folder / f"{day}.parquet"
    line = dict(dataset=family, file_day=day.isoformat(), revision_id="r0", status="committed",
                path=path.relative_to(catalog.root).as_posix(), row_count=len(ids),
                snapshot_id=identity, available_time=plan.cutoff.isoformat())
    table = _table(asset, day, spec)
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
    return _basis_identity(catalog.snapshot, identity, exposure.snapshot_id, weight.snapshot_id, policy.rcond,
                           spec, x.shape[1])


def precompute_bases(catalog: Catalog, calendar: Calendar, start: date, end: date, *,
                     p: int | None = None, policy: Policy = Policy(), region: str = "DEFAULT",
                     region_spec: RegionSpec | None = None) -> list[str]:
    """Persist inclusive risk days at the next session's cutoff and return their qualified basis identities."""
    market = resolve_region(region, region_spec)
    model = risk_model(market, p)
    region = market.region if market else "DEFAULT"
    calendar = calendar.for_region(market)
    catalog.registry.require_region(model.basis_family, region)
    if start > end or catalog.registry[model.basis_family].di_shift_back_days != 1:
        raise ValueError("expected ordered dates, positive p and a one-session basis shift")
    if market:
        check_risk_families(catalog.registry, market)
    reads = risk_reads(model)
    spec = Alpha(AlphaMeta("prepare_barra", "1", "L1", ("sqrt_w",), reads, region=region)).spec(catalog.registry)
    root = ensure_target(catalog.root)
    published = []
    with (root / "basis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog.refresh()
        access = DataAccess(catalog, calendar, region_spec=market)
        planner = Planner(catalog, calendar, Dag((spec,)))
        try:
            for day in calendar.sessions_between(start, end):
                plan = planner.resolve_one(spec.name, calendar.next_td(day))
                if plan.status != Status.FRESH:
                    raise Refusal(plan.fallback_reason, {"basis_day": day.isoformat()})
                if market:
                    check_exposure(catalog, plan.needs[0].chosen[0], market)
                ctx = access.context(plan, spec)
                exposure, weight = ctx.align(*(ctx.read(r.source, fields=r.fields) for r in reads), coverage="union")
                axis, x, w = risk_inputs(exposure, weight)
                published.append(_publish(catalog, plan, ctx.axis.ids[axis], x, w, policy, market))
        finally:
            catalog.refresh()
    return published
