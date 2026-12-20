"""Inspect a single PIT window without running an operator or publishing output."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

from ..catalog import Catalog
from ..planner import Dag, Planner, resolve_day, validate_sources
from ..records import DayPlan, Reason, Refusal, Status
from ..storage import OutputStore
from ..temporal import Calendar
from ..utils.config import resolve_region
from .alpha import Alpha, load_alpha
from .context import AlphaContext, DataAccess, FrameInput
from .dataset import BaseDataset
from .family import FamilyRegistry


def _option(cfg, name, default=None):
    return cfg.get(name, default) if isinstance(cfg, Mapping) else getattr(cfg, name, default)


def fixture_access(cfg_or_fixture, *, snapshot=None, raw_budget_mb=512.0, region=None) -> DataAccess:
    """Open a fixture path or a configuration with fixture, families and snapshot."""
    data = _option(cfg_or_fixture, "dataset", cfg_or_fixture)
    if isinstance(data, BaseDataset):
        if region not in (None, data.region_spec.region) or snapshot not in (None, data.dataset_id):
            raise Refusal(Reason.INVALID_INPUT, {"dataset": data.dataset_id, "region": data.region_spec.region})
        return DataAccess(data.catalog, data.calendar, raw_budget_mb=raw_budget_mb, region_spec=data.region_spec)
    root = Path(_option(cfg_or_fixture, "fixture", cfg_or_fixture))
    spec = resolve_region(_option(cfg_or_fixture, "region", region or "DEFAULT"), _option(cfg_or_fixture, "region_spec"))
    bound = spec.region if spec else "DEFAULT"
    if region is not None and region != bound:
        raise Refusal(Reason.INVALID_INPUT, {"region": bound, "alpha_region": region})
    registry = FamilyRegistry.load(_option(cfg_or_fixture, "families") or root / "families")
    catalog = Catalog(root, registry, snapshot=snapshot or _option(cfg_or_fixture, "snapshot"))
    calendar = Calendar.from_json(root / (spec.calendar if spec else "calendar.json"))
    return DataAccess(catalog, calendar, raw_budget_mb=raw_budget_mb, region_spec=spec)


class _InteractiveContext(AlphaContext):
    """Own the private access rings and any parent frames for a REPL session."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release the private cache and frame references even if the REPL retains ctx."""
        self.access = None
        self._layouts.clear()
        self._frames.clear()
        self._frame_ids.clear()
        self._inputs.clear()
        self._rows = None


def _from_parents(access, store, alpha, day):
    """Use only FRESH committed parents at the same DI and snapshot."""
    meta = alpha.meta
    if store is None:
        raise ValueError(f"{meta.level} requires a store of committed parent outputs")
    if not isinstance(store, OutputStore):
        store = OutputStore(store)
    store.require_region(meta.region)
    frames = []
    parents = []
    cutoff = access.calendar.cutoff(day)
    origin = None
    expected_level = "L1" if meta.level == "L2" else "L2"
    for name in meta.parents:
        rec = store.receipt(name, day.isoformat(), access.catalog.snapshot)
        if rec is None or rec.status != Status.FRESH:
            raise Refusal(Reason.PARENT_DEGRADED, {"parent": name, "day": day.isoformat()})
        level = rec.diagnostics.get("binding", {}).get("level")
        if access.region_spec:
            access.region_spec.check_receipt(rec)
        if (rec.cutoff != cutoff.isoformat() or level != expected_level
                or not rec.origin_data_day or (origin and rec.origin_data_day != origin)):
            raise Refusal(Reason.CONTENT_CONFLICT, {"parent": rec.key})
        origin = rec.origin_data_day
        fields = meta.parent_fields(name)
        frames.append(FrameInput(name, store.read(rec, columns=fields), rec.key, fields))
        parents.append(DayPlan(day, day, rec.status, name, level, date.fromisoformat(origin), cutoff,
                               (), (), 0, None, rec.snapshot, effective=True))
    spec = alpha.spec(access.registry)
    validate_sources(spec)
    planner = Planner(access.catalog, access.calendar, Dag(()))
    plan = planner.plan_inputs(spec, day, tuple(parents))
    if plan.status != Status.FRESH:
        raise Refusal(plan.fallback_reason, {"alpha": meta.name, "day": day.isoformat(), "status": plan.status})
    return _InteractiveContext(access, access.inputs_of(plan), frames, cutoff, plan.data_day, meta, plan=plan)


def open_context(cfg_or_fixture, alpha: Alpha | Path | str, day: date | str, *,
                 snapshot=None, raw_budget_mb=512.0) -> AlphaContext:
    """Open a live AlphaContext for one use day, directly or as a context manager."""
    if isinstance(alpha, (Path, str)):
        spec = _option(_option(cfg_or_fixture, "dataset") or cfg_or_fixture, "region_spec")
        alpha = load_alpha(alpha, region=_option(cfg_or_fixture, "region", spec))
    if isinstance(day, str):
        day = date.fromisoformat(day)
    meta = alpha.meta
    access = fixture_access(cfg_or_fixture, snapshot=snapshot, raw_budget_mb=raw_budget_mb, region=meta.region)
    if meta.level == "L1":
        plan = resolve_day(day, alpha.spec(access.registry), access.catalog, access.calendar)
        if plan.status != Status.FRESH:
            raise Refusal(plan.fallback_reason, {"alpha": meta.name, "day": day.isoformat(), "status": plan.status})
        axis = access.share_day_axis(day, [plan], metas=[meta])
        ctx = _InteractiveContext(access, access.inputs_of(plan), [], plan.cutoff, plan.data_day, meta,
                                  shared_axis=axis, plan=plan)
    else:
        ctx = _from_parents(access, _option(cfg_or_fixture, "store"), alpha, day)
    ctx.params = dict(meta.params)
    return ctx
