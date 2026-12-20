"""Daily receipt encoding and hydration. The public Receipt retains expanded provenance."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Callable

from ..records import DayPlan, Reason, Receipt, Refusal, Status, semantic_version
from .specs import SpecLedger, legacy_binding, static_binding
from .windows import pack_windows, unpack_windows


def _origin_windows(plan: DayPlan):
    """A parent computed only in memory has no commit to reference."""
    for parent in plan.parents:
        yield from _origin_windows(parent)
    if plan.needs:
        yield pack_windows(plan.source_file_days(), plan.source_snapshots())


def _inputs(parent: Receipt) -> list[str]:
    return parent.diagnostics["binding"].get("origin_inputs", parent.source_snapshots)


def _check_parent(child: Receipt, parent: Receipt, dependency: dict, ref: dict) -> None:
    if (parent.kind != "alpha" or parent.snapshot != child.snapshot or parent.region != child.region
            or parent.output_group != ref["output_group"] or parent.use_day != ref["use_day"]
            or parent.status != ref["status"] or parent.commit_seq != ref["commit_seq"]
            or semantic_version(parent.operator_version) != dependency["version"]
            or static_binding(parent) != dependency["binding"]):
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": child.key, "parent": ref})


def _parent_refs(rec: Receipt, origin: DayPlan | None, lookup: Callable) -> list[dict]:
    binding = rec.diagnostics["binding"]
    refs, inputs = [], []
    for i, label in enumerate(rec.parents):
        name, day, status = label.rsplit(":", 2)
        if rec.resolved_di:
            day, status = rec.resolved_di, Status.FRESH
        dependency = binding["dependencies"][name]
        parent = lookup(name, day, rec.snapshot, dependency["binding"].get("decomp_mode"))
        ref = dict(output_group=name, use_day=day, status=status, commit_seq=None)
        if parent:
            ref["commit_seq"] = parent.commit_seq
            _check_parent(rec, parent, dependency, ref)
            if rec.resolved_di:
                inputs.extend(_inputs(parent))
        elif rec.resolved_di:
            if origin is None:
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": rec.key, "unresolved_parent": name})
            ref["windows"] = list(_origin_windows(origin.parents[i]))
            for windows in ref["windows"]:
                inputs.extend(unpack_windows(windows)[1])
        refs.append(ref)
    if rec.resolved_di and inputs + rec.source_snapshots != binding["origin_inputs"]:
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": rec.key, "conflict": "parent inputs"})
    return refs


def encode_receipt(rec: Receipt, origin: DayPlan | None, lookup: Callable) -> bytes:
    """Serialize a managed alpha with only its spec reference and day-specific evidence."""
    row = dict(vars(rec))
    if rec.spec_ref is not None:
        row["diagnostics"] = {k: v for k, v in rec.diagnostics.items() if k != "binding"}
        if any(len(days) > 4 for days in rec.source_file_days.values()):
            row["windows"] = pack_windows(row.pop("source_file_days"), row.pop("source_snapshots"))
        if rec.parents:
            row["parent_refs"] = _parent_refs(rec, origin, lookup)
            if rec.status != Status.FALLBACK:
                del row["parents"]
    else:
        del row["spec_ref"], row["decomp_mode"]
    return (json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n").encode("utf8")


def _parent_inputs(rec: Receipt, binding: dict, refs: list[dict], by_seq: Callable) -> list[str]:
    inputs = []
    for name, ref in zip(binding["parents"], refs, strict=True):
        seq = ref["commit_seq"]
        if (ref["output_group"] != name or ref["use_day"] != (rec.resolved_di or rec.use_day)
                or (rec.resolved_di and ref["status"] != Status.FRESH)):
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": rec.key, "parent": ref})
        if seq is not None:
            if type(seq) is not int or not 0 < seq < rec.commit_seq or "windows" in ref:
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": rec.key, "parent_seq": seq})
            parent = by_seq(seq)
            _check_parent(rec, parent, binding["dependencies"][name], ref)
            if rec.resolved_di:
                inputs.extend(_inputs(parent))
        elif rec.resolved_di:
            for windows in ref["windows"]:
                inputs.extend(unpack_windows(windows)[1])
    return inputs


def decode_receipt(raw: dict, specs: SpecLedger, by_seq: Callable) -> Receipt:
    """Recreate the legacy public view, resolving only durable earlier commits."""
    try:
        raw["status"] = Status(raw["status"])
        if "windows" in raw:
            if "source_file_days" in raw or "source_snapshots" in raw:
                raise ValueError("duplicate window provenance")
            raw["source_file_days"], raw["source_snapshots"] = unpack_windows(raw.pop("windows"))
        refs = raw.pop("parent_refs", [])
        if "parents" not in raw:
            raw["parents"] = [f"{r['output_group']}:{r['use_day']}:{r['status']}" for r in refs]
        rec = Receipt(**raw)
        if rec.kind != "alpha":
            return rec
        if rec.spec_ref is None:
            if "binding" not in rec.diagnostics:
                return rec
            binding = legacy_binding(rec.diagnostics["binding"], rec.operator_version)
            rec = replace(rec, decomp_mode=binding.get("decomp_mode"))
        else:
            if "binding" in rec.diagnostics:
                raise ValueError("both inline and referenced bindings")
            binding = specs.resolve(rec)
            inputs = _parent_inputs(rec, binding, refs, by_seq)
            if rec.resolved_di and refs:
                binding = {**binding, "origin_inputs": inputs + rec.source_snapshots}
        return replace(rec, diagnostics={**rec.diagnostics, "binding": binding})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": raw.get("commit_seq"), "invalid": str(exc)}) from exc
