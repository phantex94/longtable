"""Immutable, readable alpha contracts shared by the daily receipts of one store."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable

from ..records import Reason, Receipt, Refusal, alpha_identity, semantic_version

EXECUTION_PARAMS = frozenset({"workers", "topology", "block_days", "read_mode", "raw_budget_mb"})


def semantic_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in EXECUTION_PARAMS}


def legacy_binding(binding: dict, version: str) -> dict:
    """Upgrade inline contracts without changing their stored execution evidence."""
    result = dict(binding)
    if "params" in result:
        params = semantic_params(result["params"])
        if version.startswith("barra_residual@"):
            if params.get("path") in ("B2", "B3"):
                params.pop("path")
            if result.get("level") == "L2":
                for part in params.get("policy", "").split(","):
                    if part.startswith("decomp_mode="):
                        result.setdefault("decomp_mode", part.split("=", 1)[1])
        result["params"] = params
    if "context" in result:
        ctx = result["context"]
        result["context"] = {**ctx, "params": semantic_params(ctx["params"])}
    if "dependencies" in result:
        result["dependencies"] = {
            name: {"version": semantic_version(dep["version"]),
                   "binding": legacy_binding(dep["binding"], dep["version"])}
            for name, dep in result["dependencies"].items()
        }
    return result


def spec_ref(alpha_id: str) -> str:
    return f"{alpha_id}:rev1"


def static_binding(receipt: Receipt) -> dict:
    binding = receipt.diagnostics.get("binding", {})
    if "origin_inputs" not in binding:
        return binding
    return {k: v for k, v in binding.items() if k != "origin_inputs"}


def parent_id(binding: dict, name: str) -> str:
    parent = binding["dependencies"][name]
    return alpha_identity(binding.get("region", "DEFAULT"), name, parent["version"],
                          parent["binding"].get("decomp_mode"))


def field_edges(source: str, target: str, fields, outputs, *, barra: bool) -> list[dict]:
    """Barra residuals of a bundle depend on the corresponding input column."""
    edges = []
    for output in outputs:
        inputs = (output,) if barra and output in fields else fields
        edges.extend({"from": f"{source}.{f}", "to": f"{target}.{output}"} for f in inputs)
    return edges


def field_lineage(identity: str, version: str, binding: dict) -> list[dict]:
    """Link declared input fields to each result, preserving one-to-one Barra residuals."""
    edges = []
    for name, parent in binding.get("dependencies", {}).items():
        source = parent_id(binding, name)
        fields = parent["binding"]["outputs"]
        if "context" in binding:
            reads = binding["context"]["reads"]
            fields = dict.fromkeys(f for r in reads if r["kind"] == "alpha" and r["source"] == name for f in r["fields"])
        edges.extend(field_edges(source, identity, fields, binding["outputs"], barra=version.startswith("barra_residual@")))
    return edges


def _check_binding(binding: dict, ref: str) -> None:
    if (not isinstance(binding, dict) or "origin_inputs" in binding
            or binding.get("level") not in ("L1", "L2", "L3")
            or not isinstance(binding.get("parents"), list)
            or not isinstance(binding.get("dependencies", {}), dict)
            or set(binding["parents"]) != binding.get("dependencies", {}).keys()):
        raise Refusal(Reason.CONTENT_CONFLICT, {"spec_ref": ref, "conflict": "invalid binding"})


def _expand_dependencies(binding: dict, entries: dict) -> None:
    refs = binding.get("dependencies", {})
    for group, ref in refs.items():
        refs[group] = entries[ref]
        if ref != spec_ref(parent_id(binding, group)):
            raise ValueError(f"wrong dependency for {group}")


class SpecLedger:
    """Cache expanded contracts and append new ones in dependency order under the store lock."""

    def __init__(self, root: Path):
        self.path = root / "specs.jsonl"
        self._specs: dict[str, dict] = {}
        self._committed = b""
        self._signature = None

    def __contains__(self, ref: str) -> bool:
        return ref in self._specs

    def records(self) -> list[dict]:
        """Return the complete spec lines without opening or creating an output store."""
        self.refresh()
        return [json.loads(line) for line in self._committed.splitlines()]

    def refresh(self) -> None:
        """Only newline-terminated entries are durable, just as in the receipt log."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            if self._committed:
                raise Refusal(Reason.CONTENT_CONFLICT, {"specs": "missing ledger"})
            return
        signature = (st.st_ino, st.st_size, st.st_mtime_ns)
        if self._signature == signature:
            return
        data = self.path.read_bytes()
        if not data.startswith(self._committed):
            raise Refusal(Reason.CONTENT_CONFLICT, {"specs": "committed contract changed"})
        complete = data[:data.rfind(b"\n") + 1]
        entries = self._specs.copy()
        for line in complete[len(self._committed):].splitlines():
            try:
                row = json.loads(line)
                ref = row["spec_ref"]
                binding = row["binding"]
                if ref != spec_ref(row["alpha_id"]) or row["spec_rev"] != 1 or ref in entries:
                    raise ValueError("invalid or duplicate spec")
                _check_binding(binding, ref)
                _expand_dependencies(binding, entries)
                if "field_lineage" in row and row["field_lineage"] != field_lineage(
                        row["alpha_id"], row["operator_version"], binding):
                    raise ValueError("field lineage differs from the declared inputs")
                entries[ref] = {"version": row["operator_version"], "binding": binding}
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise Refusal(Reason.CONTENT_CONFLICT, {"specs": str(exc), "line": len(entries) + 1}) from exc
        self._specs, self._committed = entries, complete
        self._signature = signature

    def resolve(self, receipt: Receipt) -> dict:
        ref = receipt.spec_ref
        entry = self._specs.get(ref)
        if (not entry or ref != spec_ref(receipt.alpha_id) or entry["version"] != receipt.operator_version
                or entry["binding"].get("decomp_mode") != receipt.decomp_mode):
            raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "spec_ref": ref})
        return entry["binding"]

    def append(self, receipts: Iterable[Receipt], inline: Callable[[set[str]], Iterable[Receipt]]) -> bool:
        """Check the entire batch before writing. A semantic edit cannot mint a new revision."""
        pending = {}
        rows = []
        groups = set()

        def register(region, group, version, binding):
            identity = alpha_identity(region, group, version, binding.get("decomp_mode"))
            ref = spec_ref(identity)
            contract = {"version": version, "binding": binding}
            known = self._specs.get(ref) or pending.get(ref)
            if known is not None:
                if known != contract:
                    raise Refusal(Reason.CONTENT_CONFLICT, {"spec_ref": ref, "conflict": "binding_mismatch"})
                return ref
            _check_binding(binding, ref)
            stored = dict(binding)
            if "dependencies" in binding:
                stored["dependencies"] = {
                    name: register(region, name, parent["version"], parent["binding"])
                    for name, parent in binding["dependencies"].items()
                }
            rows.append(dict(alpha_id=identity, spec_rev=1, spec_ref=ref, operator_version=version, binding=stored,
                             field_lineage=field_lineage(identity, version, binding)))
            pending[ref] = contract
            groups.add(group)
            return ref

        for receipt in receipts:
            if receipt.spec_ref is None:
                continue
            binding = static_binding(receipt)
            ref = register(receipt.region, receipt.output_group, receipt.operator_version, binding)
            if ref != receipt.spec_ref:
                raise Refusal(Reason.CONTENT_CONFLICT, {"receipt": receipt.key, "spec_ref": receipt.spec_ref})
        if groups:
            for prior in inline(groups):
                ref = spec_ref(prior.alpha_id)
                if ref in pending:
                    prior_contract = {"version": semantic_version(prior.operator_version), "binding": static_binding(prior)}
                    if pending[ref] != prior_contract:
                        raise Refusal(Reason.CONTENT_CONFLICT, {"spec_ref": ref, "conflict": "binding_mismatch"})
        if not rows and (not self._signature or self._signature[1] == len(self._committed)):
            return False
        payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                          for row in rows).encode("utf8")
        with self.path.open("ab") as stream:
            if stream.tell() != len(self._committed):
                stream.truncate(len(self._committed))
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            st = os.fstat(stream.fileno())
        self._specs.update(pending)
        self._committed += payload
        self._signature = st.st_ino, st.st_size, st.st_mtime_ns
        return True
