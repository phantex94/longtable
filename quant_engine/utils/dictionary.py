"""Mutable alpha descriptions and field indexes, separate from immutable math contracts."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import polars as pl

from ..records import AlphaSpec, Reason, Receipt, Refusal
from .columns import MARK_SUFFIXES
from .specs import field_lineage, parent_id, static_binding
from .taxonomy import Tags

DICTIONARY = "alpha_dictionary.json"


def read_dictionary(path: Path) -> dict:
    """Read a complete snapshot without opening a writer or inspecting partitions."""
    data = json.loads(path.read_bytes())
    if type(data["commit_seq"]) is not int or data["commit_seq"] < 0:
        raise ValueError("invalid dictionary commit_seq")
    if not all(isinstance(data[k], dict) for k in ("groups", "fields", "by_tag")):
        raise ValueError("expected group, field and tag indexes")
    if not isinstance(data["field_lineage"], list):
        raise ValueError("expected field_lineage edges")
    for identity, group in data["groups"].items():
        for name, column in group["columns"].items():
            key = f"{identity}.{name}"
            field = data["fields"][key]
            if (field["group"], field["column"], field["dtype"]) != (identity, name, column["dtype"]):
                raise ValueError(f"inconsistent dictionary field {key}")
    return data


def describe(alpha: AlphaSpec, source_types: set[str]) -> dict:
    """Collect only mutable declarations. Never pass these values to the spec ledger."""
    return describe_meta(alpha.operator.context, source_types)


def describe_meta(meta, source_types: set[str]) -> dict:
    """Use the same descriptions for submitted versions and committed outputs."""
    return {
        "owner": getattr(meta, "owner", None),
        "description": getattr(meta, "description", None),
        "notes": getattr(meta, "notes", None),
        "declared_tags": getattr(meta, "tags", {}),
        "family_tags": {"data_source_type": sorted(source_types)} if source_types else {},
        "columns": {
            c.name: dict(semantic=c.semantic, unit=c.unit, description=c.description, declared_tags=c.tags)
            for c in getattr(meta, "columns", ())
        },
    }


def _union(*sources: Tags) -> Tags:
    combined = defaultdict(set)
    for source in sources:
        for facet, values in source.items():
            combined[facet].update(values)
    return {k: sorted(v) for k, v in combined.items()}


def build_indexes(groups: dict, edges: list[dict]) -> tuple[dict, dict]:
    """Recompute descendants and the inverted index even when just one parent was re-tagged."""
    parents = defaultdict(list)
    for edge in edges:
        parents[edge["to"]].append(edge["from"])
    fields = {}
    by_tag = defaultdict(list)

    def index(key, tags):
        for facet, values in tags.items():
            for value in values:
                by_tag[f"{facet}:{value}"].append(key)

    for identity, group in sorted(groups.items(), key=lambda item: item[1]["level"]):
        inherited = []
        for name, column in group["columns"].items():
            key = f"{identity}.{name}"
            upstream = [fields[p]["effective_tags"] for p in parents[key]]
            column["inherited_tags"] = _union(group["family_tags"], *upstream)
            inherited.append(column["inherited_tags"])
            declared = {**group["declared_tags"], **column["declared_tags"]}
            column["effective_tags"] = _union(declared, column["inherited_tags"])
            fields[key] = dict(group=identity, column=name, dtype=column["dtype"], level=group["level"],
                               effective_tags=column["effective_tags"], parents=parents[key])
            index(key, column["effective_tags"])
        group["inherited_tags"] = _union(*inherited)
        group["effective_tags"] = _union(group["declared_tags"], group["inherited_tags"])
        index(identity, group["effective_tags"])
    return fields, {tag: sorted(ids) for tag, ids in by_tag.items()}


def _span(entry: dict, day: str) -> None:
    entry["first_day"] = min(entry["first_day"] or day, day)
    entry["last_day"] = max(entry["last_day"] or day, day)


class AlphaDictionary:
    """A receipt checkpoint plus mutable descriptions, updated only under the store writer lock."""

    def __init__(self, root: Path):
        self.path = root / DICTIONARY
        self._signature = None
        self.commit_seq = 0
        self.groups = {}
        self.edges = []

    def refresh(self, receipt_count: int) -> None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._signature = None
            self.commit_seq, self.groups, self.edges = 0, {}, []
            return
        signature = stat.st_ino, stat.st_size, stat.st_mtime_ns
        if signature != self._signature:
            try:
                data = read_dictionary(self.path)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise Refusal(Reason.CORRUPT_PARTITION, {"dictionary": str(exc)}) from exc
            self.commit_seq, self.groups, self.edges = data["commit_seq"], data["groups"], data["field_lineage"]
            self._signature = signature
        if self.commit_seq > receipt_count:
            raise Refusal(Reason.CORRUPT_PARTITION, {"dictionary": "commit_seq exceeds receipt count"})

    def _register(self, identity: str, name: str, version: str, binding: dict) -> dict:
        if identity in self.groups:
            return self.groups[identity]
        for parent, dep in binding.get("dependencies", {}).items():
            self._register(parent_id(binding, parent), parent, dep["version"], dep["binding"])
        self.edges.extend(field_lineage(identity, version, binding))
        schema = binding.get("output_schema", {})
        columns = {}
        for column in binding["outputs"]:
            definition = schema.get(column, {})
            columns[column] = dict(dtype=definition.get("dtype", "float64"), nullable=definition.get("nullable", True),
                                   semantic="signal", unit=None, description=None, declared_tags={},
                                   has_marks=False, first_day=None, last_day=None)
        group = dict(level=binding["level"], region=binding.get("region", "DEFAULT"), owner=None, spec_rev=1,
                     parquet_layout=f"alpha/{name}/use_day={{use_day}}/commit*.parquet", columns=columns,
                     first_day=None, last_day=None, declared_tags={}, family_tags={})
        self.groups[identity] = group
        return group

    def record(self, receipt: Receipt, frame: pl.DataFrame | None) -> None:
        """Recover a missed commit using only the receipt and footer if its staged frame is gone."""
        binding = static_binding(receipt)
        if not binding.get("outputs") or "level" not in binding:
            return
        group = self._register(receipt.alpha_id, receipt.output_group, receipt.operator_version, binding)
        if receipt.path is None:
            return
        schema = frame.schema if frame is not None else pl.read_parquet_schema(self.path.parent / receipt.path)
        _span(group, receipt.use_day)
        for name, column in group["columns"].items():
            _span(column, receipt.use_day)
            column["has_marks"] |= any(name + suffix in schema for suffix in MARK_SUFFIXES)

    def publish(self, commit_seq: int, descriptions: dict) -> bool:
        changed = self.commit_seq != commit_seq
        for identity, description in descriptions.items():
            group = self.groups[identity]
            for key, value in description.items():
                if key == "columns":
                    for name, attributes in value.items():
                        column = group["columns"][name]
                        if any(column[k] != v for k, v in attributes.items()):
                            column.update(attributes)
                            changed = True
                elif group.get(key) != value:
                    group[key] = value
                    changed = True
        if not changed or not self.groups:
            return False
        self._signature = None
        fields, by_tag = build_indexes(self.groups, self.edges)
        data = dict(commit_seq=commit_seq, groups=self.groups, fields=fields, by_tag=by_tag, field_lineage=self.edges)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.path)
        stat = self.path.stat()
        self._signature = stat.st_ino, stat.st_size, stat.st_mtime_ns
        self.commit_seq = commit_seq
        return True
