"""Controlled tag taxonomy validation and alpha_dictionary.json index (outside math conflict keys)."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import ROOT, read_yaml

TAXONOMY_PATH = ROOT / "configs" / "taxonomy" / "tags.yaml"
DICTIONARY_FILE = "alpha_dictionary.json"


@dataclass(frozen=True)
class OutputField:
    """Declared output column metadata; tags and semantics never enter math conflict keys."""
    name: str
    dtype: str = "float64"
    semantic: str | None = None
    tags: dict[str, tuple[str, ...]] = field(default_factory=dict)


@lru_cache(maxsize=4)
def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, frozenset[str]]:
    """Load controlled tag facets from configs/taxonomy/tags.yaml."""
    raw, _ = read_yaml(path)
    return {facet: frozenset(vals) for facet, vals in raw.items()}


def validate_tags(tags: Mapping[str, Any] | None, src: str = "<memory>",
                  taxonomy_path: Path = TAXONOMY_PATH) -> dict[str, tuple[str, ...]]:
    """Validate facet -> values fail-closed against the controlled taxonomy."""
    if not tags:
        return {}
    if not isinstance(tags, Mapping):
        raise ValueError(f"{src}: tags must be a mapping of facet -> values")
    tax = load_taxonomy(taxonomy_path)
    clean: dict[str, tuple[str, ...]] = {}
    for facet, raw_vals in sorted(tags.items()):
        if facet not in tax:
            raise ValueError(f"{src}: unknown tag facet {facet!r} (allowed: {sorted(tax)})")
        vals = [raw_vals] if isinstance(raw_vals, str) else list(raw_vals) if isinstance(raw_vals, (list, tuple)) else None
        if not vals or not all(isinstance(v, str) for v in vals):
            raise ValueError(f"{src}: tag facet {facet!r} must be a non-empty string or list of strings")
        bad = sorted(set(vals) - tax[facet])
        if bad:
            raise ValueError(f"{src}: invalid tag(s) {bad} for facet {facet!r}")
        clean[facet] = tuple(dict.fromkeys(vals))
    return clean


def _merge_tags(*mappings: Mapping[str, Any]) -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {}
    for m in mappings:
        for facet, vals in m.items():
            merged.setdefault(facet, set()).update(vals)
    return {facet: sorted(vals) for facet, vals in sorted(merged.items()) if vals}


def read_dictionary(root: Path) -> dict[str, Any]:
    """Read alpha_dictionary.json beside receipts.jsonl, or return an empty index."""
    path = Path(root) / DICTIONARY_FILE
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {"groups": {}, "fields": {}, "by_tag": {}}


def sync_dictionary(root: Path, dag) -> dict[str, Any]:
    """Update alpha_dictionary.json atomically when group/field metadata or tags change."""
    path = Path(root) / DICTIONARY_FILE
    old = read_dictionary(root)
    groups, fields = dict(old.get("groups", {})), dict(old.get("fields", {}))
    for name in dag.order:
        alpha = dag[name]
        meta = alpha.operator.context
        groups[name] = {"level": alpha.level, "region": alpha.region, "version": alpha.operator.version,
                        "outputs": list(alpha.outputs), "parents": list(alpha.parents), "decomp_mode": alpha.decomp_mode}
        if meta is not None:
            parent_tags = [fields[f"{r.source}.{f}"]["tags"] for r in meta.reads if r.kind == "alpha"
                           for f in r.fields if f"{r.source}.{f}" in fields]
        else:
            parent_tags = [e["tags"] for p in alpha.parents for e in fields.values() if e["group"] == p]
        inherited = _merge_tags(*parent_tags)
        out_fields = meta.output_fields if meta is not None and meta.output_fields else tuple(OutputField(o) for o in alpha.outputs)
        for of in out_fields:
            declared = {k: sorted(v) for k, v in sorted(of.tags.items()) if v}
            fields[f"{name}.{of.name}"] = {"group": name, "name": of.name, "dtype": of.dtype, "semantic": of.semantic,
                                           "declared_tags": declared, "inherited_tags": inherited,
                                           "tags": _merge_tags(declared, inherited)}
    by_tag: dict[str, list[str]] = {}
    for fid, info in sorted(fields.items()):
        for facet, vals in info["tags"].items():
            for val in vals:
                by_tag.setdefault(f"{facet}:{val}", []).append(fid)
    doc = {"groups": dict(sorted(groups.items())), "fields": dict(sorted(fields.items())),
           "by_tag": dict(sorted(by_tag.items()))}
    if doc == old and path.is_file():
        return doc
    tmp = Path(root) / f".{DICTIONARY_FILE}.pid{os.getpid()}.tmp"
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    os.replace(tmp, path)
    return doc


FEATURE_GROUPS_FILE = "feature_groups.json"


def export_feature_groups(
    root: Path,
    out_path: Path | None = None,
    *,
    group_by: str = "group",
    levels: tuple[str, ...] | None = None,
    include_group_prefix: bool = False,
) -> dict[str, Any]:
    """Export deterministic feature_groups.json from alpha_dictionary.json without touching PIT receipts."""
    if group_by != "group" and not group_by.startswith("tag:"):
        raise ValueError(f"group_by must be 'group' or 'tag:<facet>', got {group_by!r}")
    idx = read_dictionary(Path(root))
    groups_meta = idx.get("groups", {})
    allowed = set(levels) if levels is not None else None
    facet = group_by[4:] if group_by.startswith("tag:") else None
    grouped: dict[str, list[str]] = {}
    for _, info in sorted(idx.get("fields", {}).items()):
        grp = info["group"]
        if allowed is not None and groups_meta.get(grp, {}).get("level") not in allowed:
            continue
        col = f"{grp}.{info['name']}" if include_group_prefix else info["name"]
        keys = [grp] if facet is None else list(info.get("tags", {}).get(facet, ()))
        for key in keys:
            bucket = grouped.setdefault(key, [])
            if col not in bucket:
                bucket.append(col)
    doc: dict[str, Any] = {
        "schema_version": 1,
        "group_by": group_by,
        "groups": {k: grouped[k] for k in sorted(grouped) if grouped[k]},
        "by_tag": dict(sorted(idx.get("by_tag", {}).items())),
    }
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.pid{os.getpid()}.tmp"
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        os.replace(tmp, dest)
    return doc
