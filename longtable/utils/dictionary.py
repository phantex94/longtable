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
