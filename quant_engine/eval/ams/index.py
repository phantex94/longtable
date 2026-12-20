"""Build a portable index from backend declarations, without opening any output store."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

from ...utils.config import ConfigError, take, typed
from ...utils.dictionary import build_indexes, describe_meta
from ...utils.specs import field_edges
from .backend import Backend, Version
from .files import decode

INDEX_KEYS = ("backends", "alphas", "fields", "by_tag", "field_lineage")


def read_index(path: Path, *, create: bool = False) -> dict:
    if path.is_symlink() or path.suffix != ".json":
        raise ConfigError(f"{path}: expected a regular registry JSON file")
    if create and not path.exists():
        return dict(backends={}, alphas={}, fields={}, by_tag={}, field_lineage=[])
    data = decode(path)
    take(data, INDEX_KEYS, "", str(path))
    for key in INDEX_KEYS:
        typed(data[key], list if key == "field_lineage" else dict, key, str(path))
    return data


def describe_version(version: Version, source_types: set[str]) -> dict:
    """Index the declared schema before there is any physical Parquet output."""
    meta = version.meta
    desc = describe_meta(meta, source_types)
    for column in meta.columns:
        desc["columns"][column.name].update(dtype=column.dtype, nullable=column.nullable)
    return dict(**desc, group=meta.name, version=meta.version, region=meta.region, level=meta.level)


def _entry(version: Version) -> dict:
    submission = version.submission
    desc = describe_version(version, set(submission.get("data_source_type", ())))
    return dict(**desc, operator=submission["operator"],
                path=version.relative.as_posix(), status=submission["status"], parents=submission["parents"],
                eval_ref=submission["eval_ref"], eval_status=submission["eval_status"])


def _lineage(version: Version, parents: dict[str, str], identity: str) -> list[dict]:
    """Join only declared parent fields, preserving the one-to-one Barra bundle mapping."""
    meta = version.meta
    barra = version.submission["operator"] == "barra_residual"
    return [edge for p in meta.parents
            for edge in field_edges(parents[p], identity, meta.parent_fields(p), meta.outputs, barra=barra)]


def _region(backend: Backend) -> tuple[dict, list]:
    entries, edges = {}, []
    for identity, version in sorted(backend.versions.items()):
        parents = version.submission["parents"]
        for group, ref in parents.items():
            parent = backend.versions.get(ref)
            level = "L1" if version.meta.level == "L2" else "L2"
            if not parent or parent.meta.name != group or parent.meta.level != level:
                raise ConfigError(f"{identity}: missing or invalid {level} parent {ref}")
            missing = set(version.meta.parent_fields(group)) - set(parent.meta.outputs)
            if missing:
                raise ConfigError(f"{identity}: {ref} has no fields {sorted(missing)}")
        entries[identity] = _entry(version)
        edges.extend(_lineage(version, parents, identity))
    return entries, edges


def merge_index(path: Path, previous: dict, updates: list[Backend], *, sync: bool = False) -> dict:
    """Replace complete regions while retaining unrelated regions even if they are offline."""
    markets = {backend.market.region for backend in updates}
    if len(markets) != len(updates):
        raise ConfigError("registry needs one backend per region")
    roots = previous["backends"].copy()
    groups = {k: deepcopy(v) for k, v in previous["alphas"].items() if v["region"] not in markets}
    edges = [edge for edge in previous["field_lineage"] if edge["to"].split("/", 1)[0] not in markets]
    for backend in updates:
        market = backend.market
        relative = Path(os.path.relpath(backend.root, path.parent.resolve())).as_posix()
        old = roots.get(market.region)
        if old and old["path"] != relative and not sync:
            raise ConfigError(f"{path}: {market.region} backend path differs from registry")
        roots[market.region] = dict(path=relative, **market.trace, calendar=market.calendar, timezone=market.timezone,
                                    cutoff_time=market.cutoff_time)
        entries, links = _region(backend)
        groups.update(entries)
        edges.extend(links)
    if len({r["path"] for r in roots.values()}) != len(roots):
        raise ConfigError(f"{path}: one backend cannot represent two regions")
    groups = dict(sorted(groups.items()))
    edges.sort(key=lambda edge: (edge["to"], edge["from"]))
    fields, by_tag = build_indexes(groups, edges)
    return dict(backends=dict(sorted(roots.items())), alphas=groups, fields=fields, by_tag=by_tag, field_lineage=edges)
