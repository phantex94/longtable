"""The controlled vocabulary shared by Data Families, alpha declarations and guide queries."""
from __future__ import annotations

from functools import cache

from .config import ROOT, ConfigError, list_of, read_yaml, take

FACETS = ("data_source_type", "economic_driver", "horizon", "signal_style")
Tags = dict[str, list[str]]


@cache
def taxonomy() -> dict[str, tuple[str, ...]]:
    path = ROOT / "configs/taxonomy/tags.yaml"
    raw, _ = read_yaml(path)
    take(raw, FACETS, "", str(path))
    result = {}
    for facet in FACETS:
        values = list_of(raw[facet], str, facet, str(path))
        if len(set(values)) != len(values) or any(not v or v.strip() != v or ":" in v or "=" in v for v in values):
            raise ConfigError(f"{path}: {facet} needs unique tag names")
        result[facet] = values
    return result


def normalize_tags(raw: dict, where: str) -> Tags:
    """Accept a scalar or non-empty list per facet and produce sorted distinct values."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping of facets to values, allowed facets {list(FACETS)}")
    result = {}
    for facet, value in raw.items():
        if facet not in FACETS:
            raise ConfigError(f"{where}: unknown facet {facet!r}, allowed facets {list(FACETS)}")
        allowed = taxonomy()[facet]
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, list) or not values or any(v not in allowed for v in values):
            raise ConfigError(f"{where}.{facet}: got {value!r}, allowed values {list(allowed)}")
        result[facet] = sorted(set(values))
    return result
