"""Shared YAML validation, repository paths and lab settings."""
from __future__ import annotations

import json
import re
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from ..records import DECOMP_MODES, BarraRegionSpec, RegionSpec

ROOT = Path(__file__).resolve().parents[2]
READ_MODES = ("shared_day", "shared_rings", "independent")
REGION_CODE = re.compile(r"[A-Z][A-Z0-9_]*")


class ConfigError(ValueError):
    """Invalid config; the message names the file and the dotted field."""


def take(raw: dict, keys: tuple[str, ...], where: str, src: str, optional: tuple[str, ...] = ()) -> dict:
    """The mapping, refused on unknown or missing fields (optional ones may be absent)."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: '{where or '<root>'}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(keys) - set(optional), key=str)
    missing = [k for k in keys if k not in raw]
    if unknown:
        raise ConfigError(f"{src}: unknown field(s) {', '.join(f'{where}{k}' for k in unknown)}")
    if missing:
        raise ConfigError(f"{src}: missing field(s) {', '.join(f'{where}{k}' for k in missing)}")
    return raw


def typed(value, kind, name: str, src: str, *, choices=None, low=None):
    ok = isinstance(value, kind) and not (kind is int and isinstance(value, bool))
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value, ok = float(value), True
    if not ok:
        raise ConfigError(f"{src}: '{name}' must be {kind.__name__}, got {value!r}")
    if choices is not None and value not in choices:
        raise ConfigError(f"{src}: '{name}' must be one of {list(choices)}, got {value!r}")
    if low is not None and value < low:
        raise ConfigError(f"{src}: '{name}' must be >= {low}, got {value!r}")
    return value


def list_of(value, kind, name, src, **kw) -> tuple:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{src}: '{name}' must be a non-empty list, got {value!r}")
    return tuple(typed(v, kind, f"{name}[{i}]", src, **kw) for i, v in enumerate(value))


def path_of(value, name, src) -> Path:
    path = Path(typed(value, str, name, src))
    return path if path.is_absolute() else ROOT / path


def existing(value, name, src) -> Path:
    path = path_of(value, name, src)
    if not path.is_file():
        raise ConfigError(f"{src}: '{name}' file not found: {path}")
    return path


class _UniqueKeys(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise yaml.YAMLError(f"duplicate key in mapping at {node.start_mark}")
        return mapping


def read_yaml(path: str | Path, *, unique_keys: bool = False) -> tuple[dict, str]:
    """(mapping, raw text) of one YAML file; the text is copied into run manifests."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    text = path.read_text()
    return parse_yaml(text, str(path), unique_keys=unique_keys), text


def parse_yaml(text: str, src: str, *, unique_keys: bool = False) -> dict:
    """Validate YAML from a config file or a run manifest's embedded config text."""
    try:
        raw = yaml.load(text, Loader=_UniqueKeys if unique_keys else yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{src}: not valid YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: top level must be a mapping")
    return raw


def lab() -> dict:
    return json.loads((ROOT / "configs" / "lab.json").read_text())


def region_name(value: str, src: str = "<region>") -> str:
    """Accept one path-safe market code, including the legacy DEFAULT."""
    if not isinstance(value, str) or not REGION_CODE.fullmatch(value):
        raise ConfigError(f"{src}: invalid region {value!r}")
    return value


def _validate_region(spec: RegionSpec, src: str) -> RegionSpec:
    """Apply the same market and model contract to YAML and in-memory specifications."""
    if not isinstance(spec, RegionSpec) or not isinstance(spec.barra, BarraRegionSpec):
        raise ConfigError(f"{src}: expected RegionSpec with a BarraRegionSpec")
    if region_name(spec.region, src) == "DEFAULT":
        raise ConfigError(f"{src}: region DEFAULT is reserved for synthetic profiles")
    zone = typed(spec.timezone, str, "timezone", src)
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError(f"{src}: invalid timezone {zone!r}") from exc
    cutoff = typed(spec.cutoff_time, str, "cutoff_time", src)
    try:
        if time.fromisoformat(cutoff).tzinfo is not None:
            raise ValueError
    except ValueError as exc:
        raise ConfigError(f"{src}: cutoff_time must be a local ISO time") from exc

    def relative(value, name):
        text = typed(value, str, name, src)
        if not text.strip() or text != text.strip() or any(p in ("", ".", "..") for p in text.split("/")):
            raise ConfigError(f"{src}: invalid {name} {text!r}")

    relative(spec.calendar, "calendar")
    relative(spec.symbol_master, "symbol_master")
    b = spec.barra
    roles = ("exposure_family", "weight_family", "basis_family")
    for role in roles:
        relative(getattr(b, role), f"barra.{role}")
    if len({b.exposure_family, b.weight_family, b.basis_family}) != len(roles):
        raise ConfigError(f"{src}: barra exposure, weight and basis families must be distinct")
    model = typed(b.model_id, str, "barra.model_id", src)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model):
        raise ConfigError(f"{src}: invalid barra.model_id {model!r}")
    count = typed(b.factor_count, int, "barra.factor_count", src, low=1)
    factors = b.factors
    if not isinstance(factors, tuple) or len(factors) != count:
        raise ConfigError(f"{src}: barra.factors must contain exactly barra.factor_count={count} names")
    if any(not isinstance(f, str) or not f or f.strip() != f for f in factors) or len(set(factors)) != count:
        raise ConfigError(f"{src}: barra.factors must be unique, nonempty column names")
    typed(b.decomp_mode, str, "barra.decomp_mode", src, choices=DECOMP_MODES)
    typed(b.bundle_mask, str, "barra.bundle_mask", src, choices=("per_column", "common_intersection"))
    return spec


def parse_region(raw: dict, src: str = "<region>") -> RegionSpec:
    """Validate the market clock and the ordered factor contract as one unit."""
    take(raw, ("region", "timezone", "barra"), "", src, optional=("calendar", "cutoff_time", "symbol_master"))
    keys = ("model_id", "factor_count", "factors", "exposure_family", "weight_family", "basis_family")
    b = take(raw["barra"], keys, "barra.", src, optional=("decomp_mode", "bundle_mask"))
    factors = tuple(typed(b["factors"], list, "barra.factors", src))
    barra = BarraRegionSpec(**dict(b, factors=factors))
    return _validate_region(RegionSpec(**dict(raw, barra=barra)), src)


def load_regions(folder: str | Path = ROOT / "configs/regions") -> dict[str, RegionSpec]:
    """Load a one-to-one registry of region codes and Barra model IDs."""
    regions = {}
    models = {}
    for path in sorted(Path(folder).glob("*.yaml")):
        spec = parse_region(read_yaml(path)[0], str(path))
        if path.stem != spec.region:
            raise ConfigError(f"{path}: region {spec.region} must match the file name")
        model = spec.barra.model_id
        if model in models:
            raise ConfigError(f"{path}: barra.model_id {model} is already bound to {models[model]}")
        regions[spec.region] = spec
        models[model] = spec.region
    if not regions:
        raise ConfigError(f"{folder}: no region YAML files")
    return regions


def load_region(name_or_path: str | Path) -> RegionSpec:
    """Resolve a shipped code or validate one standalone YAML file."""
    if isinstance(name_or_path, Path) or isinstance(name_or_path, str) and name_or_path.endswith((".yaml", ".yml")):
        return parse_region(read_yaml(name_or_path)[0], str(name_or_path))
    code = region_name(name_or_path)
    regions = load_regions()
    if code not in regions:
        raise ConfigError(f"unknown region {code!r}")
    return regions[code]


def resolve_region(region: str, region_spec: RegionSpec | None = None) -> RegionSpec | None:
    """Use a supplied contract or resolve a code, reserving DEFAULT for legacy inputs."""
    region_name(region)
    if region_spec is not None:
        _validate_region(region_spec, "<region>")
        if region not in ("DEFAULT", region_spec.region):
            raise ConfigError(f"region {region} conflicts with region spec {region_spec.region}")
        return region_spec
    return None if region == "DEFAULT" else load_region(region)
