"""Open a read-only regional dataset from its entry manifest."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow as pa

from ..catalog import Catalog
from ..records import FULL_SNAPSHOT, Refusal, RegionSpec
from ..temporal import Calendar
from ..utils.columns import DTYPES
from ..utils.config import ConfigError, parse_region, take, typed
from .family import DEFAULTS, DataFamily, FamilyRegistry, parse_family

BASIS = "barra/basis"
EXPOSURE = "barra/exposure"
WEIGHT = "barra/weight"
FAMILY_KEYS = ("path_template", "grain", "di_index", "ii_index", "known_at", "di_shift_back_days", "fields")
FAMILY_OPTIONS = tuple(k for k in DEFAULTS if k != "region")


@dataclass(frozen=True)
class BaseDataset:
    """One frozen catalog with its own sessions, decision clock and ordered risk model."""
    catalog: Catalog
    calendar: Calendar
    region_spec: RegionSpec

    @property
    def dataset_id(self) -> str:
        return self.catalog.snapshot

    @property
    def registry(self) -> FamilyRegistry:
        return self.catalog.registry


def _text(value, field: str, src: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ConfigError(f"{src}: {field} must be non-empty text")
    return value


def _relative(root: Path, value, field: str) -> Path:
    name = _text(value, field, str(root))
    if "\\" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise ConfigError(f"{field}: expected a relative path inside the dataset, got {name!r}")
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ConfigError(f"{field}: path escapes the dataset: {name!r}")
    return path


def _family(name: str, raw: dict, root: Path, region: str) -> DataFamily:
    src = f"families.{name}"
    _relative(root, name, "family name")
    model = ("barra_model_id", "factor_count") if name == BASIS else ()
    take(raw, FAMILY_KEYS + model, "", src, optional=FAMILY_OPTIONS)
    template = _text(raw["path_template"], "path_template", src)
    literal = template.replace("{file_day}", "").replace("{revision_id}", "")
    if "{file_day}" not in template or "{" in literal or "}" in literal or not template.endswith(".parquet"):
        raise ConfigError(f"{src}: path_template needs {{file_day}}, optional {{revision_id}} and a .parquet suffix")
    _relative(root, template, f"{src}.path_template")
    keys = {_text(raw[k], k, src) for k in ("di_index", "ii_index", "known_at")}
    if len(keys) != 3:
        raise ConfigError(f"{src}: di_index, ii_index and known_at must be distinct")
    fields = typed(raw["fields"], dict, "fields", src)
    if not fields or keys.intersection(fields):
        raise ConfigError(f"{src}: fields must declare value columns separate from the keys")
    for column, dtype in fields.items():
        _text(column, "fields", src)
        typed(dtype, str, f"fields.{column}", src, choices=DTYPES)
    if "data_source_type" in raw:
        typed(raw["data_source_type"], str, "data_source_type", src)
    members = {k: v for k, v in raw.items() if k != "path_template" and k not in model}
    members.setdefault("instrument_mapping", "identity")
    family = parse_family(name, dict(members, region=region), src)
    return replace(family, path_template=template)


def _region(raw: dict, calendar: Calendar, registry: FamilyRegistry, src: str) -> RegionSpec:
    if not calendar.sessions or raw["timezone"] != str(calendar.tz):
        raise ConfigError(f"{src}: calendar needs sessions and the dataset timezone")
    basis = registry[BASIS]
    if (basis.grain != FULL_SNAPSHOT or basis.di_shift_back_days != 1
            or basis.fields.get("sqrt_w") != "float64"):
        raise ConfigError(f"{src}: {BASIS} needs full_snapshot, di_shift_back_days=1 and float64 sqrt_w")
    factors = [c.removeprefix("weighted_x_") for c in basis.fields
               if c.startswith("weighted_x_") and c != "weighted_x_row_norm"]
    if EXPOSURE in registry and list(registry[EXPOSURE].fields) != factors:
        raise ConfigError(f"{src}: {EXPOSURE} factor columns disagree with {BASIS}")
    model = raw["families"][BASIS]
    return parse_region({
        "region": raw["region"], "timezone": raw["timezone"], "calendar": raw["calendar"],
        "cutoff_time": calendar.cutoff_local.isoformat(),
        "barra": {"model_id": model["barra_model_id"], "factor_count": model["factor_count"], "factors": factors,
                  "basis_family": BASIS, "exposure_family": EXPOSURE, "weight_family": WEIGHT},
    }, src)


class _DatasetCatalog(Catalog):
    """Validate links on load and refresh, then check the selected snapshot's physical schema."""

    def __init__(self, root, registry, snapshot, manifest, calendar):
        self.calendar = calendar
        super().__init__(root, registry, snapshot=snapshot, manifest=manifest)

    def _load_lines(self):
        lines = super()._load_lines()
        seen = set()
        for (name, day), refs in lines.items():
            self.calendar.index(day)
            family = self.registry[name]
            versions, committed = set(), set()
            for ref in refs:
                _text(ref.snapshot_id, "snapshot_id", str(self.manifest))
                _text(ref.status, "status", ref.snapshot_id)
                revision = _text(ref.revision_id, "revision_id", ref.snapshot_id)
                if ref.snapshot_id in seen or revision in versions:
                    raise ConfigError(f"{self.manifest}: duplicate partition or snapshot_id {ref.snapshot_id}")
                seen.add(ref.snapshot_id)
                versions.add(revision)
                if ref.status == "committed":
                    typed(ref.row_count, int, "row_count", ref.snapshot_id, low=0)
                    if ref.path in committed:
                        raise ConfigError(f"{ref.snapshot_id}: committed revisions must have distinct paths")
                    committed.add(ref.path)
                elif ref.path is None:
                    continue
                expected = family.path_template.replace("{file_day}", str(day)).replace("{revision_id}", revision)
                if ref.path != expected:
                    raise ConfigError(f"{ref.snapshot_id}: path does not match {name}.path_template")
                _relative(self.root, ref.path, ref.snapshot_id)
        return lines

    def _footer_matches(self, ref, metadata) -> bool:
        if not super()._footer_matches(ref, metadata):
            return False
        family = self.registry[ref.dataset]
        schema = metadata.schema.to_arrow_schema()
        keys = {*family.key, family.known_at}
        if family.record_key:
            keys.update((family.event_time, family.sequence))
        return (keys.issubset(schema.names)
                and all(schema.field(k).type == pa.from_numpy_dtype(dtype) for k, dtype in family.fields.items()))


def load_dataset(path: Path | str) -> BaseDataset:
    """Read dataset.json and its relative calendar and manifest without opening a data partition."""
    path = Path(path)
    root = path.parent.resolve()
    try:
        raw = json.loads(path.read_text())
        take(raw, ("dataset_id", "region", "timezone", "calendar", "partitions_manifest", "families"), "", "descriptor")
        snapshot = _text(raw["dataset_id"], "dataset_id", "descriptor")
        calendar = Calendar.from_json(_relative(root, raw["calendar"], "calendar"))
        manifest = _relative(root, raw["partitions_manifest"], "partitions_manifest")
        families = typed(raw["families"], dict, "families", "descriptor")
        if BASIS not in families:
            raise ConfigError(f"families must declare {BASIS}")
        registry = FamilyRegistry({k: _family(k, v, root, raw["region"]) for k, v in families.items()})
        spec = _region(raw, calendar, registry, "descriptor")
        master = _relative(root, spec.symbol_master, "symbol_master")
        if any(f.instrument_mapping == "symbol_master" for f in registry.families.values()) and not master.is_file():
            raise ConfigError(f"missing {spec.symbol_master}")
        return BaseDataset(_DatasetCatalog(root, registry, snapshot, manifest, calendar), calendar, spec)
    except (OSError, KeyError, TypeError, AttributeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
