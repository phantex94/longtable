"""Data Family registry: one JSON file per family (LT-003 §2).

Required: di_index, ii_index, di_shift_back_days. Every other member has a
default; unknown members are refused so a typo never becomes a silent default.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..records import FULL_SNAPSHOT, MULTI_VALUE, SPARSE_EVENT, TRAINING_ONLY, Reason, Refusal, SourceSpec
from ..utils.config import ConfigError, region_name
from ..utils.taxonomy import normalize_tags

GRAINS = (FULL_SNAPSHOT, SPARSE_EVENT, TRAINING_ONLY, MULTI_VALUE)
MAPPINGS = ("symbol_master", "identity")
UNKNOWN_POLICIES = ("refuse",)
VERSION_POLICIES = ("latest_visible_revision",)
DEFAULTS = {
    "grain": FULL_SNAPSHOT, "calendar": "default", "expected_update": "each_session", "known_at": "available_time",
    "version_policy": "latest_visible_revision", "instrument_mapping": "symbol_master", "unknown_instrument": "refuse",
    "tie_breaker": None, "key": None, "asof_tolerance_sessions": None, "fields": None, "availability": None,
    "description": None, "record_key": None, "revision": None, "event_time": None, "sequence": None,
    "region": "DEFAULT", "data_source_type": None,
}
MULTI_MEMBERS = ("record_key", "revision", "event_time", "sequence")


class FamilyError(ValueError):
    """A Data Family file is missing a member or holds an invalid value; names the file and member."""


@dataclass(frozen=True)
class DataFamily:
    """One Data Family: key columns, time shift and the access contract of its partitions."""
    name: str
    di_index: str
    ii_index: str
    di_shift_back_days: int
    grain: str = FULL_SNAPSHOT
    calendar: str = "default"
    expected_update: str = "each_session"
    known_at: str = "available_time"
    version_policy: str = "latest_visible_revision"
    instrument_mapping: str = "symbol_master"
    unknown_instrument: str = "refuse"
    tie_breaker: str | None = None
    key: tuple[str, ...] = ()
    asof_tolerance_sessions: int | None = None
    fields: dict[str, str] | None = None
    availability: str | None = None
    description: str | None = None
    record_key: tuple[str, ...] = ()       # multi_value: logical record beyond the instrument
    revision: str | None = None            # multi_value: record revision column (higher = newer)
    event_time: str | None = None          # multi_value: economic time of the record (tz-aware)
    sequence: str | None = None            # multi_value: publication order column
    source: str = field(default="", compare=False)
    region: str = "DEFAULT"
    data_source_type: str | None = None
    path_template: str | None = None

    def __post_init__(self):
        source = self.source or self.name
        region_name(self.region, source)
        if self.data_source_type is not None:
            _check(isinstance(self.data_source_type, str), source, "data_source_type", "must be a single tag")
            try:
                normalize_tags({"data_source_type": self.data_source_type}, source)
            except ConfigError as exc:
                raise FamilyError(str(exc)) from exc

    @property
    def is_sparse(self) -> bool:
        return self.grain == SPARSE_EVENT

    @property
    def event_key(self) -> bool:
        """True when the declared key is wider than (di, ii): duplicates of (di, ii) are legal events."""
        return len(self.key) > 2


FamilySpec = DataFamily


def _check(cond: bool, src: str, member: str, why: str) -> None:
    if not cond:
        raise FamilyError(f"{src}: member '{member}' {why}")


def parse_family(name: str, raw: dict, src: str = "<memory>") -> DataFamily:
    """Validate one family dict; explicit error naming the file and the member."""
    _check(isinstance(raw, dict), src, "<root>", "must be a JSON object")
    allowed = {"name", "di_index", "ii_index", "di_shift_back_days", *DEFAULTS}
    unknown = sorted(set(raw) - allowed)
    _check(not unknown, src, ",".join(unknown), f"is not a Data Family member (allowed: {sorted(allowed)})")
    _check(raw.get("name", name) == name, src, "name", f"must equal the file path name '{name}'")
    for member in ("di_index", "ii_index"):
        _check(isinstance(raw.get(member), str) and raw[member], src, member, "is required and must be a column name")
    shift = raw.get("di_shift_back_days")
    _check(isinstance(shift, int) and not isinstance(shift, bool) and shift >= 0, src, "di_shift_back_days",
           "is required and must be an integer >= 0 (additional sessions, LT-002)")
    vals = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    _check(vals["grain"] in GRAINS, src, "grain", f"must be one of {GRAINS}")
    _check(vals["calendar"] == "default", src, "calendar", "must be 'default' (one declared trading calendar)")
    _check(vals["instrument_mapping"] in MAPPINGS, src, "instrument_mapping", f"must be one of {MAPPINGS}")
    _check(vals["unknown_instrument"] in UNKNOWN_POLICIES, src, "unknown_instrument", f"must be one of {UNKNOWN_POLICIES}")
    _check(vals["version_policy"] in VERSION_POLICIES, src, "version_policy", f"must be one of {VERSION_POLICIES}")
    key = tuple(vals["key"] or (raw["di_index"], raw["ii_index"]))
    _check(key[:2] == (raw["di_index"], raw["ii_index"]), src, "key", "must start with [di_index, ii_index]")
    tie = vals["tie_breaker"]
    _check(tie is None or (isinstance(tie, str) and tie in key[2:]), src, "tie_breaker",
           "must be null or one of the extra key columns")
    tol = vals["asof_tolerance_sessions"]
    _check(tol is None or (isinstance(tol, int) and tol >= 0), src, "asof_tolerance_sessions", "must be null or >= 0")
    _check(tol is None or vals["grain"] == SPARSE_EVENT, src, "asof_tolerance_sessions", "applies to sparse_event only")
    fields = vals["fields"]
    _check(fields is None or (isinstance(fields, dict) and all(isinstance(v, str) for v in fields.values())),
           src, "fields", "must be null or an object {column: dtype}")
    multi = vals["grain"] == MULTI_VALUE
    if multi:
        rk = vals["record_key"]
        _check(isinstance(rk, list) and rk and all(isinstance(c, str) for c in rk), src, "record_key",
               "is required for multi_value: list of the record's key columns beyond ii_index")
        for member in ("revision", "event_time", "sequence"):
            _check(isinstance(vals[member], str) and vals[member], src, member, "is required for multi_value")
        _check(key == (raw["di_index"], raw["ii_index"], *rk, vals["revision"]), src, "key",
               "must be [di_index, ii_index, *record_key, revision] for multi_value")
    else:
        for member in MULTI_MEMBERS:
            _check(vals[member] is None, src, member, "applies to grain multi_value only")
    return DataFamily(name=name, di_index=raw["di_index"], ii_index=raw["ii_index"], di_shift_back_days=shift,
                      grain=vals["grain"], calendar=vals["calendar"], expected_update=vals["expected_update"],
                      known_at=vals["known_at"], version_policy=vals["version_policy"],
                      instrument_mapping=vals["instrument_mapping"], unknown_instrument=vals["unknown_instrument"],
                      tie_breaker=tie, key=key, asof_tolerance_sessions=tol, fields=fields,
                      availability=vals["availability"], description=vals["description"],
                      record_key=tuple(vals["record_key"] or ()), revision=vals["revision"],
                      event_time=vals["event_time"], sequence=vals["sequence"], source=src, region=vals["region"],
                      data_source_type=vals["data_source_type"])


class FamilyRegistry:
    """All Data Families of one folder: `<folder>/<group>/<name>.json` is family `<group>/<name>`."""

    def __init__(self, families: dict[str, DataFamily]):
        self.families = dict(families)

    @classmethod
    def load(cls, folder: Path | str) -> FamilyRegistry:
        folder = Path(folder)
        if not folder.is_dir():
            raise FamilyError(f"{folder}: Data Family folder not found")
        out = {}
        for path in sorted(folder.rglob("*.json")):
            name = path.relative_to(folder).with_suffix("").as_posix()
            try:
                raw = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                raise FamilyError(f"{path}: invalid JSON ({exc})") from exc
            out[name] = parse_family(name, raw, str(path))
        if not out:
            raise FamilyError(f"{folder}: no Data Family JSON files")
        return cls(out)

    def __contains__(self, name: str) -> bool:
        return name in self.families

    def __getitem__(self, name: str) -> DataFamily:
        if name not in self.families:
            raise Refusal(Reason.INVALID_INPUT, {"unknown_family": name})
        return self.families[name]

    def require_region(self, name: str, region: str) -> None:
        declared = self[name].region
        if declared not in ("DEFAULT", region):
            raise Refusal(Reason.INVALID_INPUT, {"family": name, "family_region": declared, "region": region})

    def spec(self, dataset: str, columns: tuple[str, ...], *, lookback_sessions: int = 0,
             shift_override: int | None = None) -> SourceSpec:
        """Core SourceSpec of one family read (drop-in for DatasetRegistry.spec)."""
        fam = self[dataset]
        if fam.path_template and fam.fields is not None:
            unknown = [c for c in columns if c not in fam.fields]
            if unknown:
                raise Refusal(Reason.INVALID_INPUT, {"family": dataset, "undeclared_fields": unknown})
        shift = fam.di_shift_back_days if shift_override is None else shift_override
        if not isinstance(shift, int) or shift < 0:
            raise Refusal(Reason.INVALID_INPUT, {"dataset": dataset, "di_shift_back_days": shift})
        return SourceSpec(dataset, tuple(columns), shift, fam.grain, fam.expected_update, lookback_sessions)


def load_registry(path: Path | str):
    """A Data Family folder -> FamilyRegistry; the legacy datasets.json file -> DatasetRegistry."""
    from ..catalog import DatasetRegistry
    path = Path(path)
    return FamilyRegistry.load(path) if path.is_dir() else DatasetRegistry.load(path)
