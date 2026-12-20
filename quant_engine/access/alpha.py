"""Base Alpha class and its JSON metadata: one .py with one subclass + one .json per alpha.

The JSON declares reads (families or upstream alphas), outputs, anchor and
sample policy; the planner and fallback rules see only what is declared.
"""
from __future__ import annotations

import inspect
import json
import runpy
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from ..records import RESERVED_OUTPUT_COLUMNS, AlphaSpec, Operator, Reason, Refusal, RegionSpec
from ..utils.columns import DTYPES, MARK_SUFFIXES
from ..utils.config import REGION_CODE, ConfigError, region_name
from ..utils.taxonomy import Tags, normalize_tags
from .family import FamilyRegistry
from .series import SAMPLE_POLICIES

LEVELS = ("L1", "L2", "L3")
META_KEYS = {"name", "version", "level", "outputs", "reads", "anchor", "sample_policy", "params",
             "description", "region", "owner", "notes", "tags"}


class AlphaMetaError(ValueError):
    """Alpha JSON invalid; names the file and member."""


def _tags(raw, where: str) -> Tags:
    try:
        return normalize_tags(raw, where)
    except ConfigError as exc:
        raise AlphaMetaError(str(exc)) from exc


@dataclass(frozen=True)
class OutputColumn:
    """One declared signal column, independent of the optional physical provenance marks."""
    name: str
    dtype: str = "float64"
    semantic: str = "signal"
    nullable: bool = True
    unit: str | None = None
    description: str | None = None
    tags: Tags = field(default_factory=dict)


def _column(raw, source: str, index: int) -> OutputColumn:
    where = f"outputs[{index}]"
    if isinstance(raw, dict):
        extra = set(raw) - {f.name for f in fields(OutputColumn)}
        _need(not extra, source, where, f"has unknown column members {sorted(extra, key=str)}")
        _need("name" in raw, source, f"{where}.name", "is required")
        raw = OutputColumn(**raw)
    column = raw if isinstance(raw, OutputColumn) else OutputColumn(raw)
    _need(isinstance(column.name, str) and column.name.strip(), source, f"{where}.name", "must be non-empty text")
    _need(isinstance(column.dtype, str) and column.dtype in DTYPES, source, f"{where}.dtype",
          f"must be one of {list(DTYPES)}")
    _need(isinstance(column.nullable, bool), source, f"{where}.nullable", "must be a boolean")
    _need(isinstance(column.semantic, str) and column.semantic.strip(), source, f"{where}.semantic",
          "must be non-empty text")
    for key in ("unit", "description"):
        value = getattr(column, key)
        _need(value is None or isinstance(value, str), source, f"{where}.{key}", "must be text or null")
    return replace(column, tags=_tags(column.tags, f"{source}: {where}.tags"))


@dataclass(frozen=True)
class ReadDecl:
    """A family (L1 or L2 reference risk) or same-day upstream alpha (L2/L3)."""
    source: str
    fields: tuple[str, ...]
    lookback: int = 1
    kind: str = "family"            # family | alpha
    purpose: str = "read"


@dataclass(frozen=True)
class AlphaMeta:
    name: str
    version: str
    level: str
    outputs: tuple[str, ...]
    reads: tuple[ReadDecl, ...]
    anchor: dict | None = None      # {"family": f} | {"symbol_master": true} | {"ids": [...]}
    sample_policy: str = "observed"
    params: dict = field(default_factory=dict)
    description: str | None = None
    source: str = ""
    region: str = "DEFAULT"
    owner: str | None = None
    notes: str | None = None
    tags: Tags = field(default_factory=dict)
    columns: tuple[OutputColumn, ...] = ()
    parent_aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        source = self.source or self.name
        region_name(self.region, source)
        for key in ("owner", "description", "notes"):
            value = getattr(self, key)
            _need(value is None or isinstance(value, str), source, key, "must be text or null")
        object.__setattr__(self, "tags", _tags(self.tags, f"{source}: tags"))
        raw = self.columns or self.outputs
        _need(isinstance(raw, (tuple, list)) and raw and (all(isinstance(o, str) for o in raw)
              or all(isinstance(o, (dict, OutputColumn)) for o in raw)), source, "outputs",
              "must be a non-empty list of column names or column objects")
        columns = tuple(_column(o, source, i) for i, o in enumerate(raw))
        names = tuple(c.name for c in columns)
        _need(not self.columns or names == tuple(self.outputs), source, "outputs", "must match the column schema")
        _need(len(set(names)) == len(names), source, "outputs", "must be unique")
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "outputs", names)
        expected = {"L1": {("family", "read")}, "L2": {("alpha", "read"), ("family", "reference_risk")},
                    "L3": {("alpha", "read")}}
        _need(self.level in expected and self.reads and all((r.kind, r.purpose) in expected[self.level]
                                                           for r in self.reads), source, "reads",
              "L1 reads families, L2/L3 read upstream alphas, only L2 may add reference_risk families")
        _need(self.level == "L1" or self.parents, source, "reads", "L2/L3 require upstream alphas")
        _need(all(r.lookback == 1 for r in self.reads if r.kind == "alpha"), source, "reads",
              "upstream alphas are read at the same use_day")
        _need(not set(self.parents).intersection(r.source for r in self.reads if r.kind == "family"),
              source, "reads", "parent and family names must be distinct")
        reserved = sorted(set(self.outputs) & RESERVED_OUTPUT_COLUMNS)
        _need(not reserved, source, "outputs", f"cannot use reserved key column(s) {reserved}")
        _need(not any(o.endswith(MARK_SUFFIXES) for o in self.outputs), source, "outputs",
              "names ending in '__filled' / '__absent' are reserved")

    @property
    def parents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.source for r in self.reads if r.kind == "alpha"))

    def parent_fields(self, name: str) -> tuple[str, ...]:
        """Combine repeated declarations without widening a same-day parent read."""
        return tuple(dict.fromkeys(f for r in self.reads if r.kind == "alpha" and r.source == name for f in r.fields))

    def bind_region(self, region: str) -> AlphaMeta:
        """Instantiate a template without relabelling an already-bound alpha."""
        if self.region not in ("DEFAULT", region):
            raise Refusal(Reason.INVALID_INPUT, {"alpha": self.name, "alpha_region": self.region, "region": region})
        return replace(self, region=region)


def _need(cond: bool, src: str, member: str, why: str) -> None:
    if not cond:
        raise AlphaMetaError(f"{src}: member '{member}' {why}")


def parse_meta(raw: dict, src: str = "<memory>", *, region: str | None = None) -> AlphaMeta:
    _need(isinstance(raw, dict), src, "<root>", "must be a JSON object")
    unknown = sorted(set(raw) - META_KEYS)
    _need(not unknown, src, ",".join(unknown), f"is not an alpha member (allowed: {sorted(META_KEYS)})")
    for key in ("name", "version"):
        _need(isinstance(raw.get(key), str) and raw[key], src, key, "is required text")
    _need(raw.get("level") in LEVELS, src, "level", f"must be one of {LEVELS}")
    outputs = raw.get("outputs")
    _need(isinstance(outputs, list), src, "outputs", "must be a list of column names or column objects")
    reads = []
    for k, r in enumerate(raw.get("reads") or []):
        where = f"reads[{k}]"
        _need(isinstance(r, dict) and (("family" in r) != ("alpha" in r)), src, where,
              "needs exactly one of 'family' or 'alpha'")
        extra = sorted(set(r) - {"family", "alpha", "fields", "lookback", "purpose"})
        _need(not extra, src, f"{where}.{','.join(extra)}", "is not a read member")
        fields = r.get("fields")
        _need(isinstance(fields, list) and all(isinstance(f, str) for f in fields), src, f"{where}.fields",
              "must be a list of column names")
        lookback = r.get("lookback", 1)
        _need(isinstance(lookback, int) and lookback >= 1, src, f"{where}.lookback", "must be an integer >= 1")
        kind = "family" if "family" in r else "alpha"
        purpose = r.get("purpose", "read")
        _need(purpose in ("read", "reference_risk"), src, f"{where}.purpose", "must be read or reference_risk")
        reads.append(ReadDecl(r[kind], tuple(fields), lookback, kind, purpose))
    level = raw["level"]
    anchor = raw.get("anchor")
    _need(anchor is None or (isinstance(anchor, dict) and len(anchor) == 1 and
                             set(anchor) <= {"family", "symbol_master", "ids"}), src, "anchor",
          "must be null or one of {family}, {symbol_master: true}, {ids: [...]}")
    if anchor and "family" in anchor:
        _need(anchor["family"] in {r.source for r in reads}, src, "anchor.family", "must be one of the declared reads")
    sample = raw.get("sample_policy", "observed")
    _need(sample in SAMPLE_POLICIES, src, "sample_policy", f"must be one of {SAMPLE_POLICIES}")
    params = raw.get("params", {})
    _need(isinstance(params, dict), src, "params", "must be an object")
    meta = AlphaMeta(raw["name"], raw["version"], level, tuple(outputs), tuple(reads), anchor, sample, params,
                     raw.get("description"), src, raw.get("region", "DEFAULT"), owner=raw.get("owner"),
                     notes=raw.get("notes"), tags=raw.get("tags", {}))
    return meta if region is None else meta.bind_region(region)


class Alpha:
    """Derive one class per alpha file and implement compute(ctx) with ctx.read / ctx.align / ctx.emit."""

    def __init__(self, meta: AlphaMeta):
        self.meta = meta

    @classmethod
    def from_meta(cls, meta: AlphaMeta, region_spec: RegionSpec | None) -> Alpha:
        """Operators with a regional model can bind it here when loaded from a workspace."""
        return cls(meta)

    @property
    def region(self) -> str:
        return self.meta.region

    def compute(self, ctx) -> None:
        raise NotImplementedError

    def run(self, ctx, params: dict):
        """Engine operator entry: bind metadata, compute, return (ids, values[, provenance])."""
        ctx.meta, ctx.params = self.meta, {**self.meta.params, **params}
        self.compute(ctx)
        return ctx.result()

    def operator(self) -> Operator:
        return Operator(self.meta.name, self.meta.version, self.run, context=self.meta)

    def spec(self, registry: FamilyRegistry | None = None, params: tuple[tuple[str, Any], ...] = ()) -> AlphaSpec:
        """Core AlphaSpec: one SourceSpec per (family, lookback) in declared order, longest window last."""
        sources = []
        families = [r for r in self.meta.reads if r.kind == "family"]
        if families:
            if registry is None:
                raise Refusal(Reason.INVALID_INPUT, {"alpha": self.meta.name, "spec": "missing family registry"})
            groups: dict[tuple[str, int, str], list[str]] = {}
            first = {}
            for r in families:
                groups.setdefault((r.source, r.lookback, r.purpose), []).extend(r.fields)
                first.setdefault(r.source, len(first))
            for (fam, lookback, purpose), fields in sorted(groups.items(), key=lambda kv: (first[kv[0][0]], kv[0][1])):
                registry.require_region(fam, self.region)
                spec = registry.spec(fam, tuple(dict.fromkeys(fields)), lookback_sessions=lookback - 1)
                sources.append(replace(spec, purpose=purpose))
        offset = 1 if self.meta.level == "L1" else 0
        return AlphaSpec(self.meta.name, self.meta.level, offset, tuple(sources), self.meta.parents,
                         self.meta.outputs, self.operator(), tuple(params), region=self.region)


def alpha_class(namespace: dict, code: Path) -> type[Alpha]:
    """Select the single local implementation, ignoring imported base classes."""
    classes = [c for c in namespace.values()
               if inspect.isclass(c) and issubclass(c, Alpha) and c is not Alpha and c.__module__ == namespace["__name__"]]
    if len(classes) != 1:
        raise AlphaMetaError(f"{code}: must define exactly one Alpha subclass, found {[c.__name__ for c in classes]}")
    return classes[0]


def load_alpha(json_path: Path | str, *, region: str | RegionSpec | None = None) -> Alpha:
    """`<name>.json` + `<name>.py` holding exactly one subclass of Alpha."""
    json_path = Path(json_path)
    code = json_path.with_suffix(".py")
    if not code.is_file():
        raise AlphaMetaError(f"{json_path}: no sibling {code.name}")
    market = region if isinstance(region, RegionSpec) else None
    bound = market.region if market else region
    try:
        raw = json.loads(json_path.read_text())
    except json.JSONDecodeError as exc:
        raise AlphaMetaError(f"{json_path}: invalid JSON ({exc})") from exc
    folder = json_path.absolute().parent
    if folder.parent.name == "alphas" and REGION_CODE.fullmatch(folder.name):
        _need(isinstance(raw, dict), str(json_path), "<root>", "must be a JSON object")
        _need(raw.get("region", folder.name) == folder.name and bound in (None, folder.name),
              str(json_path), "region", f"must match workspace folder {folder.name}")
        _need(raw.get("name") == json_path.stem, str(json_path), "name", "must match the file name")
        bound = folder.name
    meta = parse_meta(raw, str(json_path), region=bound)
    module_name = f"qe_alpha_{json_path.stem}"
    namespace = runpy.run_path(str(code), run_name=module_name)
    return alpha_class(namespace, code).from_meta(meta, market)


def load_alphas(folder: Path | str, *, region: str | RegionSpec | None = None) -> list[Alpha]:
    return [load_alpha(p, region=region) for p in sorted(Path(folder).glob("*.json"))]


def discover_alphas(alpha_dir: Path | str, region: str | RegionSpec) -> dict[str, Alpha]:
    """Index paired declarations and kernels in just the selected market."""
    root = Path(alpha_dir).absolute()
    code = region_name(region.region if isinstance(region, RegionSpec) else region)
    folder = root / code
    if root.name != "alphas" or not folder.is_dir() or folder.is_symlink() or code == "DEFAULT":
        raise AlphaMetaError(f"{folder}: expected alphas/{code}/")
    pairs = {}
    for path in sorted(folder.iterdir()):
        if path.suffix in (".py", ".json"):
            if not path.is_file() or path.is_symlink():
                raise AlphaMetaError(f"{path}: expected a regular file")
            pairs.setdefault(path.stem, set()).add(path.suffix)
    if not pairs:
        raise AlphaMetaError(f"{folder}: no alpha pairs")
    for name, suffixes in pairs.items():
        if suffixes != {".py", ".json"}:
            raise AlphaMetaError(f"{folder}: expected both {name}.json and {name}.py")
    return {name: load_alpha(folder / f"{name}.json", region=region) for name in pairs}
