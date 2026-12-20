"""Base Alpha class and its JSON metadata: one .py with one subclass + one .json per alpha.

The JSON declares reads (families or upstream alphas), outputs, anchor and
sample policy; the planner and fallback rules see only what is declared.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..records import RESERVED_OUTPUT_COLUMNS, AlphaSpec, Operator, Reason, Refusal
from ..utils.config import region_name
from ..utils.dictionary import OutputField, validate_tags
from .family import FamilyRegistry
from .series import SAMPLE_POLICIES

LEVELS = ("L1", "L2", "L3")
META_KEYS = {"name", "version", "level", "outputs", "reads", "anchor", "sample_policy", "params", "description", "region"}
OUTPUT_KEYS = {"name", "dtype", "semantic", "tags"}


class AlphaMetaError(ValueError):
    """Alpha JSON invalid; names the file and member."""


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
    output_fields: tuple[OutputField, ...] = ()

    def __post_init__(self) -> None:
        source = self.source or self.name
        region_name(self.region, source)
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
        _need(not any(o.endswith(("__filled", "__absent")) for o in self.outputs), source, "outputs",
              "names ending in '__filled' / '__absent' are reserved")
        if not self.output_fields:
            object.__setattr__(self, "output_fields", tuple(OutputField(o) for o in self.outputs))
        else:
            _need(tuple(f.name for f in self.output_fields) == self.outputs, source, "output_fields",
                  "must match outputs in name and order")
            for f in self.output_fields:
                try:
                    validate_tags(f.tags, f"{source}:{f.name}")
                except ValueError as exc:
                    raise AlphaMetaError(str(exc)) from exc

    @property
    def parents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.source for r in self.reads if r.kind == "alpha"))

    def bind_region(self, region: str) -> AlphaMeta:
        """Instantiate a template without relabelling an already-bound alpha."""
        if self.region not in ("DEFAULT", region):
            raise Refusal(Reason.INVALID_INPUT, {"alpha": self.name, "alpha_region": self.region, "region": region})
        return replace(self, region=region)


def _need(cond: bool, src: str, member: str, why: str) -> None:
    if not cond:
        raise AlphaMetaError(f"{src}: member '{member}' {why}")


def _parse_outputs(raw_outputs: Any, src: str) -> tuple[tuple[str, ...], tuple[OutputField, ...]]:
    _need(isinstance(raw_outputs, list) and raw_outputs, src, "outputs", "must be a non-empty list of outputs")
    names, fields = [], []
    for k, item in enumerate(raw_outputs):
        if isinstance(item, str) and item:
            names.append(item)
            fields.append(OutputField(item))
        elif isinstance(item, dict):
            extra = sorted(set(item) - OUTPUT_KEYS)
            _need(not extra, src, f"outputs[{k}].{','.join(extra)}", "is not an output member")
            name = item.get("name")
            _need(isinstance(name, str) and name, src, f"outputs[{k}].name", "is required text")
            dtype = item.get("dtype", "float64")
            _need(isinstance(dtype, str) and dtype, src, f"outputs[{k}].dtype", "must be text")
            semantic = item.get("semantic")
            _need(semantic is None or isinstance(semantic, str), src, f"outputs[{k}].semantic", "must be text or null")
            try:
                tags = validate_tags(item.get("tags"), f"{src}:outputs[{k}]")
            except ValueError as exc:
                raise AlphaMetaError(str(exc)) from exc
            names.append(name)
            fields.append(OutputField(name, dtype, semantic, tags))
        else:
            raise AlphaMetaError(f"{src}: member 'outputs[{k}]' must be a column name or {{name, dtype, semantic, tags}}")
    _need(len(set(names)) == len(names), src, "outputs", "must be unique")
    return tuple(names), tuple(fields)


def parse_meta(raw: dict, src: str = "<memory>", *, region: str | None = None) -> AlphaMeta:
    _need(isinstance(raw, dict), src, "<root>", "must be a JSON object")
    unknown = sorted(set(raw) - META_KEYS)
    _need(not unknown, src, ",".join(unknown), f"is not an alpha member (allowed: {sorted(META_KEYS)})")
    for key in ("name", "version"):
        _need(isinstance(raw.get(key), str) and raw[key], src, key, "is required text")
    _need(raw.get("level") in LEVELS, src, "level", f"must be one of {LEVELS}")
    outputs, output_fields = _parse_outputs(raw.get("outputs"), src)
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
    meta = AlphaMeta(raw["name"], raw["version"], level, outputs, tuple(reads), anchor, sample, params,
                     raw.get("description"), src, raw.get("region", "DEFAULT"), output_fields)
    return meta if region is None else meta.bind_region(region)


class Alpha:
    """Derive one class per alpha file and implement compute(ctx) with ctx.read / ctx.align / ctx.emit."""

    def __init__(self, meta: AlphaMeta):
        self.meta = meta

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


def load_alpha(json_path: Path | str, *, region: str | None = None) -> Alpha:
    """`<name>.json` + `<name>.py` holding exactly one subclass of Alpha."""
    json_path = Path(json_path)
    code = json_path.with_suffix(".py")
    if not code.is_file():
        raise AlphaMetaError(f"{json_path}: no sibling {code.name}")
    meta = parse_meta(json.loads(json_path.read_text()), str(json_path), region=region)
    module_name = f"qe_alpha_{json_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
               if issubclass(c, Alpha) and c is not Alpha and c.__module__ == module_name]
    if len(classes) != 1:
        raise AlphaMetaError(f"{code}: must define exactly one Alpha subclass, found {[c.__name__ for c in classes]}")
    return classes[0](meta)


def load_alphas(folder: Path | str, *, region: str | None = None) -> list[Alpha]:
    return [load_alpha(p, region=region) for p in sorted(Path(folder).glob("*.json"))]
