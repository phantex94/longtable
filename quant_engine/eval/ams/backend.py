"""Read a regional backend and bind trusted Python to a namespaced alpha contract."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from datetime import date, time
from pathlib import Path
from types import ModuleType

from ...access import Alpha, AlphaMeta, BaseDataset, parse_meta
from ...access.alpha import LEVELS, alpha_class
from ...operators.barra import BarraAlpha
from ...records import AlphaSpec, RegionSpec, alpha_identity
from ...utils.config import ConfigError, parse_region, read_yaml, take, typed
from ...utils.taxonomy import normalize_tags
from .files import decode

STATUSES = ("staged", "approved", "deprecated")
TRANSITIONS = {"staged": "approved", "approved": "deprecated"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*")


def component(value: str, member: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value) or "__" in value or value.endswith("_"):
        raise ConfigError(f"invalid {member}: {value!r}")
    return value


def _group(owner: str, name: str) -> str:
    return f"{component(owner, 'owner')}__{component(name, 'name')}"


def _bind(raw: dict, path: Path, region: str, owner: str) -> AlphaMeta:
    if not isinstance(raw, dict) or raw.get("region", region) != region or raw.get("owner", owner) != owner:
        raise ConfigError(f"{path}: expected JSON with region {region} and owner {owner}")
    meta = parse_meta(dict(raw, region=region, owner=owner), str(path))
    if not VERSION.fullmatch(meta.version):
        raise ConfigError(f"{path}: invalid version {meta.version!r}")
    if any(not r.fields or any(not f.strip() for f in r.fields) or not isinstance(r.source, str)
           or not r.source.strip() or isinstance(r.lookback, bool) for r in meta.reads):
        raise ConfigError(f"{path}: expected named reads with non-empty fields and integer lookbacks")
    aliases = {}
    for name in meta.parents:
        if "__" in name:
            _group(*name.split("__", 1))
        else:
            aliases[name] = _group(owner, name)
    reads = tuple(replace(r, source=aliases.get(r.source, r.source)) for r in meta.reads)
    anchor = meta.anchor
    if anchor and anchor.get("family") in aliases:
        anchor = {"family": aliases[anchor["family"]]}
    return replace(meta, name=_group(owner, meta.name), reads=reads, parent_aliases=aliases, anchor=anchor)


def _regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"{path}: expected a regular file")
    return path.read_bytes()


def _checked_code(source: bytes, path: Path):
    """Reject direct storage and dynamic loading APIs before executing any module code."""
    tree = ast.parse(source, filename=str(path))
    blocked = {"open", "open_file", "fromfile", "tofile", "memmap", "load", "loadtxt", "genfromtxt",
               "save", "savez", "savez_compressed", "savetxt", "load_dataset", "open_context", "load_alpha",
               "eval", "exec", "compile", "__import__", "__builtins__", "getattr", "globals", "locals",
               "import_module", "system", "popen", "to_parquet", "to_csv", "ParquetFile", "FileSystem",
               "open_dataset", "dataset", "DataSource", "OutputStore", "DataAccess", "Catalog", "dump", "exit", "quit"}
    modules = {"os", "sys", "io", "pathlib", "shutil", "glob", "tempfile", "builtins", "importlib", "runpy",
               "subprocess", "socket", "urllib", "requests", "fsspec", "pickle", "sqlite3", "shelve", "ctypes"}

    def forbidden(name):
        return name in blocked or (name.startswith(("scan_", "write_", "sink_", "read_")) and name != "read_multi")

    for node in ast.walk(tree):
        violation = False
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom):
                violation = node.level or any(forbidden(n) or n == "*" for n in names)
                names = [node.module or ""]
            violation = violation or any(n.split(".")[0] in modules for n in names)
        elif isinstance(node, ast.Name):
            violation = forbidden(node.id)
        elif isinstance(node, ast.Attribute):
            violation = forbidden(node.attr) or node.attr in {"__dict__", "catalog", "_inputs", "_frames"}
            if node.attr == "access":
                violation = not (isinstance(node.value, ast.Name) and node.value.id == "quant_engine")
        if violation:
            raise ConfigError(f"{path}:{node.lineno}: unsafe alpha I/O or dynamic access, use ctx.read or ctx.read_multi")
    return compile(tree, str(path), "exec", dont_inherit=True)


@dataclass(frozen=True)
class Version:
    meta: AlphaMeta
    metadata: bytes
    source: bytes
    submission: dict

    @property
    def identity(self) -> str:
        return alpha_identity(self.meta.region, self.meta.name, self.meta.version, None)

    @property
    def relative(self) -> Path:
        return Path("alphas", self.meta.level, self.meta.name, self.meta.version)

    def load(self, market: RegionSpec, mode: str | None = None) -> Alpha:
        meta = self.meta
        path = Path(meta.source).with_suffix(".py")
        module = ModuleType(f"qe_alpha_{meta.region}_{meta.name}_{meta.version}")
        module.__file__ = str(path)
        code = _checked_code(self.source, path)
        try:
            exec(code, vars(module))
            implementation = alpha_class(vars(module), path)
            alpha = implementation.from_meta(meta, market)
        except Exception as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        if not isinstance(alpha, implementation) or alpha.meta != meta:
            raise ConfigError(f"{path}: from_meta must preserve the submitted contract")
        if type(alpha).compute is Alpha.compute:
            raise ConfigError(f"{path}: alpha must implement compute(ctx)")
        operator = alpha.operator()
        if (operator.context != meta or operator.version != meta.version
                or operator.name != self.submission.get("operator", operator.name)):
            raise ConfigError(f"{path}: operator differs from the submitted version")
        if isinstance(alpha, BarraAlpha) and meta.level == "L2" and mode:
            alpha.runner.policy = replace(alpha.runner.policy, decomp_mode=mode)
        return alpha

    def spec(self, data: BaseDataset, alpha: Alpha) -> AlphaSpec:
        """Require the engine graph to honor the submitted reads, identity and schema."""
        spec = alpha.spec(data.registry)
        declared = Alpha.spec(alpha, data.registry, spec.params)
        model = data.region_spec.barra if spec.barra else None
        expected = replace(declared, barra=model, decomp_mode=spec.decomp_mode)
        identity = alpha_identity(self.meta.region, self.meta.name, self.meta.version, spec.decomp_mode)
        if spec != expected or spec.operator.context != self.meta or spec.alpha_id != identity:
            raise ConfigError(f"{self.identity}: engine spec differs from submitted contract")
        return spec


def candidate(path: Path, owner: str, market: RegionSpec) -> Version:
    if path.is_dir():
        path = path / "alpha.json"
    if path.suffix not in (".json", ".py"):
        raise ConfigError(f"{path}: --alpha needs a paired .json or .py file")
    path = path.with_suffix(".json").absolute()
    folder = path.parent
    if folder.parent.name == "alphas" and folder.name != market.region:
        raise ConfigError(f"{path}: workspace region must match {market.region}")
    metadata = _regular(path)
    raw = decode(path, metadata)
    meta = _bind(raw, path, market.region, owner)
    if path.stem != raw["name"] and (path.stem != "alpha" or folder.parent.name == "alphas"):
        raise ConfigError(f"{path}: name must match the file name")
    return Version(meta, metadata, _regular(path.with_suffix(".py")), {})


def _installed(path: Path, root: Path, market: RegionSpec) -> Version:
    record = path / "submission.json"
    row = decode(record, _regular(record))
    take(row, ("alpha_id", "owner", "operator", "status", "parents", "eval_ref", "eval_status"), "", str(record),
         optional=("data_source_type", "check"))
    typed(row["operator"], str, "operator", str(record))
    typed(row["status"], str, "status", str(record), choices=STATUSES)
    typed(row["parents"], dict, "parents", str(record))
    for key, value in row["parents"].items():
        typed(value, str, f"parents.{key}", str(record))
    for key in ("eval_ref", "eval_status"):
        if row[key] is not None:
            typed(row[key], str, key, str(record))
    if "data_source_type" in row:
        tags = normalize_tags({"data_source_type": row["data_source_type"]}, str(record))
        row["data_source_type"] = tags["data_source_type"]
    if "check" in row:
        check = take(row["check"], ("dataset_id", "start", "end", "parity_ok", "bitwise_ok"), "check.", str(record))
        typed(check["dataset_id"], str, "check.dataset_id", str(record))
        typed(check["parity_ok"], bool, "check.parity_ok", str(record), choices=(True,))
        typed(check["bitwise_ok"], bool, "check.bitwise_ok", str(record))
        if date.fromisoformat(check["end"]) < date.fromisoformat(check["start"]):
            raise ConfigError(f"{record}: check.end precedes check.start")
    version = replace(candidate(path, row["owner"], market), submission=row)
    if path != root / version.relative or row["alpha_id"] != version.identity:
        raise ConfigError(f"{path}: version path and submission must match {version.identity}")
    if set(row["parents"]) != set(version.meta.parents):
        raise ConfigError(f"{record}: parents disagree with the declared reads")
    return version


def _directories(path: Path):
    for child in sorted(path.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_symlink() or not child.is_dir():
            raise ConfigError(f"{child}: expected a regular directory")
        yield child


@dataclass(frozen=True)
class Backend:
    root: Path
    market: RegionSpec
    versions: dict[str, Version]

    @classmethod
    def read(cls, root: Path) -> Backend:
        root = root.resolve()
        if (root / "region.yaml").is_symlink() or (root / "alphas").is_symlink():
            raise ConfigError(f"{root}: backend members cannot be symlinks")
        path = root / "region.yaml"
        market = parse_region(read_yaml(path, unique_keys=True)[0], str(path))
        versions = {}
        if (root / "alphas").exists():
            for level in _directories(root / "alphas"):
                if level.name not in LEVELS:
                    raise ConfigError(f"{level}: expected L1, L2 or L3")
                for group in _directories(level):
                    for path in _directories(group):
                        version = _installed(path, root, market)
                        if version.identity in versions:
                            raise ConfigError(f"{path}: duplicate version {version.identity}")
                        versions[version.identity] = version
        return cls(root, market, versions)

    def bind_dataset(self, data: BaseDataset) -> BaseDataset:
        actual, expected = data.region_spec, self.market
        roles = ("basis_family", "exposure_family", "weight_family")
        families = {key: getattr(expected.barra, key).replace(f"barra/{expected.region}/", "barra/", 1)
                    for key in roles}
        model = replace(expected.barra, **families)
        clock = time.fromisoformat(expected.cutoff_time).isoformat()
        market = replace(expected, cutoff_time=clock, barra=model)
        bound = replace(actual.barra, decomp_mode=model.decomp_mode, bundle_mask=model.bundle_mask)
        if replace(actual, barra=bound) != market:
            raise ConfigError(f"{self.root}: dataset region, clock or ordered Barra model differs from region.yaml")
        return replace(data, region_spec=market)


def decision_days(data: BaseDataset, dag):
    """Skip only the history sessions required by the longest declared PIT window."""
    lag = max(1 + source.di_shift_back_days + source.lookback_sessions
              for spec in dag.alphas.values() for source in spec.sources)
    days = data.calendar.sessions[lag:]
    if not days:
        raise ConfigError(f"{data.dataset_id}: no decision days after {lag} history sessions")
    return days
