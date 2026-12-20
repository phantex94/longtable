"""Validate a pinned regional production graph and execute it through the PIT engine."""
from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from ...access import BaseDataset, load_dataset
from ...access.alpha import LEVELS
from ...api import Dag, Engine, OutputStore, Refusal, region_store_root
from ...owned import ensure_target
from ...records import DECOMP_MODES
from ...runtime import alpha_bindings, partition_blocks
from ...utils.config import READ_MODES, ConfigError, list_of, read_yaml, region_name, take, typed
from ...utils.dictionary import build_indexes
from ...utils.execution import release_engine, run_groups
from ...utils.specs import field_lineage, spec_ref
from .backend import Backend, Version, component, decision_days
from .files import decode, encode, publish, writer
from .index import describe_version, merge_index, read_index


@dataclass(frozen=True)
class Execution:
    raw_budget_mb: float
    block_days: int
    read_mode: str
    max_fallback_depth: int | None


@dataclass(frozen=True)
class Plan:
    root: Path
    data: BaseDataset
    dag: Dag
    days: tuple[date, ...]
    execution: Execution
    frozen: dict
    approvals: dict[str, str]
    drivers: dict

    @property
    def state(self) -> Path:
        return self.root / "prod_state.json"

    @property
    def store(self) -> Path:
        return region_store_root(self.root / "store", self.data.region_spec.region)


def _execution(raw: dict, src: str) -> Execution:
    take(raw, ("raw_budget_mb",), "execution.", src, optional=("block_days", "read_mode", "max_fallback_depth"))
    budget = typed(raw["raw_budget_mb"], float, "execution.raw_budget_mb", src, low=0)
    if not math.isfinite(budget):
        raise ConfigError(f"{src}: execution.raw_budget_mb must be finite")
    block = typed(raw.get("block_days", 20), int, "execution.block_days", src, low=1)
    mode = typed(raw.get("read_mode", "shared_day"), str, "execution.read_mode", src, choices=READ_MODES)
    depth = None
    if "max_fallback_depth" in raw:
        depth = typed(raw["max_fallback_depth"], int, "execution.max_fallback_depth", src, low=0)
    return Execution(budget, block, mode, depth)


def _validate_flags(args) -> None:
    if args.action != "plan" and args.allow_staged:
        raise ConfigError("--allow-staged is only valid for prod plan")
    if (args.action == "daily") != (args.date is not None):
        raise ConfigError("--date is required only for prod daily")
    if args.action != "backfill" and (args.start or args.end):
        raise ConfigError("--start and --end require prod backfill")


def _days(args, data: BaseDataset, dag: Dag) -> tuple[date, ...]:
    days = decision_days(data, dag)
    if args.date:
        if args.date not in days:
            raise ConfigError(f"--date {args.date} is not a decision session")
        return (args.date,)
    start, end = args.start or days[0], args.end or days[-1]
    if start < days[0] or end > days[-1] or start > end:
        raise ConfigError(f"expected {days[0]} <= start <= end <= {days[-1]}")
    selected = data.calendar.sessions_between(start, end)
    if not selected:
        raise ConfigError("backfill range contains no sessions")
    return selected


def _select(raw: dict, src: str, backend: Backend, index: dict, allow_staged: bool):
    selected: dict[str, Version] = {}
    modes = {}
    for level in LEVELS:
        items = typed(raw[level], list, level, src)
        if level == "L1" and not items:
            raise ConfigError("L1 must declare at least one producer")
        for i, item in enumerate(items):
            where = f"{level}[{i}]."
            extra = ("barra_decomp",) if level == "L1" else ("inputs",)
            take(item, ("alpha_id",), where, src, optional=extra)
            ref = typed(item["alpha_id"], str, where + "alpha_id", src)
            version = backend.versions.get(ref)
            if not version or ref not in index["alphas"] or version.meta.level != level:
                raise ConfigError(f"{where}alpha_id: unknown {backend.market.region} {level} version {ref}")
            meta = version.meta
            status = index["alphas"][ref]["status"]
            if status != "approved" and not (allow_staged and status == "staged"):
                raise ConfigError(f"{ref} is {status}, expected approved")
            if meta.name in selected:
                raise ConfigError(f"duplicate producer {meta.name}")
            if "barra_decomp" in item:
                policy = take(item["barra_decomp"], ("mode",), where + "barra_decomp.", src)
                modes[meta.name] = typed(policy["mode"], str, where + "barra_decomp.mode", src, choices=DECOMP_MODES)
            missing = set(meta.parents) - selected.keys()
            if missing:
                raise ConfigError(f"{ref}: missing parents {sorted(missing)}")
            expected = [f"{selected[p].identity}.{f}" for p in meta.parents for f in meta.parent_fields(p)]
            if level == "L2" or "inputs" in item:
                inputs = list_of(item.get("inputs"), str, where + "inputs", src)
                if sorted(inputs) != sorted(expected):
                    raise ConfigError(f"{where}inputs: {ref} must read exactly {expected}")
            for field in expected:
                if field not in index["fields"]:
                    raise ConfigError(f"{ref}: unknown registry field {field}")
            selected[meta.name] = version
    return selected, modes


def _graph(data: BaseDataset, selected: dict[str, Version], modes: dict[str, str], depth: int | None):
    specs = []
    for version in selected.values():
        meta = version.meta
        mode = None
        if meta.level == "L2":
            mode = modes.get(meta.parents[0], data.region_spec.barra.decomp_mode)
        alpha = version.load(data.region_spec, mode)
        specs.append(version.spec(data, alpha))
    dag = Dag(tuple(specs))
    bindings = alpha_bindings(dag, depth, data.region_spec)
    resolved, groups, edges = {}, {}, []
    for name in dag.order:
        version, spec = selected[name], dag[name]
        binding = bindings[name]
        edges.extend(field_lineage(spec.alpha_id, spec.operator_version, binding))
        contract = dict(binding)
        if spec.parents:
            contract["dependencies"] = {p: spec_ref(dag[p].alpha_id) for p in spec.parents}
        resolved[version.identity] = dict(alpha_id=spec.alpha_id, spec_ref=spec_ref(spec.alpha_id),
                                          level=spec.level, version=version.meta.version, decomp_mode=spec.decomp_mode,
                                          operator_version=spec.operator_version, binding=contract)
        types = {data.registry[s.dataset].data_source_type for s in spec.sources}
        groups[spec.alpha_id] = describe_version(version, types - {None})
    fields, _ = build_indexes(groups, edges)
    drivers = defaultdict(dict)
    for field, column in fields.items():
        for driver in column["effective_tags"].get("economic_driver", []):
            drivers[driver][field] = column["group"]
    return dag, resolved, edges, drivers


def _previous(cfg: Plan) -> dict:
    if not cfg.state.exists():
        return {}
    state = decode(cfg.state)
    if any(state.get(k) != v for k, v in cfg.frozen.items()):
        raise ConfigError(f"{cfg.state}: frozen plan differs, use a new production_id for a shadow run")
    return state.get("last_run", {})


def plan(args) -> Plan:
    _validate_flags(args)
    path = args.config
    src = str(path)
    raw, _ = read_yaml(path, unique_keys=True)
    take(raw, ("production_id", "region", "dataset", "backend", "registry", "store_root", *LEVELS, "execution"),
         "", src, optional=("case",))
    typed(raw.get("case", "prod"), str, "case", src, choices=("prod",))
    execution = _execution(raw["execution"], src)
    region = region_name(raw["region"], src)

    def location(key):
        value = typed(raw[key], str, key, src)
        if not value or value != value.strip():
            raise ConfigError(f"{src}: {key} must be a non-empty path")
        target = path.parent / value
        if key in ("registry", "store_root") and target.is_symlink():
            raise ConfigError(f"{key} cannot be a symlink")
        return target.resolve()

    try:
        production_id = component(raw["production_id"], "production_id")
        root = location("store_root") / production_id
        registry = location("registry")
        backend = Backend.read(location("backend"))
        descriptor = location("dataset")
        data = backend.bind_dataset(load_dataset(descriptor))
        for source in (backend.root, data.catalog.root, registry, path.resolve()):
            if root.parent.is_relative_to(source) or source.is_relative_to(root.parent):
                raise ConfigError("store_root must be separate from manifest, dataset, backend and registry")
        if backend.market.region != region:
            raise ConfigError(f"region {region} disagrees with {backend.root}/region.yaml")
        index = read_index(registry)
        if merge_index(registry, index, [backend]) != index:
            raise ConfigError(f"{registry}: stale backend, status or field dictionary, run registry sync")
        selected, modes = _select(raw, src, backend, index, args.allow_staged)
        dag, resolved, edges, drivers = _graph(data, selected, modes, execution.max_fallback_depth)
        days = _days(args, data, dag)
        frozen = dict(production_id=production_id, **data.region_spec.trace, dataset_id=data.dataset_id,
                      backend=os.path.relpath(backend.root, root), registry=os.path.relpath(registry, root),
                      dataset=os.path.relpath(descriptor, root), max_fallback_depth=execution.max_fallback_depth,
                      resolved_versions=resolved, field_lineage=edges)
        approvals = {ref: index["alphas"][ref]["status"] for ref in resolved}
        cfg = Plan(root, data, dag, days, execution, frozen, approvals, drivers)
        for output in (cfg.state, cfg.root / "runs", cfg.store):
            if output.resolve() != output:
                raise ConfigError(f"{output}: production outputs cannot be symlinks")
        _previous(cfg)
        return cfg
    except (OSError, ImportError, KeyError, AttributeError, SyntaxError, TypeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{src}: {exc}") from exc


def _run(cfg: Plan, action: str) -> dict:
    data, options, dag = cfg.data, cfg.execution, cfg.dag
    engine = Engine(data.catalog, data.calendar, dag, OutputStore(cfg.store), region_spec=data.region_spec,
                    raw_budget_mb=options.raw_budget_mb, max_fallback_depth=options.max_fallback_depth)
    groups = {level: [n for n in dag.order if dag[n].level == level] for level in LEVELS}
    counts, by_group = Counter(), defaultdict(Counter)
    try:
        for block in partition_blocks(cfg.days, options.block_days):
            if len(block) > 1 and options.read_mode != "independent":
                engine.prepare_block(block)
            for day in block:
                for level, names in groups.items():
                    if not names:
                        continue
                    mode = options.read_mode
                    if level != "L1" and mode == "shared_day":
                        mode = "shared_rings"
                    result = run_groups(engine, names, day, read_mode=mode)
                    for name, status in result["statuses"].items():
                        counts[status] += 1
                        by_group[dag[name].alpha_id][status] += 1
            engine.release_block()
        return dict(action=action, start=str(cfg.days[0]), end=str(cfg.days[-1]), use_days=len(cfg.days),
                    status_counts=counts, by_group=by_group, kernel_runs=len(engine.kernel_runs),
                    ok=not (counts["QUARANTINED"] or counts["UNAVAILABLE"]))
    finally:
        release_engine(engine)


def _sleeves(cfg: Plan, last: dict) -> dict:
    sleeves = {}
    for driver, fields in cfg.drivers.items():
        counts = Counter()
        for identity in fields.values():
            counts.update(last.get("by_group", {}).get(identity, {}))
        fresh = 100 * counts["FRESH"] / counts.total() if counts else None
        sleeves[driver] = dict(fields=sorted(fields), field_count=len(fields), status_counts=counts, fresh_pct=fresh)
    return sleeves


def execute(cfg: Plan, action: str) -> dict:
    try:
        ensure_target(cfg.root.parent)
        ensure_target(cfg.root)
        with writer(cfg.root):
            last = _previous(cfg)
            state = dict(cfg.frozen, approvals=cfg.approvals, execution=asdict(cfg.execution),
                         sleeves=_sleeves(cfg, last), last_run=last)
            if action == "plan" or not cfg.state.exists():
                publish(cfg.state, encode(state))
            if action != "plan":
                last = _run(cfg, action)
                state.update(sleeves=_sleeves(cfg, last), last_run=last)
                publish(cfg.state, encode(state))
        return dict(command=f"prod {action}", production_id=cfg.root.name, prod_state=str(cfg.state),
                    store=str(cfg.store), **cfg.data.region_spec.trace, dataset_id=cfg.data.dataset_id,
                    groups=list(cfg.dag.order), approvals=cfg.approvals,
                    **(last if action != "plan" else {"sleeves": state["sleeves"]}))
    except (OSError, KeyError, AttributeError, TypeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{cfg.state}: {exc}") from exc
