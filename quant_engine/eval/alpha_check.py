"""Researcher checks against committed output from three Engine execution paths."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from importlib import import_module
from pathlib import Path

import numpy as np

from ..access import (Alpha, BaseDataset, FamilyRegistry, discover_alphas, load_alpha,
                      load_dataset, parse_family, parse_meta)
from ..access.context import DEFAULT_RAW_BUDGET_MB
from ..access.interactive import fixture_access
from ..api import Dag, Engine, OutputStore, Refusal, Status, region_store_root
from ..owned import ensure_target
from ..records import FULL_SNAPSHOT, RegionSpec
from ..runtime import partition_blocks
from ..utils.comparison import compare_stores
from ..utils.config import ConfigError, existing, path_of, read_yaml, region_name, resolve_region, take, typed
from ..utils.execution import release_engine, run_groups
from .access import workload
from .access.workload_fixture import FixtureSpec, build_workload_fixture, family_specs, fixture_ready


@dataclass(frozen=True)
class CheckConfig:
    alpha: Alpha
    fixture: Path
    work_dir: Path
    store: Path
    start: date
    end: date
    raw_budget_mb: float
    snapshot: str | None
    generate: FixtureSpec | None
    upstream: tuple[Alpha, ...]
    region_spec: RegionSpec | None = None
    dataset: BaseDataset | None = None


def _load_alpha(target, src, region):
    if isinstance(target, str):
        return load_alpha(existing(target, "alpha", src), region=region)
    take(target, ("module", "class", "meta"), "alpha.", src)
    module = import_module(typed(target["module"], str, "alpha.module", src))
    cls = getattr(module, typed(target["class"], str, "alpha.class", src))
    if not issubclass(cls, Alpha):
        raise ConfigError(f"{src}: alpha.class must derive from Alpha")
    return cls(parse_meta(target["meta"], src, region=region))


def _workspace_target(alpha_dir, data: BaseDataset, target: str, src: str) -> tuple[Alpha, tuple[Alpha, ...]]:
    """Validate every declared link, then select the target and its ancestors in execution order."""
    try:
        alphas = discover_alphas(alpha_dir, data.region_spec)
        dag = Dag(tuple(a.spec(data.registry) for a in alphas.values()))
    except (OSError, ImportError, AttributeError, SyntaxError, TypeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{src}: alpha: {exc}") from exc
    if target not in alphas:
        raise ConfigError(f"{src}: unknown alpha {target!r} in {data.region_spec.region}")
    needed = {target}
    for name in reversed(dag.order):
        if name in needed:
            needed.update(dag[name].parents)
    upstream = tuple(alphas[name] for name in dag.order if name in needed and name != target)
    return alphas[target], upstream


def load_config(path, *, dataset=None, alpha_dir=None) -> CheckConfig:
    raw, _ = read_yaml(path)
    src = str(path)
    workspace = raw.get("case") == "alpha_workspace"
    keys = ("case", "alpha", "start", "end", "work_dir")
    if workspace:
        take(raw, keys, "", src, optional=("raw_budget_mb", "region"))
        if dataset is None or alpha_dir is None:
            raise ConfigError(f"{src}: alpha_workspace requires --dataset and --alpha-dir")
    else:
        if dataset is not None or alpha_dir is not None:
            raise ConfigError(f"{src}: --dataset and --alpha-dir require case: alpha_workspace")
        take(raw, (*keys, "fixture"), "", src, optional=("raw_budget_mb", "snapshot", "store", "upstream", "region"))
        typed(raw["case"], str, "case", src, choices=("alpha_check",))
    budget = typed(raw.get("raw_budget_mb", DEFAULT_RAW_BUDGET_MB), float, "raw_budget_mb", src, low=0)
    if not math.isfinite(budget):
        raise ConfigError(f"{src}: raw_budget_mb must be finite")
    try:
        start, end = (date.fromisoformat(str(raw[k])) for k in ("start", "end"))
    except ValueError as exc:
        raise ConfigError(f"{src}: start and end must be ISO dates") from exc
    if start > end:
        raise ConfigError(f"{src}: start must be on or before end")
    region = region_name(raw["region"], src) if "region" in raw else None
    if workspace:
        data = load_dataset(dataset)
        spec = data.region_spec
        if region and region != spec.region:
            raise ConfigError(f"{src}: region {region} conflicts with dataset region {spec.region}")
        if not data.calendar.sessions_between(start, end):
            raise ConfigError(f"{src}: start and end contain no trading sessions")
        work = Path(typed(raw["work_dir"], str, "work_dir", src))
        output = work.resolve()
        for root in (data.catalog.root, Path(alpha_dir).resolve()):
            if output.is_relative_to(root) or root.is_relative_to(output):
                raise ConfigError(f"{src}: work_dir must be separate from the dataset and alpha directory")
        target = typed(raw["alpha"], str, "alpha", src)
        alpha, upstream = _workspace_target(alpha_dir, data, target, src)
        return CheckConfig(alpha, data.catalog.root, work, work / "checks", start, end, budget,
                           data.dataset_id, None, upstream, spec, data)

    work = path_of(raw["work_dir"], "work_dir", src)
    store = path_of(raw["store"], "store", src) if "store" in raw else work / "stores"
    snapshot = typed(raw["snapshot"], str, "snapshot", src) if "snapshot" in raw else None
    try:
        alpha = _load_alpha(raw["alpha"], src, region)
        upstream = tuple(_load_alpha(a, src, region) for a in typed(raw.get("upstream", []), list, "upstream", src))
        spec = resolve_region(alpha.region)
    except (ImportError, AttributeError, TypeError, ValueError, Refusal) as exc:
        raise ConfigError(f"{src}: alpha: {exc}") from exc
    names = {a.meta.name for a in upstream}
    for a in (*upstream, alpha):
        if a.region != alpha.region:
            raise ConfigError(f"{src}: upstream {a.meta.name} region {a.region} conflicts with {alpha.region}")
        missing = set(a.meta.parents) - names
        if missing:
            raise ConfigError(f"{src}: upstream missing {sorted(missing)}")
    fx = raw["fixture"]
    generate = None
    if isinstance(fx, dict):
        take(fx, ("workload",), "fixture.", src)
        generate = workload.load_config(existing(fx["workload"], "fixture.workload", src)).fixture
        fixture = work / "fixture"
    else:
        fixture = path_of(fx, "fixture", src)
        calendar = spec.calendar if spec else "calendar.json"
        if not (fixture / calendar).is_file():
            raise ConfigError(f"{src}: fixture needs {calendar}")
    try:
        if generate:
            families = family_specs(generate.instrument_mapping)
            registry = FamilyRegistry({name: parse_family(name, data) for name, data in families.items()})
        else:
            registry = FamilyRegistry.load(fixture / "families")
        Dag(tuple(a.spec(registry) for a in (*upstream, alpha)))
    except (Refusal, ValueError) as exc:
        raise ConfigError(f"{src}: alpha: {exc}") from exc
    return CheckConfig(alpha, fixture, work, store, start, end, budget, snapshot, generate, upstream, spec)


class _Trace:
    """Observe actual compute calls separately from speculative prefetch."""
    def __init__(self, ctx, used):
        self.ctx, self.used = ctx, used

    def __getattr__(self, name):
        return getattr(self.ctx, name)

    def read(self, name, lookback=1, fields=None):
        self._record(name, fields)
        return self.ctx.read(name, lookback, fields)

    def read_multi(self, name, fields=None, **kwargs):
        self._record(name, fields)
        return self.ctx.read_multi(name, fields, **kwargs)

    def _record(self, name, fields):
        source, columns = self.ctx._split(name, fields)
        self.used.update((source, c) for c in columns)


class _CheckedAlpha(Alpha):
    def __init__(self, alpha):
        super().__init__(alpha.meta)
        self.alpha = alpha
        self.used = set()
        self.daily = {}
        self.views = 0
        self.readonly = True

    def spec(self, registry, params=()):
        """Keep the original operator identity, policy and model when tracing compute."""
        spec = self.alpha.spec(registry, params)
        return replace(spec, operator=replace(spec.operator, fn=self.run))

    def compute(self, ctx):
        self.alpha.compute(_Trace(ctx, self.used))
        shared = ctx.access._day_series_meta.values()
        self.views += len(shared)
        for series, _ in shared:
            if any(a.flags.writeable for a in vars(series).values() if isinstance(a, np.ndarray)):
                self.readonly = False
        layouts = {**ctx.access._day_layouts, **ctx._layouts}
        self.daily[ctx.plan.requested_di] = {
            "axis_size": ctx.axis.size,
            "late_rows_dropped": sum(layout.late for layout in layouts.values()),
        }


def _run(cfg, alpha, root, days, mode):
    access = fixture_access(cfg, raw_budget_mb=cfg.raw_budget_mb)
    dag = Dag(tuple(a.spec(access.registry) for a in (*cfg.upstream, alpha)))
    engine = Engine(access.catalog, access.calendar, dag, OutputStore(root), access=access, region_spec=cfg.region_spec)
    stages = {}
    counts = Counter()
    try:
        for block in partition_blocks(days):
            if mode == "full":
                engine.prepare_block(block)
            for day in block:
                before = access.snapshot_stats()
                result = run_groups(engine, dag.order, day,
                                    read_mode="independent" if mode == "independent" else "shared_day")
                counts.update(result["statuses"].values())
                if mode == "incremental":
                    delta = workload._access_delta(access.snapshot_stats(), before)
                    stages[str(day)] = workload._stage_split(result["stages"], delta, result["wall_ms"])
            engine.release_block()
    finally:
        release_engine(engine)
    return stages, counts


def run_workspace(cfg: CheckConfig) -> dict:
    """Publish the selected group and its upstream closure to a reusable regional store."""
    ensure_target(cfg.work_dir)
    root = region_store_root(cfg.work_dir / "store", cfg.alpha.region)
    days = cfg.dataset.calendar.sessions_between(cfg.start, cfg.end)
    try:
        _, counts = _run(cfg, cfg.alpha, root, days, "full")
    except Refusal as exc:
        raise ConfigError(f"{cfg.alpha.meta.name}: {exc}") from exc
    return {"ok": not (counts["QUARANTINED"] or counts["UNAVAILABLE"]), **cfg.region_spec.trace,
            "dataset_id": cfg.dataset.dataset_id, "store": str(root), "status_counts": counts,
            "groups": [a.meta.name for a in (*cfg.upstream, cfg.alpha)], "use_days": len(days)}


def _compare(left, right, name, days, snapshot):
    checks = workload.compare_stores_numeric(left, [name], right, [name], days, snapshot)
    exact = compare_stores(left, right)
    semantic = exact["semantic_exact"] and exact["mask_exact"] and checks["nan_mask_exact"]
    parity = bool(checks["fresh_compared"] and checks["parity_ok"] and semantic and exact["max_abs_diff"] <= 1e-10)
    return {**exact, **checks, "semantic_exact": semantic, "parity_ok": parity}


def _lag_corr(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    x, y = a[valid], b[valid]
    if x.size > 1 and x.std() and y.std():
        return float(np.corrcoef(x, y)[0, 1])
    return None


def _diagnostics(store, checked, days, snapshot, warnings):
    meta = checked.meta
    totals = {c: Counter() for c in meta.outputs}
    ledger = []
    previous = None
    for day in days:
        rec = store.receipt(meta.name, str(day), snapshot)
        versions = rec.diagnostics.get("binding", {}).get("origin_inputs", rec.source_snapshots)
        row = {"day": str(day), "status": rec.status, "cutoff": rec.cutoff, "resolved_di": rec.resolved_di,
               "fallback_reason": rec.fallback_reason, "fallback_depth": rec.fallback_depth,
               "source_file_days": rec.source_file_days, "manifest_versions": list(dict.fromkeys(versions)),
               **checked.daily.get(day, {})}
        ledger.append(row)
        if rec.status != Status.FRESH:
            previous = None
            continue
        frame = store.read(rec)
        if previous is not None:
            _, i, j = np.intersect1d(previous["instrument_id"], frame["instrument_id"],
                                     assume_unique=True, return_indices=True)
        for c, counts in totals.items():
            x = frame[c].to_numpy()
            finite = np.isfinite(x)
            valid = x[finite]
            active = int(np.count_nonzero(valid))
            counts.update(axis=row["axis_size"], rows=len(x), valid=len(valid), active=active, zero=len(valid) - active,
                          inf_sanitized=rec.diagnostics.get("inf_sanitized", {}).get(c, 0))
            if valid.size:
                counts["outliers"] += int((np.abs(valid - valid.mean()) > 5 * valid.std()).sum())
            if {c + "__filled", c + "__absent"} <= set(frame.columns):
                filled, absent = frame[c + "__filled"].to_numpy(), frame[c + "__absent"].to_numpy()
                counts.update(filled=int(filled.sum()), absent=int(absent.sum()),
                              observed=int((finite & ~filled & ~absent).sum()))
            else:
                counts["unmarked"] += 1
            if previous is not None:
                corr = _lag_corr(previous[c].to_numpy()[i], x[j])
                if corr is not None:
                    counts.update(corr=corr, pairs=1)
        previous = frame

    columns = {}
    for c, n in totals.items():
        rows = n["rows"]
        columns[c] = {
            "coverage_pct": 100 * rows / n["axis"] if n["axis"] else None,
            "rows": rows, "active": n["active"], "zero": n["zero"], "finite": n["valid"],
            "active_pct": 100 * n["active"] / rows if rows else None,
            "zero_pct": 100 * n["zero"] / rows if rows else None,
            "finite_pct": 100 * n["valid"] / rows if rows else None,
            **{k + "_pct": 100 * n[k] / rows if rows and not n["unmarked"] else None
               for k in ("observed", "filled", "absent")},
            "nan_pct": 100 * (rows - n["valid"]) / rows if rows else None,
            "inf_sanitized": n["inf_sanitized"],
            "outlier_pct": 100 * n["outliers"] / n["valid"] if n["valid"] else None,
            "lag1_autocorr": n["corr"] / n["pairs"] if n["pairs"] else None,
        }
    missing = [c for c, n in totals.items() if n["unmarked"]]
    if missing:
        warnings.append(f"{', '.join(missing)} missing LT-003 §5 __filled/__absent marks. "
                        "Replace emit_rows with ctx.emit(series.with_values(...)).")
    return ledger, columns


def _working_set(cfg, checked, registry, warnings):
    daily = [r for a in (*cfg.upstream, checked) for r in a.meta.reads
             if r.kind == "family" and registry[r.source].grain == FULL_SNAPSHOT]
    width = max((r.lookback for r in daily), default=0)
    fields = len({(r.source, f) for r in daily for f in r.fields})
    sources = len({r.source for r in daily})
    n = max((row["axis_size"] for row in checked.daily.values()), default=0)
    if cfg.generate:
        n = max(n, cfg.generate.tickers)
    # Two panel windows with validity and coverage, plus raw values and three int64 keys.
    required = width * n * (2 * (9 * fields + sources) + 8 * (fields + 3 * sources)) / 2**20
    recommended = math.ceil(required)
    if cfg.raw_budget_mb < required:
        warnings.append(f"raw_budget_mb={cfg.raw_budget_mb:g} below single-window working set "
                        f"({required:.3f} MiB). Recommended raw_budget_mb >= {recommended}.")
    return {"lookback": width, "tickers": n, "daily_fields": fields, "estimated_mb": required,
            "raw_budget_mb": cfg.raw_budget_mb, "recommended_raw_budget_mb": recommended}


def run_check(cfg: CheckConfig) -> dict:
    if cfg.dataset:
        ensure_target(cfg.work_dir)
    if cfg.generate:
        if cfg.fixture.exists() and not fixture_ready(cfg.fixture, cfg.generate):
            raise ConfigError("fixture differs from the requested workload. Choose another work_dir.")
        build_workload_fixture(cfg.fixture, cfg.generate)
    access = fixture_access(cfg, raw_budget_mb=cfg.raw_budget_mb)
    days = access.calendar.sessions_between(cfg.start, cfg.end)
    if not days:
        raise ConfigError("start and end contain no trading sessions")
    snapshot = access.catalog.snapshot
    root = cfg.store / datetime.now().strftime("check-%Y%m%d-%H%M%S-%f")
    stores = {m: region_store_root(root / m / "store", cfg.alpha.region) if cfg.region_spec else root / m
              for m in ("full", "incremental", "independent")}
    full, incremental, independent = stores.values()
    checked = _CheckedAlpha(cfg.alpha)
    meta = checked.meta
    stages = {}
    try:
        _run(cfg, cfg.alpha, full, days, "full")
        for day in days:
            daily, _ = _run(cfg, checked, incremental, [day], "incremental")
            stages.update(daily)
        _run(cfg, cfg.alpha, independent, days, "independent")
    except Refusal as exc:
        raise ConfigError(f"{meta.name}: {exc}") from exc
    except ValueError as exc:
        if "read-only" not in str(exc):
            raise
        raise ConfigError(f"{meta.name}: attempted to modify a read-only shared view. "
                          "Use series.with_values(...) or copy before writing.") from exc
    comparisons = {
        "full_vs_incremental": _compare(full, incremental, meta.name, days, snapshot),
        "shared_day_vs_independent": _compare(full, independent, meta.name, days, snapshot),
    }
    warnings = []
    ledger, columns = _diagnostics(OutputStore(incremental), checked, days, snapshot, warnings)
    declared = {(r.source, f) for r in meta.reads for f in r.fields}
    unused = sorted(f"{s}.{f}" for s, f in declared - checked.used)
    if unused and checked.daily:
        warnings.append(f"Unused ReadDecl fields in compute(). Check {', '.join(unused)}.")
    if not checked.readonly:
        warnings.append("Shared views are writable. Check read-only protection before sharing.")
    budget = _working_set(cfg, checked, access.registry, warnings)
    counts = Counter(row["status"].value for row in ledger)
    ok = (checked.readonly and counts[Status.FRESH] == len(days)
          and all(c["parity_ok"] for c in comparisons.values()))
    binding = cfg.region_spec.trace if cfg.region_spec else {"region": "DEFAULT", "model_id": None, "factor_count": None}
    report = {
        **binding, "stores": {mode: str(path) for mode, path in stores.items()},
        "alpha": meta.name, "version": meta.version, "snapshot": snapshot, "store": str(root),
        "reads": [asdict(r) for r in meta.reads], "pit": ledger, "statuses": counts,
        "equivalence": comparisons, "columns": columns, "stages_ms": stages,
        "shared_views": checked.views, "readonly": checked.readonly if checked.views else None,
        "working_set": budget, "warnings": warnings, "ok": ok,
    }
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    artifact = cfg.work_dir / "alpha_check.json"
    artifact.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    coverage = ("rows", "active", "zero", "finite", "active_pct", "zero_pct", "finite_pct")
    return {"ok": ok, "artifact": str(artifact), **binding, "summary": list(_summary_lines(report)),
            "columns": {name: {k: data[k] for k in coverage} for name, data in columns.items()}}


def _number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def _summary_lines(report):
    pit = report["pit"]
    status = "  ".join(f"{k}={v}" for k, v in report["statuses"].items())
    yield f"Alpha check  {report['alpha']} v{report['version']}  {pit[0]['day']} .. {pit[-1]['day']}  {status}"
    yield f"Binding  region={report['region']}  model_id={report['model_id']}  factor_count={report['factor_count']}"
    late = sum(r.get("late_rows_dropped", 0) for r in pit)
    versions = {v for row in pit for v in row["manifest_versions"]}
    yield (f"PIT  {report['snapshot']}  cutoff {pit[0]['cutoff']} .. {pit[-1]['cutoff']}  "
           f"{len(versions)} manifest versions  {late} late rows dropped")
    for r in report["reads"]:
        yield f"  {r['source']}  W={r['lookback']}  {', '.join(r['fields'])}"
    for label, check in report["equivalence"].items():
        yield (f"{label.replace('_', ' ')}  max_abs_diff={check['max_abs_diff']:.3g}  "
               f"min Spearman Rank IC={_number(check['min_rank_ic'], 6)}  "
               f"semantic={check['semantic_exact']}  parity={check['parity_ok']}  bitwise={check['bitwise_equal']}")
    yield "Field            cover% active%   zero% finite% observed% filled% absent%    NaN% inf_sanitized  |z|>5%    lag-1"
    for c, v in report["columns"].items():
        yield (f"{c:<16} {_number(v['coverage_pct']):>6} {_number(v['active_pct']):>7} "
               f"{_number(v['zero_pct']):>7} {_number(v['finite_pct']):>7} {_number(v['observed_pct']):>9} "
               f"{_number(v['filled_pct']):>7} {_number(v['absent_pct']):>7} {_number(v['nan_pct']):>7} "
               f"{v['inf_sanitized']:>13} {_number(v['outlier_pct']):>7} {_number(v['lag1_autocorr']):>8}")
    stages = report["stages_ms"].values()
    names = ("read", "layout_map", "gather", "align", "kernel", "write_commit")
    means = (f"{k.replace('_', '/')}={np.mean([s[k + '_ms'] for s in stages]):.2f}" for k in names)
    yield "Daily mean ms  " + "  ".join(means)
    yield f"Shared views {report['shared_views']}  read-only={report['readonly']}"
    for warning in report["warnings"]:
        yield f"WARN {warning}"
