"""Gate workspace submissions and publish backend changes and the unified index."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ...access import Alpha, BaseDataset, load_dataset
from ...access.context import DEFAULT_RAW_BUDGET_MB
from ...api import Dag
from ...utils.config import ConfigError
from ..alpha_check import CheckConfig, run_check
from .backend import TRANSITIONS, Backend, Version, candidate, decision_days
from .files import decode, encode, pending, publish, writer
from .index import merge_index, read_index


def _parents(backend: Backend, version: Version) -> dict[str, str]:
    parents = {}
    for name in version.meta.parents:
        candidates = [v for v in backend.versions.values() if v.meta.name == name]
        owner, local = name.split("__", 1)
        sibling = Path(version.meta.source).with_name(local + ".json")
        if sibling.is_file() and owner == version.meta.owner:
            pin = decode(sibling)["version"]
            candidates = [v for v in candidates if v.meta.version == pin]
        if len(candidates) != 1:
            raise ConfigError(f"{version.identity}: need one registered parent {name}, pin it with a sibling JSON")
        parents[name] = candidates[0].identity
    return parents


def _gate(backend: Backend, version: Version, alpha: Alpha, data: BaseDataset, *, dry_run: bool) -> dict:
    selected = {}

    def include(current):
        name = current.meta.name
        if name in selected and selected[name].identity != current.identity:
            raise ConfigError(f"{version.identity}: inconsistent upstream versions for {name}")
        if name not in selected:
            selected[name] = current
            for ref in current.submission["parents"].values():
                include(backend.versions[ref])

    include(version)
    alphas = {name: alpha if v is version else v.load(data.region_spec) for name, v in selected.items()}
    dag = Dag(tuple(selected[name].spec(data, a) for name, a in alphas.items()))
    days = decision_days(data, dag)
    if dry_run:
        return {}
    with TemporaryDirectory(prefix="alpha-check-") as folder:
        work = Path(folder)
        upstream = tuple(alphas[name] for name in dag.order if name != version.meta.name)
        cfg = CheckConfig(alpha, data.catalog.root, work, work / "checks", days[0], days[-1], DEFAULT_RAW_BUDGET_MB,
                          data.dataset_id, None, upstream, data.region_spec, data)
        result = run_check(cfg)
        report = json.loads(Path(result["artifact"]).read_bytes())
    if not result["ok"]:
        raise ConfigError(f"{version.identity}: alpha check failed, statuses={report['statuses']}")
    comparisons = report["equivalence"].values()
    return dict(dataset_id=data.dataset_id, start=str(days[0]), end=str(days[-1]),
                parity_ok=all(c["parity_ok"] for c in comparisons),
                bitwise_ok=all(c["bitwise_equal"] for c in comparisons))


def _submit(args, backend: Backend) -> Version:
    if not args.owner or args.status == "deprecated":
        raise ConfigError("alpha submit requires --owner and accepts --status staged or approved")
    version = candidate(Path(args.alpha), args.owner, backend.market)
    if version.identity in backend.versions or (backend.root / version.relative).exists():
        raise ConfigError(f"{version.identity}: immutable version already exists")
    data = backend.bind_dataset(load_dataset(args.dataset)) if args.dataset else None
    if data and any(p.resolve().is_relative_to(data.catalog.root) for p in (args.registry, backend.root)):
        raise ConfigError("backend and registry must be outside the read-only dataset")
    alpha = version.load(data.region_spec if data else backend.market)
    record = dict(alpha_id=version.identity, owner=args.owner, operator=alpha.operator().name,
                  status=args.status or "staged",
                  parents=_parents(backend, version), eval_ref=args.eval_ref, eval_status=args.eval_status)
    version = replace(version, submission=record)
    if data:
        tags = sorted({data.registry[r.source].data_source_type for r in version.meta.reads
                       if r.kind == "family" and data.registry[r.source].data_source_type})
        if tags:
            record["data_source_type"] = tags
        record["check"] = _gate(backend, version, alpha, data, dry_run=args.dry_run)
    return version


def _promote(args, backend: Backend) -> Version:
    version = backend.versions.get(args.alpha)
    if not version or args.owner or args.dataset:
        raise ConfigError("alpha promote requires the full registered --alpha ID, --backend, --registry and --status")
    status = version.submission["status"]
    if not args.status or TRANSITIONS.get(status) != args.status:
        raise ConfigError(f"{version.identity}: disallowed transition {status} -> {args.status}")
    record = dict(version.submission, status=args.status)
    for key in ("eval_ref", "eval_status"):
        if getattr(args, key) is not None:
            record[key] = getattr(args, key)
    version.load(backend.market)
    return replace(version, submission=record)


def _install(root: Path, version: Version, staged_index: Path, registry: Path, *, promote: bool) -> None:
    target = root / version.relative
    if promote:
        record = target / "submission.json"
        original = record.read_bytes()
        publish(record, encode(version.submission))
        try:
            staged_index.replace(registry)
        except BaseException:
            publish(record, original)
            raise
        return
    if target.exists():
        raise ConfigError(f"{target}: immutable version already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".incoming-") as folder:
        staging = Path(folder) / "version"
        staging.mkdir()
        (staging / "alpha.py").write_bytes(version.source)
        (staging / "alpha.json").write_bytes(version.metadata)
        (staging / "submission.json").write_bytes(encode(version.submission))
        staging.rename(target)
        try:
            staged_index.replace(registry)
        except BaseException:
            target.rename(staging)
            raise


def _updated(backend: Backend, version: Version) -> Backend:
    return replace(backend, versions={**backend.versions, version.identity: version})


def _rebase(backend: Backend, version: Version) -> Backend:
    """Retain concurrent additions only if every checked version is still identical."""
    current = Backend.read(backend.root)
    if current.market != backend.market or any(current.versions.get(k) != v for k, v in backend.versions.items()):
        raise ConfigError(f"{backend.root}: backend changed during validation, retry")
    if version.identity not in backend.versions and version.identity in current.versions:
        raise ConfigError(f"{version.identity}: immutable version already exists")
    return _updated(current, version)


def update(args) -> dict:
    """Validate before writing, then serialize publication across all regions of this index."""
    registry = args.registry
    sync = args.action == "sync"
    roots = args.backend if sync else [args.backend]
    backends = [Backend.read(path) for path in roots]
    if any(registry.resolve().is_relative_to(b.root / "alphas") for b in backends):
        raise ConfigError("registry must be outside the immutable version tree")
    summary = {"registry": str(registry)}
    if sync:
        for backend in backends:
            for version in backend.versions.values():
                version.load(backend.market)
    else:
        backend, = backends
        version = _submit(args, backend) if args.action == "submit" else _promote(args, backend)
        summary.update(version.submission, path=str(backend.root / version.relative))
    if args.dry_run:
        updates = backends if sync else [_updated(backend, version)]
        merge_index(registry, read_index(registry, create=True), updates, sync=sync)
        return {}
    registry.parent.mkdir(parents=True, exist_ok=True)
    with writer(registry.parent):
        if sync:
            if any(Backend.read(b.root) != b for b in backends):
                raise ConfigError("backend changed during validation, retry")
            updates = backends
        else:
            updates = [_rebase(backend, version)]
        merged = merge_index(registry, read_index(registry, create=True), updates, sync=sync)
        with pending(registry, encode(merged)) as staged:
            if sync:
                staged.replace(registry)
            else:
                _install(backend.root, version, staged, registry, promote=args.action == "promote")
    return dict(summary, regions=list(merged["backends"]), alphas=len(merged["alphas"]), fields=len(merged["fields"]))
