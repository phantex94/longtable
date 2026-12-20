"""Minimal Alpha Management System (AMS): dataset.json, regional backends, registry_index, prod runner."""
from __future__ import annotations

import json, os, shutil
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from .access import DataAccess, FamilyRegistry, load_alpha, parse_meta
from .api import Calendar, Catalog, Dag, Engine, OutputStore, RegionSpec, region_store_root
from .operators.barra.basis_store import precompute_bases
from .owned import fresh
from .utils.config import ROOT, ConfigError, existing, load_region, path_of, read_yaml, region_name, take, typed
from .utils.dictionary import _merge_tags, validate_tags
from .utils.execution import release_engine, run_groups

LEVELS, STATUSES = ("L1", "L2", "L3"), ("submitted", "approved", "rejected", "deprecated")

def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.pid{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    os.replace(tmp, path)

def _rel(path: Path, base: Path | None) -> str:
    return os.path.relpath(path.resolve(), (base or ROOT).resolve()).replace(os.sep, "/")

@dataclass(frozen=True)
class Dataset:
    root: Path; region: str; region_spec: RegionSpec
    registry: FamilyRegistry; catalog: Catalog; calendar: Calendar; meta: dict[str, Any]
    def access(self, raw_budget_mb: float = 512.0) -> DataAccess:
        return DataAccess(self.catalog, self.calendar, registry=self.registry, region_spec=self.region_spec, raw_budget_mb=raw_budget_mb)

def open_dataset(path: Path | str) -> Dataset:
    """Open Catalog, Calendar, FamilyRegistry and RegionSpec from a region's dataset.json."""
    mp = Path(path) if Path(path).is_file() else Path(path) / "dataset.json"
    if not mp.is_file():
        raise ConfigError(f"{mp}: dataset.json not found")
    root, raw = mp.parent, json.loads(mp.read_text(encoding="utf8"))
    for k in ("region", "calendar", "families"):
        typed(raw.get(k), str, k, str(mp))
    region, cfg = region_name(raw["region"], str(mp)), raw.get("region_config")
    spec = load_region(root / cfg) if cfg and (root / cfg).is_file() else load_region(region)
    reg, basis = FamilyRegistry.load(root / raw["families"]), raw.get("barra_basis_family", spec.barra.basis_family)
    if spec.region != region or basis not in reg or reg[basis].di_shift_back_days != 1:
        raise ConfigError(f"{mp}: region conflict or missing DI-2 barra basis family {basis!r}")
    cal = Calendar.from_json(root / raw["calendar"]).for_region(spec)
    return Dataset(root, region, spec, reg, Catalog(root, reg, snapshot=raw.get("snapshot") or root.name), cal, raw)

def generate_mock_dataset(out: Path | str, region: str = "JP", *, days: int = 8, tickers: int = 80, seed: int = 42) -> dict[str, Any]:
    """Generate a tiny regional dataset.json with daily Parquet snapshots and persisted DI-2 barra/basis."""
    spec = load_region(region); m = spec.barra
    if days < 3 or tickers <= m.factor_count:
        raise ConfigError(f"mock dataset: need days>=3 and tickers>{m.factor_count}")
    root = fresh(Path(out))
    sessions = [d for i in range(days * 2 + 6) if (d := date(2020, 1, 2) + timedelta(days=i)).weekday() < 5][:days + 2]
    bf = {"di_index": "date", "ii_index": "instrument_id", "region": spec.region, "instrument_mapping": "identity"}
    for name, shift, extra in (("mkt/pv", 0, {"fields": {"close": "float64", "volume": "float64", "ret1d": "float64"}}),
                               (m.exposure_family, 0, {}), (m.weight_family, 0, {}), (m.basis_family, 1, {})):
        _write_json(root / "families" / f"{name}.json", {**bf, "di_shift_back_days": shift, **extra})
    tz, rng = ZoneInfo(spec.timezone), np.random.default_rng(seed)
    ids, close, lines = np.arange(tickers, dtype=np.int64), 100.0 + rng.uniform(-10.0, 10.0, size=tickers), []
    for day in sessions[:days]:
        at, ret = datetime.combine(day, time(18, 0), tz).isoformat(), rng.normal(0.0, 0.02, size=tickers)
        close, exp = close * (1.0 + ret), rng.normal(size=(tickers, m.factor_count))
        for ds_name, cols in (("mkt/pv", {"close": close, "volume": rng.uniform(1e4, 1e6, size=tickers), "ret1d": ret}),
                              (m.exposure_family, {c: exp[:, j] for j, c in enumerate(m.factors)}), (m.weight_family, {"w": rng.uniform(0.5, 1.5, size=tickers)})):
            rel = Path(ds_name) / f"{day.isoformat()}.parquet"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({"date": [day] * tickers, "instrument_id": ids, "available_time": [at] * tickers, **cols}).write_parquet(root / rel)
            lines.append(json.dumps({"dataset": ds_name, "file_day": day.isoformat(), "revision_id": "r0", "status": "committed",
                                     "path": rel.as_posix(), "available_time": at, "row_count": tickers, "snapshot_id": f"{ds_name}:{day.isoformat()}:r0"}))
    (root / "partitions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    use_days = [d.isoformat() for d in sessions[2:days + 1]]
    _write_json(root / "calendar.json", {"timezone": spec.timezone, "cutoff_local": spec.cutoff_time, "sessions": [d.isoformat() for d in sessions], "output_use_days": use_days})
    reg = FamilyRegistry.load(root / "families")
    cat, cal = Catalog(root, reg, snapshot=f"mock_{spec.region}"), Calendar.from_json(root / "calendar.json").for_region(spec)
    bases = precompute_bases(cat, cal, sessions[0], sessions[days - 1], region_spec=spec)
    _write_json(root / "dataset.json", {"schema_version": 1, "region": spec.region, "snapshot": cat.snapshot, "calendar": "calendar.json",
                                        "families": "families", "partitions": "partitions.jsonl", "barra_basis_family": m.basis_family, "use_days": use_days})
    return {"ok": True, "command": "mock dataset", "region": spec.region, "out": str(root), "dataset": str(root / "dataset.json"), "use_days": use_days, "bases_published": len(bases)}

def submit_alpha(alpha_json: Path | str, backend: Path | str, owner: str, *, status: str = "submitted", notes: str = "",
                 index_path: Path | str | None = None, backends: Sequence[Path | str] | None = None) -> dict[str, Any]:
    """Validate and submit an alpha into <backend>/alphas/<level>/<owner>__<name>/<version>/."""
    if not isinstance(owner, str) or not owner or "/" in owner or "__" in owner or owner.strip() != owner or status not in STATUSES:
        raise ConfigError(f"alpha submit: invalid owner {owner!r} or status {status!r}")
    bdir, src_json = Path(backend), Path(alpha_json)
    spec = load_region(bdir / "region.yaml")
    try:
        meta = load_alpha(src_json, region=spec.region).meta
    except Exception as exc:
        raise ConfigError(f"alpha submit: {exc}") from exc
    dest = bdir / "alphas" / meta.level / f"{owner}__{meta.name}" / meta.version
    if dest.exists():
        raise ConfigError(f"alpha submit: version already exists at {dest}")
    dest.mkdir(parents=True)
    _write_json(dest / "alpha.json", {**json.loads(src_json.read_text(encoding="utf8")), "region": spec.region})
    shutil.copyfile(src_json.with_suffix(".py"), dest / "alpha.py")
    _write_json(dest / "submission.json", {"owner": owner, "status": status, "submitted_at": datetime.now(timezone.utc).isoformat(), "notes": notes})
    if index_path is not None:
        sync_registry_index(backends or (bdir,), index_path)
    return {"ok": True, "command": "alpha submit", "alpha_id": f"{spec.region}:{owner}__{meta.name}@{meta.version}",
            "region": spec.region, "level": meta.level, "owner": owner, "name": meta.name, "version": meta.version, "status": status, "path": str(dest)}

def sync_registry_index(backends: Sequence[Path | str], index_path: Path | str | None = None) -> dict[str, Any]:
    """Sync per-region backends into one flat unified registry_index.json (backends, alphas, fields, by_tag)."""
    base, backends_doc, alphas_doc, discovered = (Path(index_path).resolve().parent if index_path is not None else None), {}, {}, []
    for b in sorted((Path(p) for p in backends), key=lambda p: p.as_posix()):
        if not (b / "region.yaml").is_file():
            if (b / "alphas").is_dir():
                raise ConfigError(f"{b}: missing region.yaml")
            continue
        spec = load_region(b / "region.yaml")
        if spec.region in backends_doc:
            raise ConfigError(f"{b}: duplicate region {spec.region!r}")
        backends_doc[spec.region] = {"region": spec.region, "path": _rel(b, base), **spec.trace, "timezone": spec.timezone, "cutoff_time": spec.cutoff_time}
        for aj in sorted((b / "alphas").glob("*/*/*/alpha.json")) if (b / "alphas").is_dir() else ():
            level, owner_name, version, _ = aj.relative_to(b / "alphas").parts
            sub_p, py_p = aj.with_name("submission.json"), aj.with_name("alpha.py")
            if level not in LEVELS or "__" not in owner_name or not py_p.is_file() or not sub_p.is_file():
                raise ConfigError(f"{aj}: invalid backend alpha layout")
            owner, name = owner_name.split("__", 1)
            meta, sub = parse_meta(json.loads(aj.read_text(encoding="utf8")), str(aj), region=spec.region), json.loads(sub_p.read_text(encoding="utf8"))
            if (meta.level, meta.name, meta.version) != (level, name, version) or sub.get("owner") != owner or sub.get("status") not in STATUSES:
                raise ConfigError(f"{aj}: metadata or submission.json invalid")
            aid = f"{spec.region}:{owner}__{name}@{version}"
            alphas_doc[aid] = {"region": spec.region, "level": level, "owner": owner, "name": name, "version": version, "status": sub["status"],
                               "outputs": list(meta.outputs), "parents": list(meta.parents), "path": aj.parent.relative_to(b).as_posix(),
                               "reads": [{"alpha" if r.kind == "alpha" else "family": r.source, "fields": list(r.fields), "lookback": r.lookback, "purpose": r.purpose} for r in meta.reads]}
            discovered.append((spec.region, aid, meta))
    fields_doc, by_tag = {}, {}
    for region, aid, meta in sorted(discovered, key=lambda x: (LEVELS.index(x[2].level), x[0], x[1])):
        inherited = _merge_tags(*(fields_doc[f"{region}:{r.source}.{f}"]["tags"] for r in meta.reads if r.kind == "alpha" for f in r.fields if f"{region}:{r.source}.{f}" in fields_doc))
        for of in meta.output_fields:
            declared = {k: sorted(v) for k, v in sorted(validate_tags(of.tags, aid).items()) if v}
            tags, fid = _merge_tags(declared, inherited), f"{region}:{meta.name}.{of.name}"
            fields_doc[fid] = {"region": region, "alpha": meta.name, "alpha_key": aid, "level": meta.level, "name": of.name,
                               "dtype": of.dtype, "semantic": of.semantic, "declared_tags": declared, "inherited_tags": inherited, "tags": tags}
            for facet, vals in tags.items():
                for val in vals:
                    by_tag.setdefault(f"{facet}:{val}", []).append(fid)
    doc = {"backends": dict(sorted(backends_doc.items())), "alphas": dict(sorted(alphas_doc.items())),
           "fields": dict(sorted(fields_doc.items())), "by_tag": {k: sorted(v) for k, v in sorted(by_tag.items())}}
    if index_path is not None:
        _write_json(Path(index_path), doc)
    return doc

@dataclass(frozen=True)
class ProdConfig:
    source: str; region: str; backend: Path; manifest: Path; dataset: Path; work_dir: Path; registry_index: Path; backends: tuple[Path, ...]

def load_prod_config(path: Path | str) -> ProdConfig:
    raw, src = read_yaml(path)[0], str(path)
    top = take(raw, ("case", "region", "backend", "manifest", "dataset", "work_dir"), "", src, optional=("registry_index", "backends"))
    typed(top["case"], str, "case", src, choices=("prod",))
    region, backend = region_name(typed(top["region"], str, "region", src), src), path_of(top["backend"], "backend", src)
    if not (backend / "region.yaml").is_file() or load_region(backend / "region.yaml").region != region:
        raise ConfigError(f"{src}: backend missing or mismatched region.yaml for {region!r}")
    manifest, work = existing(top["manifest"], "manifest", src), path_of(top["work_dir"], "work_dir", src)
    read_yaml(manifest)
    idx = path_of(top["registry_index"], "registry_index", src) if "registry_index" in top else work / "registry_index.json"
    backs = tuple(path_of(b, f"backends[{i}]", src) for i, b in enumerate(typed(top["backends"], list, "backends", src))) if "backends" in top else (backend,)
    return ProdConfig(src, region, backend, manifest, path_of(top["dataset"], "dataset", src), work, idx, backs)

def validate_manifest(manifest_path: Path, index: dict[str, Any], region: str) -> list[dict[str, Any]]:
    """Fail-closed validation of prod_manifest.yaml against registry_index.json."""
    raw, src = read_yaml(manifest_path)[0], str(manifest_path)
    take(raw, ("region", "alphas"), "", src)
    if raw["region"] != region or region not in index.get("backends", {}) or not isinstance(raw["alphas"], list) or not raw["alphas"]:
        raise ConfigError(f"{src}: invalid region or empty alphas for {region!r}")
    alphas_idx, fields_idx, resolved, names = index.get("alphas", {}), index.get("fields", {}), [], set()
    for i, item in enumerate(raw["alphas"]):
        aid = item if isinstance(item, str) else take(item, ("alpha_id",), f"alphas[{i}].", src, optional=("required_fields",))["alpha_id"]
        req = () if isinstance(item, str) else tuple(item.get("required_fields") or ())
        entry = alphas_idx.get(aid)
        if entry is None or entry["status"] != "approved" or entry["region"] != region:
            raise ConfigError(f"{src}: {aid!r} missing, not approved, or region mismatch for {region!r}")
        needed = [*req, *(f"{region}:{r['alpha']}.{c}" for r in entry["reads"] if "alpha" in r for c in r["fields"])]
        if bad := [f for f in needed if f not in fields_idx]:
            raise ConfigError(f"{src}: referenced field(s) missing in registry_index: {bad}")
        if entry["name"] in names:
            raise ConfigError(f"{src}: duplicate alpha name {entry['name']!r}")
        names.add(entry["name"]); resolved.append({"alpha_id": aid, **entry})
    for a in resolved:
        if missing := sorted(set(a["parents"]) - names):
            raise ConfigError(f"{src}: {a['alpha_id']} missing parent(s) {missing}")
    return sorted(resolved, key=lambda a: (LEVELS.index(a["level"]), a["name"]))

def run_prod(cfg: ProdConfig, action: str, *, day: date | None = None, start: date | None = None, end: date | None = None) -> dict[str, Any]:
    """Validate manifest, write prod_state.json, and execute L1 -> L2 (scan_parquet) -> L3."""
    index = json.loads(cfg.registry_index.read_text(encoding="utf8")) if cfg.registry_index.is_file() else sync_registry_index(cfg.backends, cfg.registry_index)
    resolved = validate_manifest(cfg.manifest, index, cfg.region)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    state_path, store_root = cfg.work_dir / "prod_state.json", region_store_root(cfg.work_dir / "store", cfg.region)
    base_state = {"region": cfg.region, "manifest": _rel(cfg.manifest, cfg.work_dir), "registry_index": _rel(cfg.registry_index, cfg.work_dir),
                  "store": _rel(store_root, cfg.work_dir), "alphas": [{k: a[k] for k in ("alpha_id", "name", "level", "version", "outputs")} for a in resolved]}
    if action == "plan":
        _write_json(state_path, {**base_state, "status": "planned", "last_action": "plan", "last_days": [], "status_counts": {}})
        return {"ok": True, "command": "prod", "action": "plan", "region": cfg.region, "alphas": [a["alpha_id"] for a in resolved], "state": str(state_path)}
    ds = open_dataset(cfg.dataset)
    if ds.region != cfg.region:
        raise ConfigError(f"{cfg.source}: dataset region {ds.region!r} != {cfg.region!r}")
    if action == "daily":
        if day is None or day not in ds.calendar._index:
            raise ConfigError(f"prod daily: invalid or missing --date {day}")
        use_days = (day,)
    else:
        defaults = [date.fromisoformat(d) for d in ds.meta.get("use_days", [])] or list(ds.calendar.sessions[2:])
        use_days = ds.calendar.sessions_between(start or defaults[0], end or defaults[-1])
        if not use_days:
            raise ConfigError("prod backfill: no trading sessions in range")
    dag = Dag(tuple(load_alpha(cfg.backend / a["path"] / "alpha.json", region=ds.region).spec(ds.registry) for a in resolved))
    eng = Engine(ds.catalog, ds.calendar, dag, OutputStore(store_root), access=ds.access(), region_spec=ds.region_spec)
    counts: Counter[str] = Counter()
    try:
        for d in use_days:
            for lvl in LEVELS:
                if wave := tuple(n for n in dag.order if dag[n].level == lvl):
                    counts.update(run_groups(eng, wave, d, read_mode="shared_day")["statuses"].values())
    finally:
        release_engine(eng)
    status_counts, day_isos = dict(sorted(counts.items())), [d.isoformat() for d in use_days]
    _write_json(state_path, {**base_state, "status": "ok", "last_action": action, "last_days": day_isos, "status_counts": status_counts})
    return {"ok": True, "command": "prod", "action": action, "region": cfg.region, "use_days": len(use_days),
            "days": day_isos, "status_counts": status_counts, "store": str(store_root), "state": str(state_path)}
