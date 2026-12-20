"""Barra residualization over raw L1 inputs or same-day alpha bundles and a lagged L2 basis."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from ...access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from ...records import AlphaSpec, DayPlan, Operator, Reason, Refusal, RegionSpec
from ...utils.config import resolve_region
from .basis import Basis, LegacyPolicy, Policy, prepare_basis
from .basis_store import (BASIS, EXPOSURE, WEIGHT, BasisAsset, check_exposure, check_risk_families,
                          load_basis, model_identity, risk_inputs, risk_model, risk_reads)
from .kernel import FactorCache, KernelResult, decomposition_inputs, finish_decomposition, residualize

ALPHA = "barra/raw_alpha"
OPERATOR_NAME = "barra_residual"
OPERATOR_VERSION = "1"
SHARED_SOLVER_PATHS = ("B2", "B3")


@dataclass
class DayReport:
    """What one kernel run did; pipeline.run_days commits its columns as a `barra_route` artifact."""
    use_day: str
    path: str
    basis_identity: str
    basis_route: str
    basis_rank: int
    axis_n: int
    alpha_rows: int
    alpha_outside_axis: int
    ortho_defect: float
    counts: dict
    stage_ms: dict
    columns: list
    quarantined: bool
    arrays: dict = field(default_factory=dict, repr=False)   # x, w, y, residual, basis (bench / tests)
    region: str = "DEFAULT"
    model_id: str = "DEFAULT"
    factor_count: int = 0


BASIS_CACHE_DAYS = 8   # in-process bases kept (one per use_day / version); older ones are dropped


def basis_identity(plan: DayPlan, axis_n: int, policy: Policy, *, region_spec: RegionSpec | None = None) -> str:
    """Bind the inline factor cache to the market, inputs, sample and policy."""
    exposure, weight = (",".join(r.snapshot_id for r in n.chosen) for n in plan.needs[:2])
    name = (f"snapshot={plan.snapshot}|use_day={plan.requested_di.isoformat()}|exposure={exposure}"
            f"|weight={weight}|axis_n={axis_n}|{policy.label}")
    p = len(plan.needs[0].spec.columns)
    return name if isinstance(policy, LegacyPolicy) else f"{name}|{model_identity(region_spec, p)}"


class BarraRunner:
    """Holds the factor cache, basis cache and day reports of one process."""

    def __init__(self, *, path: str = "B3", policy: Policy | None = None, cache: FactorCache | None = None,
                 keep_arrays: bool = False, region: str = "DEFAULT", region_spec: RegionSpec | None = None):
        self.path = path
        self.region_spec = resolve_region(region, region_spec)
        self.region = self.region_spec.region if self.region_spec else "DEFAULT"
        model = self.region_spec.barra if self.region_spec else None
        if model and isinstance(policy, LegacyPolicy):
            raise Refusal(Reason.INVALID_INPUT, {"region": self.region, "policy": "legacy replay requires DEFAULT"})
        self.model_id = model.model_id if model else "DEFAULT"
        self.factor_count = model.factor_count if model else None
        self.basis_family = model.basis_family if model else BASIS
        self.policy = policy or (Policy(decomp_mode=model.decomp_mode, bundle_mask=model.bundle_mask) if model else Policy())
        self.cache = cache if cache is not None else FactorCache()
        self.keep_arrays = keep_arrays
        self.bases: dict[str, tuple[Basis, tuple]] = {}
        self.reports: dict[str, DayReport] = {}
        self.group_reports: dict[tuple[str, str], DayReport] = {}
        self.basis_builds = 0
        self.basis_loads = 0
        self.assets: dict[tuple, BasisAsset] = {}

    def alpha(self, *, p: int | None = None, m: int, name: str = "barra_residual", alpha_dataset: str = ALPHA,
              alpha_columns: tuple[str, ...] | None = None) -> BarraAlpha:
        return BarraAlpha(barra_meta(name, p, m, alpha_dataset, alpha_columns, region_spec=self.region_spec), self)

    def basis(self, identity: str, ids, x, w, *, source: tuple = ()) -> Basis:
        """Prepared basis of this identity; cache hits validate immutable source metadata."""
        if self.region_spec and (x.ndim != 2 or x.shape[1] != self.factor_count):
            raise Refusal(Reason.INVALID_INPUT, {**self.region_spec.trace, "exposure_shape": x.shape})
        if identity in self.bases:
            basis, cached_source = self.bases[identity]
            if cached_source == source:
                return basis
            raise Refusal(Reason.CONTENT_CONFLICT, {"basis": identity, "cached_inputs": "differ"})
        basis = prepare_basis(ids, x, w, identity, self.policy)
        self.bases[identity] = (basis, source)
        self.basis_builds += 1
        while len(self.bases) > BASIS_CACHE_DAYS:
            self.bases.pop(next(iter(self.bases)))
        return basis

    def asset(self, ctx, ref) -> BasisAsset:
        """Share a committed basis across all groups of one frozen catalog in this worker."""
        catalog = ctx.access.catalog
        key = (catalog.root.resolve(), catalog.manifest_version, ref)
        if key not in self.assets:
            asset = load_basis(catalog, ref, ctx.cutoff, region_spec=self.region_spec)
            identity = asset.basis.identity
            for cached_key, cached in self.assets.items():
                if cached.basis.identity == identity:
                    if (cached_key[0] != key[0]
                            or cached.exposure_snapshot != asset.exposure_snapshot
                            or cached.weight_snapshot != asset.weight_snapshot
                            or cached.rcond != asset.rcond
                            or cached.available_time != asset.available_time
                            or cached.basis.axis_ids.shape != asset.basis.axis_ids.shape
                            or cached.basis.weighted_x.shape != asset.basis.weighted_x.shape
                            or cached.basis.rank != asset.basis.rank):
                        raise Refusal(Reason.CONTENT_CONFLICT, {"basis": identity, "cached_inputs": "differ"})
            self.assets[key] = asset
            self.basis_loads += 1
            if len(self.assets) > BASIS_CACHE_DAYS:
                self.assets.pop(next(iter(self.assets)))
        return self.assets[key]

    def raw_basis(self, ctx, ids, x, w) -> Basis:
        """Use a matching precomputation only as a cache of the L1 plan's actual risk inputs."""
        exposure, weight = (n.chosen[0] for n in ctx.plan.needs[:2])
        catalog = ctx.access.catalog
        if self.basis_family in ctx.access.registry and catalog.entries(self.basis_family, exposure.file_day):
            ref, _ = catalog.resolve(self.basis_family, exposure.file_day, ctx.cutoff)
            if ref is not None:
                asset = self.asset(ctx, ref)
                if (asset.exposure_snapshot == exposure.snapshot_id and asset.weight_snapshot == weight.snapshot_id
                        and asset.rcond == self.policy.rcond and asset.matches(ids, x, w)):
                    return asset.basis
        identity = basis_identity(ctx.plan, ids.size, self.policy, region_spec=self.region_spec)
        source = (catalog.root.resolve(), catalog.manifest_version, exposure.snapshot_id, weight.snapshot_id,
                  ids.shape, x.shape, w.shape)
        return self.basis(identity, ids, x, w, source=source)

    def kernel(self, ctx, alpha, axis, *, x=None, w=None, risk=None) -> np.ndarray:
        """Return residuals on the context axis with NaNs outside the legal risk sample."""
        plan, ids = ctx.plan, ctx.axis.ids
        if risk is None:
            y, in_alpha = alpha.values[-1], alpha.key_coverage[-1]
        else:
            y, in_alpha = alpha.observed()[-1], alpha.domain[-1]
        t0 = time.perf_counter()
        basis = None
        if risk is not None:
            ref = plan.needs[0].chosen[0]
            asset = self.asset(ctx, ref)
            basis = asset.basis
            if (asset.rcond != self.policy.rcond or not np.array_equal(basis.axis_ids, ids[axis])
                    or not np.array_equal(basis.sqrt_w, risk.values[-1, axis, 0])):
                raise Refusal(Reason.INVALID_INPUT, {"basis": ref.snapshot_id, "error": "axis or policy mismatch"})
            if self.keep_arrays or self.path == "B0":
                x, w = basis.weighted_x / basis.sqrt_w[:, None], basis.sqrt_w ** 2
        elif self.path != "B0":
            basis = self.raw_basis(ctx, ids[axis], x, w)
        basis_ms = (time.perf_counter() - t0) * 1e3 if basis is not None else 0.0
        if self.path == "B0":
            result = reference_path(x, w, y[axis], self.policy)
        else:
            result = residualize(basis, y[axis], path=self.path, policy=self.policy, cache=self.cache)
        identity = basis.identity if basis else basis_identity(plan, int(axis.sum()), self.policy,
                                                               region_spec=self.region_spec)
        basis_route, basis_rank, ortho_defect = ((basis.route, basis.rank, basis.ortho_defect)
                                                  if basis else ("NONE", 0, 0.0))
        stage = {"basis_ms": basis_ms, **result.stage_ms}
        full = np.full(y.shape, np.nan)
        full[axis] = result.residual
        quarantined = [c for c in result.columns if c.route == "QUARANTINE"]
        report = DayReport(plan.requested_di.isoformat(), self.path, identity, basis_route, basis_rank,
                           int(axis.sum()), int(in_alpha.sum()), int((in_alpha & ~axis).sum()), ortho_defect,
                           result.counts, stage, [c.__dict__ for c in result.columns], bool(quarantined),
                           region=self.region, model_id=self.model_id,
                           factor_count=basis.weighted_x.shape[1] if basis else x.shape[1])
        if self.keep_arrays:
            report.arrays = {"x": x, "w": w, "y": y[axis], "residual": result.residual, "policy": self.policy,
                             "basis": basis, "axis_ids": ids[axis]}
        self.reports[report.use_day] = report
        self.group_reports[plan.alpha, report.use_day] = report
        if quarantined:
            raise Refusal(Reason.INVALID_INPUT, {"numeric": "uncertified_columns",
                                                 "columns": [{"column": c.column, "note": c.note}
                                                             for c in quarantined]})
        return full


def barra_meta(name: str, p: int | None = None, m: int = 1, alpha_dataset: str = ALPHA,
               alpha_columns: tuple[str, ...] | None = None, *, region: str = "DEFAULT",
               region_spec: RegionSpec | None = None) -> AlphaMeta:
    """Declare one regional or synthetic L1 group over the ordered exposure columns."""
    spec = resolve_region(region, region_spec)
    model = risk_model(spec, p)
    alphas = alpha_columns or tuple(f"alpha_{j:03d}" for j in range(m))
    return AlphaMeta(name, OPERATOR_VERSION, "L1", alphas,
                     (*risk_reads(model), ReadDecl(alpha_dataset, alphas)), region=spec.region if spec else "DEFAULT",
                     description="LT-TC01 residual of each raw alpha column on the weighted exposure basis")


class BarraAlpha(Alpha):
    """Read a declared L1 or L2 matrix and its risk inputs on a shared context axis."""

    def __init__(self, meta: AlphaMeta, runner: BarraRunner, *, region: str = "DEFAULT"):
        if region != "DEFAULT":
            meta = meta.bind_region(region)
        if meta.region != runner.region:
            raise Refusal(Reason.INVALID_INPUT, {"alpha_region": meta.region, "barra_region": runner.region})
        super().__init__(meta)
        self.runner = runner

    def operator(self) -> Operator:
        ver = self.meta.version if self.runner.path in SHARED_SOLVER_PATHS else f"{self.meta.version}-{self.runner.path}"
        return Operator(OPERATOR_NAME, ver, self.run, context=self.meta)

    def spec(self, registry, params=()) -> AlphaSpec:
        policy = self.runner.policy
        spec = super().spec(registry, (*params, ("policy", policy.label)))
        spec = replace(spec, decomp_mode=policy.decomp_mode)
        if isinstance(policy, LegacyPolicy):
            return spec
        market = self.runner.region_spec
        if not market:
            if spec.level == "L1":
                return replace(spec, barra=risk_model(None, len(spec.sources[0].columns)))
            return spec
        model = market.barra
        reads = self.meta.reads
        if spec.level == "L1":
            check_risk_families(registry, market)
            if len(reads) != 3 or reads[:2] != risk_reads(model):
                raise Refusal(Reason.INVALID_INPUT, {**market.trace, "barra": "invalid exposure or weight reads"})
        elif (spec.level != "L2" or len(reads) != 2 or reads[0].kind != "alpha"
              or reads[1] != ReadDecl(model.basis_family, ("sqrt_w",), purpose="reference_risk")
              or registry[model.basis_family].di_shift_back_days != 1):
            raise Refusal(Reason.INVALID_INPUT, {**market.trace, "barra": "invalid basis read"})
        return replace(spec, barra=model)

    def compute(self, ctx) -> None:
        if self.runner.region_spec and self.meta.level == "L1":
            check_exposure(ctx.access.catalog, ctx.plan.needs[0].chosen[0], self.runner.region_spec)
        inputs = [ctx.read(r.source, fields=r.fields) for r in self.meta.reads]
        padding = self.runner.policy.decomp_mode == "padding"
        if self.meta.level == "L2":
            # Both reads share the context axis. Union would replace the parent output domain.
            alpha, risk = inputs
            axis = risk.key_coverage[-1]
            result = self.runner.kernel(ctx, alpha, axis, risk=risk)
            if not padding:
                ctx.emit(alpha.with_values(result))
                return
        else:
            exposure, weight, alpha = ctx.align(*inputs, coverage="union")
            axis, x, w = risk_inputs(exposure, weight)
            result = self.runner.kernel(ctx, alpha, axis, x=x, w=w)
        output = axis if padding else alpha.key_coverage[-1]
        ctx.emit_rows(ctx.axis.ids[output], result[output])


def reference_path(x, w, y, policy: Policy) -> KernelResult:
    """B0: independent raw SX_I SVD per alpha (reference/oracles.py), no basis or cache."""
    from reference.oracles import raw_wls_residual
    from .kernel import ColumnReport
    t0 = time.perf_counter()
    out = np.full(y.shape, np.nan)
    cols = []
    scaled, valid, scale = decomposition_inputs(y, policy)
    counts_valid = valid.sum(axis=0)
    rank = 0
    if np.any((counts_valid > 0) & (counts_valid <= x.shape[1])):
        singular = np.linalg.svd(np.sqrt(w)[:, None] * x, compute_uv=False)
        rank = int(np.sum(singular > policy.rcond * singular[0]))
    for j in range(y.shape[1]):
        if x.shape[0] == 0:
            cols.append(ColumnReport(j, j, "EMPTY", 0, 0, 0.0, 0.0))
            continue
        if 0 < counts_valid[j] <= rank:
            cols.append(ColumnReport(j, j, "UNDERDETERMINED", int(counts_valid[j]), rank, 0.0, 0.0))
            continue
        ref = raw_wls_residual(x, w, scaled[:, j], rcond=policy.rcond)
        out[:, j] = ref.residual
        route = {"REFERENCE": "SVD"}.get(ref.status, ref.status)
        cols.append(ColumnReport(j, j, route, int(ref.mask.sum()), ref.rank, 0.0, 0.0, "raw_reference"))
    routes = finish_decomposition(y, policy, out, cols, scaled, scale, np.sqrt(w))
    for c in cols:
        routes[c.route.lower()] = routes.get(c.route.lower(), 0) + 1
    counts = {"columns": y.shape[1], "mask_groups": y.shape[1], "factorizations": y.shape[1],
              "factor_cache_hits": 0, **routes}
    return KernelResult(out, cols, counts, {"solve_ms": (time.perf_counter() - t0) * 1e3})


def barra_spec(registry: FamilyRegistry, runner: BarraRunner, *, p: int | None = None, m: int,
               name: str = "barra_residual", alpha_dataset: str = ALPHA,
               alpha_columns: tuple[str, ...] | None = None) -> AlphaSpec:
    """L1 output group: one residual column per raw alpha, all committed or fallen back together."""
    return runner.alpha(p=p, m=m, name=name, alpha_dataset=alpha_dataset, alpha_columns=alpha_columns).spec(registry)


def barra_neutralize_spec(registry: FamilyRegistry, runner: BarraRunner, parent_spec: AlphaSpec, *,
                          name: str | None = None) -> AlphaSpec:
    """Neutralize an entire same-DI L1 matrix against the committed basis from two sessions earlier."""
    if isinstance(runner.policy, LegacyPolicy):
        raise ValueError("legacy replay is limited to L1")
    if parent_spec.region != runner.region:
        raise Refusal(Reason.INVALID_INPUT, {"parent_region": parent_spec.region, "barra_region": runner.region})
    family = runner.basis_family
    if parent_spec.level != "L1" or not parent_spec.outputs or registry[family].di_shift_back_days != 1:
        raise Refusal(Reason.INVALID_INPUT, {"barra": "requires L1 columns and a one-session basis shift"})
    reads = (ReadDecl(parent_spec.name, parent_spec.outputs, kind="alpha"),
             ReadDecl(family, ("sqrt_w",), purpose="reference_risk"))
    meta = AlphaMeta(name or f"{parent_spec.name}_neutral", OPERATOR_VERSION, "L2", parent_spec.outputs, reads,
                     region=runner.region)
    return BarraAlpha(meta, runner).spec(registry)
