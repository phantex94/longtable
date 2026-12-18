"""Barra residualization as an Engine L1 Operator (paths B0..B3) with a per-day report sidecar.

Axis: union of exposure, weight and alpha ids; basis on the legal risk rows;
output rows = alpha ids (non-intersection NaN). Uncertified columns quarantine the group.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ...access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from ...records import AlphaSpec, DayPlan, Operator, Reason, Refusal
from .basis import Basis, Policy, legal_axis, prepare_basis
from .kernel import FactorCache, KernelResult, residualize

EXPOSURE, WEIGHT, ALPHA = "barra/exposure", "barra/weight", "barra/raw_alpha"
OPERATOR_NAME = "barra_residual"
OPERATOR_VERSION = "1"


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


BASIS_CACHE_DAYS = 8   # in-process bases kept (one per use_day / version); older ones are dropped


def basis_identity(plan: DayPlan, axis_n: int, policy: Policy) -> str:
    """Readable identity: input snapshot label, use_day, exposure and weight versions, axis size, policy."""
    snaps = {n.spec.dataset: ",".join(r.snapshot_id for r in n.chosen) for n in plan.needs}
    return (f"snapshot={plan.snapshot}|use_day={plan.requested_di.isoformat()}|exposure={snaps.get(EXPOSURE)}"
            f"|weight={snaps.get(WEIGHT)}|axis_n={axis_n}|{policy.label}")


class BarraRunner:
    """Holds the factor cache, basis cache and day reports of one process."""

    def __init__(self, *, path: str = "B3", policy: Policy | None = None, cache: FactorCache | None = None,
                 keep_arrays: bool = False):
        self.path = path
        self.policy = policy or Policy()
        self.cache = cache if cache is not None else FactorCache()
        self.keep_arrays = keep_arrays
        self.bases: dict[str, tuple[Basis, tuple]] = {}
        self.reports: dict[str, DayReport] = {}
        self.basis_builds = 0

    def alpha(self, *, p: int, m: int, name: str = "barra_residual", alpha_dataset: str = ALPHA,
              alpha_columns: tuple[str, ...] | None = None) -> BarraAlpha:
        return BarraAlpha(barra_meta(name, p, m, alpha_dataset, alpha_columns), self)

    def basis(self, identity: str, ids, x, w) -> Basis:
        """Prepared basis of this identity; a cached one is reused only if its inputs are equal in content."""
        if identity in self.bases:
            basis, inputs = self.bases[identity]
            if all(np.array_equal(a, b) for a, b in zip(inputs, (ids, x, w))):
                return basis
            raise Refusal(Reason.CONTENT_CONFLICT, {"basis": identity, "cached_inputs": "differ"})
        basis = prepare_basis(ids, x, w, identity, self.policy)
        self.bases[identity] = (basis, (ids.copy(), x.copy(), w.copy()))
        self.basis_builds += 1
        while len(self.bases) > BASIS_CACHE_DAYS:
            self.bases.pop(next(iter(self.bases)))
        return basis

    def kernel(self, plan: DayPlan, ids: np.ndarray, x: np.ndarray, w: np.ndarray, y: np.ndarray,
               in_alpha: np.ndarray, risk_present: np.ndarray, *, weight_present: np.ndarray | None = None):
        """Residuals of one day on the context axis: (alpha ids, residual values [rows, M])."""
        axis = legal_axis(x, w, risk_present, weight_present=weight_present)
        identity = basis_identity(plan, int(axis.sum()), self.policy)
        if self.path == "B0":
            result = reference_path(x[axis], w[axis], y[axis], self.policy)
            basis = None
            basis_route, basis_rank, ortho_defect = "NONE", 0, 0.0
            stage = {"basis_ms": 0.0, **result.stage_ms}
        else:
            t0 = time.perf_counter()
            basis = self.basis(identity, ids[axis], x[axis], w[axis])
            t1 = time.perf_counter()
            result = residualize(basis, y[axis], path=self.path, policy=self.policy, cache=self.cache)
            basis_route, basis_rank, ortho_defect = basis.route, basis.rank, basis.ortho_defect
            stage = {"basis_ms": (t1 - t0) * 1e3, **result.stage_ms}
        full = np.full(y.shape, np.nan)
        full[axis] = result.residual
        quarantined = [c for c in result.columns if c.route == "QUARANTINE"]
        report = DayReport(plan.requested_di.isoformat(), self.path, identity, basis_route, basis_rank,
                           int(axis.sum()), int(in_alpha.sum()), int((in_alpha & ~axis).sum()), ortho_defect,
                           result.counts, stage, [c.__dict__ for c in result.columns], bool(quarantined))
        if self.keep_arrays:
            report.arrays = {"x": x[axis], "w": w[axis], "y": y[axis], "residual": result.residual,
                             "basis": basis, "axis_ids": ids[axis]}
        self.reports[report.use_day] = report
        if quarantined:
            raise Refusal(Reason.INVALID_INPUT, {"numeric": "uncertified_columns",
                                                 "columns": [{"column": c.column, "note": c.note}
                                                             for c in quarantined]})
        return ids[in_alpha], full[in_alpha]


def barra_meta(name: str, p: int, m: int, alpha_dataset: str = ALPHA,
               alpha_columns: tuple[str, ...] | None = None) -> AlphaMeta:
    """Alpha metadata of the Barra output group (built from the profile shape, same schema as alpha JSON).

    alpha_dataset / alpha_columns name another raw-alpha family (the S4 alpha book: one group per dataset)."""
    factors = tuple(f"x_{k:02d}" for k in range(p))
    alphas = alpha_columns or tuple(f"alpha_{j:03d}" for j in range(m))
    return AlphaMeta(name, OPERATOR_VERSION, "L1", alphas,
                     (ReadDecl(EXPOSURE, factors), ReadDecl(WEIGHT, ("w",)), ReadDecl(alpha_dataset, alphas)),
                     description="LT-TC01 residual of each raw alpha column on the weighted exposure basis")


class BarraAlpha(Alpha):
    """Reads exposure, weight and raw alpha through ctx; the basis uses the observed valid risk sample."""

    def __init__(self, meta: AlphaMeta, runner: BarraRunner):
        super().__init__(meta)
        self.runner = runner

    def operator(self) -> Operator:
        return Operator(OPERATOR_NAME, f"{OPERATOR_VERSION}-{self.runner.path}", self.run, context=self.meta)

    def compute(self, ctx) -> None:
        exposure, weight, alpha = (ctx.read(r.source, fields=r.fields) for r in self.meta.reads)
        w_raw = weight.values[-1][:, 0]
        w_neg = weight.key_coverage[-1] & np.isfinite(w_raw) & (w_raw < 0)
        if w_neg.any():
            raise Refusal(Reason.INVALID_INPUT, {"barra": "negative_weight", "rows": int(w_neg.sum())})
        # union coverage, no fill: the kernel selects its own legal sample (risk rows with w > 0)
        exposure, weight, alpha = ctx.align(exposure, weight, alpha, coverage="union")
        x, w, y = exposure.values[-1], weight.values[-1][:, 0], alpha.values[-1]
        risk_present = exposure.key_coverage[-1] & weight.key_coverage[-1]
        ids, values = self.runner.kernel(ctx.plan, ctx.axis.ids, x, w, y, alpha.key_coverage[-1], risk_present,
                                         weight_present=weight.key_coverage[-1])
        ctx.emit_rows(ids, values)


def reference_path(x, w, y, policy: Policy) -> KernelResult:
    """B0: independent raw SX_I SVD per alpha (reference/oracles.py), no basis or cache."""
    from reference.oracles import raw_wls_residual
    from .kernel import ColumnReport
    t0 = time.perf_counter()
    out = np.full(y.shape, np.nan)
    cols = []
    for j in range(y.shape[1]):
        if x.shape[0] == 0:
            cols.append(ColumnReport(j, j, "EMPTY", 0, 0, 0.0, 0.0))
            continue
        ref = raw_wls_residual(x, w, y[:, j], rcond=policy.rcond)
        out[:, j] = ref.residual
        route = {"REFERENCE": "SVD"}.get(ref.status, ref.status)
        cols.append(ColumnReport(j, j, route, int(ref.mask.sum()), ref.rank, 0.0, 0.0, "raw_reference"))
    routes = {}
    for c in cols:
        routes[c.route.lower()] = routes.get(c.route.lower(), 0) + 1
    counts = {"columns": y.shape[1], "mask_groups": y.shape[1], "factorizations": y.shape[1],
              "factor_cache_hits": 0, **routes}
    return KernelResult(out, cols, counts, {"solve_ms": (time.perf_counter() - t0) * 1e3})


def barra_spec(registry: FamilyRegistry, runner: BarraRunner, *, p: int, m: int,
               name: str = "barra_residual", alpha_dataset: str = ALPHA,
               alpha_columns: tuple[str, ...] | None = None) -> AlphaSpec:
    """L1 output group: one residual column per raw alpha, all committed or fallen back together."""
    return runner.alpha(p=p, m=m, name=name, alpha_dataset=alpha_dataset, alpha_columns=alpha_columns).spec(
        registry, (("path", runner.path),))
