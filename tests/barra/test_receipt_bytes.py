"""Measure actual receipt lines for a rolling L1 bundle and its persisted-basis Barra L2."""
import json
from dataclasses import asdict, replace

import numpy as np

from quant_engine.access import Alpha, AlphaMeta, FamilyRegistry, ReadDecl
from quant_engine.api import Calendar, Catalog, Dag, Engine, OutputStore, Status, run_use_day
from quant_engine.eval.barra.pipeline import fixture, use_days
from quant_engine.operators.barra import BarraRunner, barra_neutralize_spec, precompute_bases
from quant_engine.operators.barra.basis_store import BASIS, EXPOSURE, WEIGHT
from quant_engine.operators.barra.config import ROOT, load_config
from quant_engine.operators.barra.operator import ALPHA
from quant_engine.utils.execution import release_engine
from tests.fixtures import read_raw, write_partition

WINDOW = 200
COLUMNS = ("alpha_000", "alpha_001")
READS = (ReadDecl(ALPHA, COLUMNS, WINDOW), ReadDecl(EXPOSURE, ("x_01",), WINDOW), ReadDecl(WEIGHT, ("w",), WINDOW))


class RollingSignal(Alpha):
    def compute(self, ctx):
        y, x, w = ctx.align(*(ctx.read(r.source, lookback=r.lookback, fields=r.fields) for r in self.meta.reads))
        values = np.nanmean(y.observed() * x.observed() * w.observed(), axis=0)
        ctx.emit(y.with_values(values))


def _legacy_line(receipt):
    """Reproduce the inline-binding writer including the route, UTF-8 spacing and newline."""
    row = asdict(receipt)
    row.pop("spec_ref", None)
    row.pop("decomp_mode", None)
    if receipt.parents:
        row["operator_version"] = "barra_residual@1-B3"
        row["diagnostics"]["binding"].pop("decomp_mode", None)
    return (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf8")


def _run(root, store, calendar, days):
    registry = FamilyRegistry.load(ROOT / "configs/families")
    signal = RollingSignal(AlphaMeta("rolling", "1", "L1", COLUMNS, READS)).spec(registry)
    neutral = barra_neutralize_spec(registry, BarraRunner(), signal)
    engine = Engine(Catalog(root, registry), calendar, Dag((signal, neutral)), OutputStore(store))
    try:
        runs = [run_use_day(engine, day) for day in days]
        return [(run[signal.name], run[neutral.name]) for run in runs], engine.kernel_runs
    finally:
        release_engine(engine)


def test_rolling_and_barra_receipts_shrink_over_ninety_percent(tmp_path):
    cfg = replace(load_config(ROOT / "configs/barra/tiny.yaml"), work_dir=tmp_path / "inputs", days=WINDOW + 2)
    root = fixture(cfg, next(v for v in cfg.variants if v.coverage == 1.0))
    days = use_days(root)[-3:]
    calendar = Calendar.from_json(root / "calendar.json")
    revised = calendar.sessions[WINDOW - 3]
    columns = read_raw(root, ALPHA, revised).select("instrument_id", *COLUMNS).to_dict(as_series=False)
    columns[COLUMNS[0]][0] += 1.0
    write_partition(root, ALPHA, revised, columns, calendar.cutoff(days[1]).isoformat(), revision="r1")
    catalog = Catalog(root, FamilyRegistry.load(ROOT / "configs/families"))
    precompute_bases(catalog, calendar, calendar.prev_td(days[0], 2), calendar.prev_td(days[-1], 2),
                     p=cfg.shape["p"])

    store = tmp_path / "store"
    runs, kernels = _run(root, store, calendar, days)
    lines = (store / "receipts.jsonl").read_bytes().splitlines(keepends=True)
    specs = (store / "specs.jsonl").read_bytes()
    assert len(kernels) == len(lines) == 2 * len(days)
    assert len(specs.splitlines()) == 2 and b'"origin_inputs"' not in specs
    assert OutputStore(store).receipts() == [receipt for pair in runs for receipt in pair]
    print(f"{len(specs)} bytes in specs.jsonl and {sum(map(len, lines))} bytes in receipts.jsonl")
    for i, (day, (parent, child)) in enumerate(zip(days, runs)):
        assert parent.status == child.status == Status.FRESH
        expected_days = list(map(str, calendar.sessions[i:i + WINDOW]))
        assert parent.source_file_days == {r.source: expected_days for r in READS}
        assert len(parent.source_snapshots) == 3 * WINDOW
        revision = "r0" if i == 0 else "r1"
        assert f"{ALPHA}:{revised}:{revision}" in parent.source_snapshots
        assert child.source_file_days == {BASIS: [str(calendar.prev_td(day, 2))]}
        assert child.diagnostics["binding"]["origin_inputs"] == parent.source_snapshots + child.source_snapshots
        ref, = json.loads(lines[child.commit_seq - 1])["parent_refs"]
        assert (ref["use_day"], ref["status"], ref["commit_seq"]) == (str(day), parent.status, parent.commit_seq)
        for receipt in (parent, child):
            line = lines[receipt.commit_seq - 1]
            assert json.loads(line)["spec_ref"] == receipt.spec_ref
            assert b'"binding"' not in line and b'"origin_inputs"' not in line
            before, after = len(_legacy_line(receipt)), len(line)
            print(f"{receipt.output_group} {day} {before} to {after} bytes ({1 - after / before:.2%} smaller)")
            assert after * 10 < before

    assert _run(root, store, calendar, days) == (runs, [])
    assert (store / "receipts.jsonl").read_bytes() == b"".join(lines)
    assert (store / "specs.jsonl").read_bytes() == specs
