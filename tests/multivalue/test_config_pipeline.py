"""TC04 YAML config validation and the pipeline functions (run modes agree, daily = one incremental day)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant_engine.eval.access.parity import compare_store
from quant_engine.eval.multivalue import pipeline
from quant_engine.operators.multivalue.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("profile", ["tiny", "dev", "realistic"])
def test_example_configs_load(profile):
    cfg = load_config(ROOT / "configs" / "multivalue" / f"{profile}.yaml")
    assert cfg.profile == profile and cfg.mock.profile == profile and cfg.latency is not None


def _write(tmp_path: Path, name: str, **change) -> Path:
    raw = yaml.safe_load((ROOT / "configs" / "multivalue" / "tiny.yaml").read_text())
    for dotted, value in change.items():
        node, *rest = dotted.split("__")
        if rest:
            raw[node][rest[0]] = value
        else:
            raw[node] = value
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("change,match", [
    ({"alpha__lookback": 2}, "staleness_days"),
    ({"alpha__aggregates": {"x": {"how": "mode", "field": "eps"}}}, "how"),
    ({"alpha__aggregates": {"x": {"how": "mean"}}}, "'field' is required"),
    ({"run__mode": "nightly"}, "'mode'"),
    ({"mock__faults": ["gone@3"]}, "kind@session_index"),
    ({"extra": 1}, "unknown key"),
])
def test_invalid_config_names_the_key(tmp_path, change, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, "bad", **change), base=tmp_path)


def test_pipeline_run_modes_agree_and_daily_is_idempotent(tmp_path):
    stores = {}
    for mode in ("full", "sharded", "incremental"):
        cfg = load_config(_write(tmp_path, mode, run__mode=mode, run__scheduler="threads"), base=tmp_path)
        summary = pipeline.run(cfg, store_name=f"store_{mode}")
        assert summary["statuses"]["mv_active"]["FRESH"] > 30
        stores[mode] = cfg.work_dir / f"store_{mode}"
    for mode in ("sharded", "incremental"):
        r = compare_store(stores["full"], stores[mode])
        assert r["semantic_exact"] and r["bitwise_equal"], r["differences"]
    cfg = load_config(_write(tmp_path, "full", run__mode="full"), base=tmp_path)
    last = pipeline.case_engine(cfg.fixture, stores["full"], cfg.params).calendar.sessions[-1]
    out = pipeline.daily(cfg, last, store_name="store_full")    # already committed: same receipts, no new rows
    assert out["statuses"]["mv_active"] == "FRESH" and out["commits"] == 0
    assert set(out["stages_ms"]) >= {"open", "plan"} and out["wall_ms"] > 0


def test_latency_rows_carry_stage_breakdown_and_cli_daily_runs(tmp_path):
    from quant_engine import cli
    from quant_engine.eval.multivalue.latency import run_latency
    from quant_engine.book import STAGES
    path = _write(tmp_path, "lat", latency={"history_days": 2, "days": 1, "warmup_runs": 0, "repetitions": 2,
                                            "threads": 1, "fresh_process": True})
    cfg = load_config(path, base=tmp_path)
    out = run_latency(cfg)
    import csv
    rows = list(csv.DictReader((cfg.out_dir / "daily_latency.csv").open()))
    assert out["rows"] == len(rows) == 4 and {r["mode"] for r in rows} == {"single", "fresh_process"}
    for r in rows:
        assert int(r["fresh"]) == 4 and int(r["commits"]) == 4 and float(r["wall_ms"]) > 0
        staged = sum(float(r[f"{s}_ms"]) for s in STAGES)
        assert staged > 0 and abs(staged + float(r["other_ms"]) - float(r["wall_ms"])) < 0.001 * (len(STAGES) + 2)
    assert out["summary"]["single"]["all_fresh"]
    raw = yaml.safe_load(path.read_text())
    raw.update(fixture=str(cfg.fixture), work_dir=str(cfg.work_dir), out_dir=str(cfg.out_dir))
    abs_path = tmp_path / "abs.yaml"
    abs_path.write_text(yaml.safe_dump(raw))
    assert cli.main(["multivalue", "daily", "-c", str(abs_path)]) == 2          # --date is required for daily
    assert cli.main(["multivalue", "run", "-c", str(abs_path), "--dry-run"]) == 0
