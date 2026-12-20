"""Workspace to production, including physical scans, frozen state and replay."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from quant_engine import cli
from quant_engine.access import DataAccess
from quant_engine.api import OutputStore
from quant_engine.utils.comparison import compare_stores
from quant_engine.utils.config import ROOT

from .access.test_parent_projection import _damage_chunks

ENTRY = Path("data/mock/dataset_tiny/base/dataset.json")
BACKEND = Path("examples/mock_backend_JP")
INDEX = Path("examples/registry_index.json")
MANIFEST = Path("configs/prod/tiny_jp.yaml")
L1 = "JP/demo__short_pressure@1"
L2 = "JP/demo__neutral_pressure@1"
L3 = "JP/demo__pressure_signal@1"
TAG = "economic_driver=short_interest"


def command(capsys, *args, code=0):
    actual = cli.main(list(map(str, args)))
    out = capsys.readouterr()
    assert actual == code, (out.out, out.err)
    return json.loads(out.err if code == 2 else out.out)


def contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, raw):
    path.write_text(yaml.safe_dump(raw, sort_keys=False))


def _assert_store(store, state):
    specs = store.specs.records()
    dictionary = read(store.root / "alpha_dictionary.json")
    receipts = store.receipts("alpha")
    assert len(specs) == 3 and len(receipts) == 15
    versions = {v["spec_ref"]: v for v in state["resolved_versions"].values()}
    for spec in specs:
        version = versions[spec["spec_ref"]]
        assert version["alpha_id"] == spec["alpha_id"]
        assert version["operator_version"] == spec["operator_version"]
        assert version["binding"] == spec["binding"]
    assert {r["alpha_id"] for r in specs} == set(dictionary["groups"]) == {L1, L2 + ":finite", L3}
    assert state["field_lineage"] == dictionary["field_lineage"] == [
        {"from": L1 + ".pressure", "to": L2 + ":finite.pressure"},
        {"from": L2 + ":finite.pressure", "to": L3 + ".signal"},
    ]
    assert state["field_lineage"] == [e for spec in specs for e in spec["field_lineage"]]
    assert state["resolved_versions"][L2]["alpha_id"] == L2 + ":finite"
    assert state["sleeves"]["short_interest"]["fields"] == sorted(dictionary["fields"])
    assert state["sleeves"]["short_interest"]["fresh_pct"] == 100
    assert state["last_run"]["action"] == "daily"
    assert state["last_run"]["status_counts"] == {"FRESH": 3}
    rows = [json.loads(line) for line in store.log.read_bytes().splitlines()]
    assert all("binding" not in r["diagnostics"] and r["spec_ref"] for r in rows)
    assert len([r for r in rows if "parent_refs" in r]) == 10
    for row in rows:
        for parent in row.get("parent_refs", []):
            assert parent["commit_seq"] == row["commit_seq"] - 1
            assert parent["use_day"] == rows[parent["commit_seq"] - 1]["use_day"] == row["use_day"]
    for i in range(0, len(receipts), 3):
        parent, neutral, signal = receipts[i:i + 3]
        assert set(store.read(parent).columns) >= {"pressure", "pressure_rank"}
        residual = store.read(neutral)["pressure"].to_numpy()
        expected = (residual - np.nanmean(residual)) / np.nanstd(residual)
        np.testing.assert_allclose(store.read(signal)["signal"].to_numpy(), expected, atol=1e-12)
    assert "economic_driver" not in store.specs.path.read_text()


def test_submit_plan_backfill_daily_and_shadow(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for folder in ("configs", "alphas/JP"):
        shutil.copytree(ROOT / folder, folder, ignore=shutil.ignore_patterns("__pycache__"))
    backends = [BACKEND, Path("examples/mock_backend_CN"), Path("examples/mock_backend_TW")]
    for root in backends:
        root.mkdir(parents=True)
        shutil.copyfile(ROOT / root / "region.yaml", root / "region.yaml")
    shutil.copytree(ROOT / BACKEND / "production", BACKEND / "production")
    base = command(capsys, "mock", "dataset", "-c", "configs/mock/dataset_tiny.yaml")
    assert base["dataset"] == str(ENTRY)
    inputs = contents(ENTRY.parent), contents(Path("alphas"))
    sync = ["registry", "sync", "--registry", INDEX, "--backend", *backends]
    assert command(capsys, *sync)["alphas"] == 0

    def submit(name):
        args = ["alpha", "submit", "--owner", "demo", "--alpha", f"alphas/JP/{name}.json", "--dataset", ENTRY,
                "--backend", BACKEND, "--registry", INDEX, "--status", "approved"]
        result = command(capsys, *args)
        assert result["check"]["parity_ok"] and result["check"]["bitwise_ok"]
        path = Path(result["path"])
        assert read(path / "submission.json")["alpha_id"] == result["alpha_id"]
        for ext in ("py", "json"):
            assert (path / f"alpha.{ext}").read_bytes() == Path(f"alphas/JP/{name}.{ext}").read_bytes()
        return result["alpha_id"]

    assert [submit(name) for name in ("short_pressure", "neutral_pressure", "pressure_signal")] == [L1, L2, L3]
    assert (contents(ENTRY.parent), contents(Path("alphas"))) == inputs
    index = read(INDEX)
    assert index == read(ROOT / INDEX)
    assert set(index["backends"]) == {"JP", "TW", "CN"}
    assert command(capsys, *sync)["fields"] == 4 and read(INDEX) == index
    query = command(capsys, "guide", "dictionary", "--registry", INDEX, "--tag", TAG)
    assert L2 + ".pressure" in query["matches"] == index["by_tag"]["economic_driver:short_interest"]
    assert query["fields"][L2 + ".pressure"]["parents"] == [L1 + ".pressure"]

    def prod(action, *extra, code=0):
        return command(capsys, "prod", action, "-c", MANIFEST, *extra, code=code)

    assert prod("plan", "--dry-run")["valid"] and not Path("data/prod").exists()
    plan = prod("plan")
    store_path = Path(plan["store"])
    state = read(plan["prod_state"])
    assert not store_path.exists()
    assert state["dataset_id"] == base["dataset_id"]
    assert set(state["resolved_versions"]) == {L1, L2, L3}
    assert state["approvals"] == plan["approvals"] == dict.fromkeys((L1, L2, L3), "approved")
    assert state["sleeves"]["short_interest"]["field_count"] == 4
    equivalent = command(capsys, "prod", "plan", "-c", BACKEND / "production/prod_manifest.yaml")
    assert equivalent["store"] == plan["store"] and read(equivalent["prod_state"]) == state

    scanned = []
    scan = pl.scan_parquet

    def damaged_sibling(path, *args, **kwargs):
        if isinstance(path, Path) and path.is_relative_to(store_path / "alpha/demo__short_pressure"):
            scanned.append(path)
            copy = tmp_path / path.name
            shutil.copyfile(path, copy)
            _damage_chunks(copy, ["pressure_rank", "pressure_rank__filled", "pressure_rank__absent"])
            return scan(copy, *args, **kwargs)
        return scan(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pl, "scan_parquet", damaged_sibling)
        backfill = prod("backfill", "--start", base["start"], "--end", "2023-02-16")
        assert backfill["status_counts"] == {"FRESH": 12}
        daily = prod("daily", "--date", base["end"])
        assert daily["status_counts"] == {"FRESH": 3}
    store = OutputStore(store_path)
    assert len(scanned) == 5
    assert set(scanned) == {store.root / r.path for r in store.receipts("alpha") if r.alpha_id == L1}
    _assert_store(store, read(plan["prod_state"]))
    matches = command(capsys, "guide", "dictionary", "--store", store.root, "--tag", TAG)
    assert L2 + ":finite.pressure" in matches["matches"]
    before = contents(store.root)
    assert prod("backfill")["kernel_runs"] == 0
    assert contents(store.root) == before

    source = Path("alphas/JP/short_pressure.json")
    source.write_text(json.dumps(dict(read(source), version="2")))
    bumped = submit("short_pressure")
    assert bumped == "JP/demo__short_pressure@2"
    raw = yaml.safe_load(MANIFEST.read_text())
    raw["L1"][0]["alpha_id"] = bumped
    raw["L2"][0]["inputs"] = [bumped + ".pressure"]
    write(MANIFEST, raw)
    assert "production_id" in prod("plan", code=2)["error"]
    write(MANIFEST, dict(raw, production_id="shadow"))
    shadow = prod("plan")
    assert shadow["store"] != str(store.root)
    assert prod("backfill")["status_counts"] == {"FRESH": 15}
    shadow_store = OutputStore(Path(shadow["store"]))
    assert shadow_store.specs.records()[0]["alpha_id"] == bumped
    assert read(shadow["prod_state"])["field_lineage"][0]["from"] == bumped + ".pressure"
    assert contents(store.root) == before and contents(ENTRY.parent) == inputs[0]


def test_three_markets_share_one_portable_index(production_project, capsys):
    mock = Path("configs/mock/dataset_tiny.yaml")
    backends = [BACKEND]
    for region in ("TW", "CN"):
        backend = Path(f"examples/mock_backend_{region}")
        backends.append(backend)
        config = mock.with_name(f"dataset_{region}.yaml")
        write(config, dict(yaml.safe_load(mock.read_text()), region=region, work_dir=f"data/mock/{region}"))
        base = command(capsys, "mock", "dataset", "-c", config)
        workspace = Path("alphas") / region
        for name in ("short_pressure", "neutral_pressure", "pressure_signal"):
            for ext in ("json", "py"):
                shutil.copy(Path("alphas/JP") / f"{name}.{ext}", workspace)
            result = command(capsys, "alpha", "submit", "--alpha", workspace / f"{name}.json", "--owner", "demo",
                             "--status", "approved", "--backend", backend, "--registry", INDEX, "--dataset", base["dataset"])
            assert result["check"]["parity_ok"] and result["check"]["bitwise_ok"]
    registry = read(INDEX)
    assert len(registry["alphas"]) == 9 and len(registry["fields"]) == 12
    rebuilt = INDEX.with_name("rebuilt.json")
    command(capsys, "registry", "sync", "--registry", rebuilt, "--backend", *reversed(backends))
    assert rebuilt.read_bytes() == INDEX.read_bytes()
    keys = registry["alphas"].keys() | registry["fields"].keys()
    assert all(set(values) <= keys for values in registry["by_tag"].values())
    assert set(registry["by_tag"]["economic_driver:short_interest"]) == keys
    for region, factors in (("JP", 63), ("TW", 61), ("CN", 47)):
        manifest = MANIFEST
        if region != "JP":
            manifest = MANIFEST.with_name(f"tiny_{region}.yaml")
            text = MANIFEST.read_text().replace("JP", region).replace("dataset_tiny", region)
            write(manifest, dict(yaml.safe_load(text), production_id=f"tiny_{region}"))
        plan = command(capsys, "prod", "plan", "-c", manifest)
        assert plan["region"] == region and plan["factor_count"] == factors
        result = command(capsys, "prod", "backfill", "-c", manifest)
        assert result["status_counts"] == {"FRESH": 15}
        assert command(capsys, "prod", "daily", "-c", manifest, "--date", result["end"])["kernel_runs"] == 0
        store = OutputStore(Path(result["store"]))
        for row in store.receipts("alpha"):
            assert row.region == region and (store.root / row.path).is_file()
        assert read(plan["prod_state"])["field_lineage"] == read(store.root / "alpha_dictionary.json")["field_lineage"]


@pytest.mark.parametrize("path,value", [
    (["case"], "pipeline"), (["production_id"], "../output"), (["region"], "TW"), (["unknown"], True),
    (["backend"], "../../examples/mock_backend_TW"), (["dataset"], "missing"), (["registry"], "missing.json"),
    (["L1"], []), (["L1", 0, "barra_decomp", "mode"], "fill"), (["L1", 0, "barra_decomp", "extra"], 0),
    (["L1", 0, "inputs"], ["raw.close"]), (["L2", 0, "alpha_id"], L1), (["L2", 0, "alpha_id"], L2 + "0"),
    (["L2", 0, "inputs"], []), (["L2", 0, "inputs"], [L1 + ".pressure_rank"]),
    (["L2", 0, "inputs"], [L1 + ".pressure", L1 + ".pressure"]), (["L2", 0, "inputs"], [L1 + ".unknown"]),
    (["L3", 0, "inputs"], [L1 + ".pressure"]), (["L3", 0, "inputs"], [L2 + ".pressure_rank"]),
    (["L2"], []), (["L3"], None), (["execution", "workers"], 0),
    (["execution", "raw_budget_mb"], float("nan")), (["execution", "block_days"], True),
    (["execution", "max_fallback_depth"], -1), (["execution", "read_mode"], "separate"),
    (["store_root"], "../../examples/mock_backend_JP/output"),
    (["store_root"], "../../data/mock/dataset_tiny/base/output"),
])
def test_manifest_fails_closed(production_project, capsys, path, value):
    raw = yaml.safe_load(MANIFEST.read_text())
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    write(MANIFEST, raw)
    before = contents(Path("."))
    error = command(capsys, "prod", "plan", "-c", MANIFEST, "--dry-run", code=2)
    assert str(MANIFEST) in error["error"]
    assert contents(Path(".")) == before


@pytest.mark.parametrize("action,flags", [
    ("daily", []), ("daily", ["--date", "2023-02-12"]), ("daily", ["--date", "2023-02-09"]),
    ("plan", ["--start", "2023-02-13"]), ("backfill", ["--allow-staged"]), ("backfill", ["--date", "2023-02-15"]),
    ("backfill", ["--start", "2023-02-14", "--end", "2023-02-13"]), ("backfill", ["--end", "2023-02-20"]),
])
def test_manifest_rejects_wrong_invocation(production_project, capsys, action, flags):
    command(capsys, "prod", action, "-c", MANIFEST, *flags, code=2)
    assert not Path("data/prod").exists()


@pytest.mark.parametrize("fault", ["backend", "status", "region", "schema", "field", "path", "tags", "model", "clock"])
def test_plan_verifies_registry_against_backend_and_dataset(production_project, capsys, fault):
    index = read(INDEX)
    if fault == "backend":
        index["backends"]["JP"]["path"] = "other"
    elif fault in ("status", "region", "path"):
        index["alphas"][L2][fault] = "mismatch"
    elif fault == "schema":
        index["fields"][L1 + ".pressure"]["dtype"] = "float32"
    elif fault == "field":
        del index["fields"][L1 + ".pressure"]
    elif fault == "tags":
        index["by_tag"]["economic_driver:short_interest"] = []
    else:
        region = BACKEND / "region.yaml"
        raw = yaml.safe_load(region.read_text())
        if fault == "model":
            raw["barra"]["factors"].reverse()
        else:
            raw["cutoff_time"] = "08:45:00"
        write(region, raw)
    INDEX.write_text(json.dumps(index))
    command(capsys, "prod", "plan", "-c", MANIFEST, code=2)
    assert not Path("data/prod").exists()


@pytest.mark.parametrize("mode", ["finite", "nonzero", "padding"])
def test_effective_barra_policy_reaches_spec_and_output(production_project, capsys, mode):
    raw = yaml.safe_load(MANIFEST.read_text())
    raw["L1"][0]["barra_decomp"]["mode"] = mode
    write(MANIFEST, raw)
    result = command(capsys, "prod", "daily", "-c", MANIFEST, "--date", "2023-02-13")
    store = OutputStore(Path(result["store"]))
    _, neutral, signal = store.receipts("alpha")
    assert neutral.alpha_id == f"{L2}:{mode}"
    assert f"decomp_mode={mode}" in neutral.diagnostics["binding"]["params"]["policy"]
    assert read(result["prod_state"])["resolved_versions"][L2]["decomp_mode"] == mode
    assert signal.diagnostics["binding"]["dependencies"][neutral.output_group]["binding"]["decomp_mode"] == mode
    assert ("pressure__filled" in store.read(neutral).columns) == (mode != "padding")


def test_execution_settings_preserve_contracts_outputs_and_reader_budget(production_project, capsys, monkeypatch):
    args = ["prod", "backfill", "-c", MANIFEST]
    baseline = command(capsys, *args)
    expected = read(baseline["prod_state"])["resolved_versions"]
    raw = yaml.safe_load(MANIFEST.read_text())
    budgets = []
    initialize = DataAccess.__init__

    def observe(access, *args, **kwargs):
        initialize(access, *args, **kwargs)
        budgets.append(access.raw.budget_bytes)

    monkeypatch.setattr(DataAccess, "__init__", observe)
    for mode in ("shared_day", "shared_rings", "independent"):
        budgets.clear()
        raw["execution"].update(read_mode=mode, raw_budget_mb=2, block_days=2)
        write(MANIFEST, dict(raw, production_id=mode))
        output = command(capsys, *args)
        assert set(budgets) == {2 * 2**20}, mode
        assert read(output["prod_state"])["resolved_versions"] == expected
        comparison = compare_stores(Path(output["store"]), Path(baseline["store"]))
        assert comparison["receipts"] == 15 and comparison["bitwise_equal"]


def test_retag_updates_registry_sleeves_and_dictionary_without_recomputation(production_project, capsys):
    backfill = ["prod", "backfill", "-c", MANIFEST]
    initial = command(capsys, *backfill)
    store = Path(initial["store"])
    before = contents(store)
    path = BACKEND / read(INDEX)["alphas"][L1]["path"] / "alpha.json"
    meta = read(path)
    meta["tags"]["economic_driver"] = "trading_flow"
    path.write_text(json.dumps(meta))
    assert "registry sync" in command(capsys, *backfill, code=2)["error"]
    command(capsys, "registry", "sync", "--backend", BACKEND, "--registry", INDEX)
    result = command(capsys, *backfill)
    assert result["kernel_runs"] == 0
    assert set(read(result["prod_state"])["sleeves"]) == {"trading_flow"}
    assert L2 + ".pressure" in read(INDEX)["by_tag"]["economic_driver:trading_flow"]
    assert L2 + ":finite.pressure" in read(store / "alpha_dictionary.json")["by_tag"]["economic_driver:trading_flow"]
    assert {p for p, value in contents(store).items() if value != before[p]} == {Path("alpha_dictionary.json")}


def test_production_fallback_and_replay(production_project, capsys):
    manifest = ENTRY.parent / "partitions.jsonl"
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows
                                if (row["dataset"], row["file_day"]) != ("alt/short_interest", "2023-02-15")))
    args = ["prod", "backfill", "-c", str(MANIFEST)]
    assert cli.main(args) == 0
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["status_counts"] == {"FRESH": 12, "FALLBACK": 3}
    assert output.err.count("WARNING") == 3
    store = Path(result["store"])
    before = contents(store)
    events = [json.loads(line) for line in before[Path("fallback.jsonl")].splitlines()]
    committed = [json.loads(line) for line in before[Path("receipts.jsonl")].splitlines()]
    assert len(events) == 3
    for event in events:
        receipt = committed[event["commit_seq"] - 1]
        assert receipt["status"] == "FALLBACK" and event["output_group"] == receipt["output_group"]
        assert event["requested_di"] == "2023-02-16" and event["resolved_di"] == "2023-02-15"
    sleeve = read(result["prod_state"])["sleeves"]["short_interest"]
    assert sleeve["status_counts"] == {"FRESH": 16, "FALLBACK": 4} and sleeve["fresh_pct"] == 80
    assert cli.main(args) == 0
    replay = capsys.readouterr()
    assert json.loads(replay.out)["kernel_runs"] == 0
    assert "FALLBACK reuse count=3" in replay.err and "WARNING" not in replay.err
    assert before == contents(store)


def test_duplicate_keys_are_rejected_at_any_depth(production_project, capsys):
    original = MANIFEST.read_text()
    for raw in (original + "region: JP\n", original + "  read_mode: shared_rings\n"):
        MANIFEST.write_text(raw)
        error = command(capsys, "prod", "plan", "-c", MANIFEST, code=2)
        assert "duplicate key" in error["error"] and str(MANIFEST) in error["error"]
    assert not Path("data/prod").exists()


def test_unowned_store_cannot_be_claimed(production_project, capsys):
    root = Path("data/prod")
    root.mkdir()
    (root / "unrelated").write_text("retain")
    before = contents(root)
    error = command(capsys, "prod", "plan", "-c", MANIFEST, code=2)
    assert error["refusal"] == "not_owned"
    assert contents(root) == before


def test_interrupted_daily_pins_contracts_before_first_commit(production_project, capsys, monkeypatch):
    from quant_engine.eval.ams import production

    args = ["prod", "daily", "-c", MANIFEST, "--date", "2023-02-13"]
    run_groups = production.run_groups

    def stop_after_l1(engine, names, day, **kwargs):
        if engine.dag[names[0]].level == "L2":
            raise OSError("interrupted after L1")
        return run_groups(engine, names, day, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(production, "run_groups", stop_after_l1)
        assert "interrupted" in command(capsys, *args, code=2)["error"]
    root = Path("data/prod/tiny_jp")
    frozen = read(root / "prod_state.json")
    assert not frozen["last_run"]
    store = OutputStore(root / "store/JP/alpha")
    assert [r.alpha_id for r in store.receipts("alpha")] == [L1]
    path = BACKEND / read(INDEX)["alphas"][L2]["path"] / "alpha.json"
    original = path.read_bytes()
    path.write_text(json.dumps(dict(read(path), params={"weight": 2})))
    before = contents(root)
    assert "frozen plan differs" in command(capsys, *args, code=2)["error"]
    assert contents(root) == before
    path.write_bytes(original)
    replay = command(capsys, *args)
    assert replay["kernel_runs"] == 2 and replay["status_counts"] == {"FRESH": 3}
    assert read(replay["prod_state"])["resolved_versions"] == frozen["resolved_versions"]
    assert len(store.receipts("alpha")) == 3


@pytest.mark.parametrize("child", ["runs", "prod_state.json", "store"])
def test_output_links_cannot_alias_inputs(production_project, capsys, child):
    root = Path("data/prod/tiny_jp")
    root.mkdir(parents=True)
    (root / child).symlink_to(ENTRY.parent, target_is_directory=True)
    before = contents(ENTRY.parent)
    assert "symlink" in command(capsys, "prod", "backfill", "-c", MANIFEST, code=2)["error"]
    assert contents(ENTRY.parent) == before
