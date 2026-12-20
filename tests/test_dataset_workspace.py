"""Portable inputs, paired workspace discovery and same-DI alpha execution."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from quant_engine import cli
from quant_engine.access import AlphaMetaError, discover_alphas, load_alpha
from quant_engine.api import OutputStore, Reason, Status, load_dataset, open_context
from quant_engine.operators.barra import load_basis
from quant_engine.utils.config import ROOT, ConfigError
from reference.oracles import raw_wls_residual

MOCK = ROOT / "configs/mock/dataset_tiny.yaml"
JOB = ROOT / "configs/alpha/workspace_tiny.yaml"
ENTRY = Path("data/mock/dataset_tiny/base/dataset.json")
WORK = Path("data/alpha/workspace_tiny")
PARENT = "JP/short_pressure@1"
CHILD = "JP/neutral_pressure@1:finite"


def command(capsys, *args, code=0):
    actual = cli.main(list(map(str, args)))
    out = capsys.readouterr()
    assert actual == code, (out.out, out.err)
    return json.loads(out.err if code == 2 else out.out)


def contents(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def workspace_args(entry):
    return ["-c", JOB, "--dataset", entry, "--alpha-dir", "alphas"]


@pytest.fixture
def client(tmp_path, monkeypatch, regional_project):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(regional_project / "alphas", "alphas")
    return shutil.copytree((regional_project / ENTRY).parent, tmp_path / "shared") / "dataset.json"


def test_external_dataset_check_run_and_replay(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    mock = ["mock", "dataset", "-c", MOCK]
    assert command(capsys, *mock, "--dry-run")["valid"] and not Path("data").exists()
    generated = command(capsys, *mock)
    assert generated["status"] == "generated" and Path(generated["dataset"]) == ENTRY
    assert command(capsys, *mock)["status"] == "kept"
    entry = shutil.copytree(ENTRY.parent, tmp_path / "a shared base") / "dataset.json"
    shutil.copytree(ROOT / "alphas/JP", "alphas/JP", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "alphas/TW").mkdir()
    Path("alphas/TW/unrelated.py").write_text("raise AssertionError('wrong market')")
    before = contents(entry.parent), contents(Path("alphas"))
    data = load_dataset(entry)
    assert data.dataset_id == generated["dataset_id"]
    assert data.catalog.root == entry.parent.resolve()
    assert not data.catalog.read_log
    assert data.region_spec.trace == {"region": "JP", "model_id": "BARRA_JPE4", "factor_count": 63}
    assert set(data.registry.families) == {"mkt/ohlcv", "alt/short_interest", "barra/basis",
                                           "barra/weight", "barra/exposure"}
    alphas = discover_alphas("alphas", data.region_spec)
    assert set(alphas) == {"short_pressure", "neutral_pressure", "pressure_signal"}
    assert {a.region for a in alphas.values()} == {"JP"}
    assert load_alpha("alphas/JP/short_pressure.json").region == "JP"
    args = workspace_args(entry)
    for action in ("check", "run"):
        assert command(capsys, "alpha", action, *args, "--dry-run")["valid"] and not WORK.exists()

    checked = command(capsys, "alpha", "check", *args)
    report = json.loads(Path(checked["artifact"]).read_text())
    assert report["ok"] and report["statuses"] == {"FRESH": 5} and not report["warnings"]
    assert report["snapshot"] == data.dataset_id
    assert all(c["parity_ok"] and c["bitwise_equal"] for c in report["equivalence"].values())
    assert report["pit"][0]["source_file_days"] == {"barra/basis": ["2023-02-09"]}
    assert set(report["pit"][0]["manifest_versions"]) == {
        "mkt/ohlcv:2023-02-10:r0", "alt/short_interest:2023-02-10:r0", "barra/basis:2023-02-09:r0"}

    result = command(capsys, "alpha", "run", *args)
    assert result["ok"] and result["status_counts"] == {"FRESH": 10}
    assert result["groups"] == ["short_pressure", "neutral_pressure"]
    assert Path(result["store"]) == WORK / "store/JP/alpha"
    store = OutputStore(result["store"])
    assert_residuals(data, alphas["short_pressure"], store, result["groups"])
    assert_dictionary(store, capsys)
    receipts = store.log.read_bytes()
    assert command(capsys, "alpha", "run", *args)["status_counts"] == {"FRESH": 10}
    assert store.log.read_bytes() == receipts
    assert before == (contents(entry.parent), contents(Path("alphas")))


def assert_residuals(data, alpha, store, groups):
    days = data.calendar.sessions[2:]
    for day in days:
        parent, child = [store.receipt(g, str(day), data.dataset_id) for g in groups]
        assert parent.alpha_id == PARENT and child.alpha_id == CHILD
        assert parent.status == child.status == Status.FRESH
        assert parent.cutoff == child.cutoff == data.calendar.cutoff(day).isoformat()
        assert child.parents == [f"short_pressure:{day}:FRESH"]
        market_day, basis_day = [data.calendar.prev_td(day, lag) for lag in (1, 2)]
        assert parent.source_file_days == {name: [str(market_day)] for name in ("mkt/ohlcv", "alt/short_interest")}
        assert child.source_file_days == {"barra/basis": [str(basis_day)]}
        with open_context(data, alpha, day) as ctx:
            prices = ctx.read("mkt/ohlcv", fields=["open", "close"]).last()
            short = ctx.read("alt/short_interest.short_ratio").last()[:, 0]
        signal = (prices[:, 1] / prices[:, 0] - 1) * short
        np.testing.assert_array_equal(store.read(parent)["pressure"], signal)
        ref, = data.catalog.entries("barra/basis", basis_day)
        asset = load_basis(data.catalog, ref, data.calendar.cutoff(day), region_spec=data.region_spec)
        basis = asset.basis
        output = store.read(child)
        _, left, right = np.intersect1d(output["instrument_id"], basis.axis_ids, return_indices=True)
        w = basis.sqrt_w[right]
        expected = np.full(len(signal), np.nan)
        expected[left] = raw_wls_residual(basis.weighted_x[right] / w[:, None], w**2, signal[left]).residual
        np.testing.assert_allclose(output["pressure"], expected, rtol=0, atol=1e-12)


def assert_dictionary(store, capsys):
    dictionary = json.loads((store.root / "alpha_dictionary.json").read_text())
    source, target = f"{PARENT}.pressure", f"{CHILD}.pressure"
    assert dictionary["field_lineage"] == [{"from": source, "to": target}]
    assert dictionary["fields"][target]["parents"] == [source]
    tags = dictionary["fields"][target]["effective_tags"]
    assert tags["data_source_type"] == ["price_volume", "short_interest"]
    assert tags["signal_style"] == ["momentum", "residual"]
    assert tags["horizon"] == ["daily"]
    for key, field in dictionary["fields"].items():
        group = dictionary["groups"][field["group"]]
        assert group["columns"][field["column"]]["has_marks"]
        assert all(key in dictionary["by_tag"][f"{facet}:{v}"] for facet, values in field["effective_tags"].items()
                   for v in values)
    query = command(capsys, "guide", "dictionary", "--store", store.root, "--tag", "data_source_type=short_interest")
    assert set(query["matches"]) == set(dictionary["groups"]) | set(dictionary["fields"])
    l1, l2 = store.specs.records()
    assert l2["binding"]["dependencies"] == {"short_pressure": l1["spec_ref"]}
    assert l2["field_lineage"] == dictionary["field_lineage"]
    assert "data_source_type" not in store.specs.path.read_text()


@pytest.mark.parametrize("code,count", [("JP", 63), ("TW", 61), ("CN", 47)])
def test_mock_is_repeatable_and_all_links_resolve(tmp_path, monkeypatch, capsys, code, count):
    monkeypatch.chdir(tmp_path)
    raw = yaml.safe_load(MOCK.read_text())
    config = tmp_path / "market.yaml"
    for work in ("first", "second"):
        config.write_text(yaml.safe_dump(dict(raw, region=code, work_dir=work)))
        out = command(capsys, "mock", "dataset", "-c", config)
        assert out["region"] == code and out["factor_count"] == count
    assert contents(Path("first/base")) == contents(Path("second/base"))
    data = load_dataset(out["dataset"])
    assert data.registry["barra/basis"].di_shift_back_days == 1
    for name, family in data.registry.families.items():
        assert family.region == code
        assert data.catalog.file_days(name) == list(data.calendar.sessions[:-1])
        for day in data.catalog.file_days(name):
            ref, = data.catalog.entries(name, day)
            assert ref.path == family.path_template.format(file_day=day)
            assert data.catalog.complete(ref)
            assert set(data.catalog.columns(ref)) == {*family.key, family.known_at, *family.fields}
    config.write_text(yaml.safe_dump(dict(raw, region=code, work_dir="first", tickers=100)))
    assert "different dataset" in command(capsys, "mock", "dataset", "-c", config, code=2)["error"]
    assert contents(Path("first/base")) == contents(Path("second/base"))


def test_mock_rejects_a_changed_decision_clock(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    command(capsys, "mock", "dataset", "-c", MOCK)
    calendar = ENTRY.parent / "calendar.json"
    calendar.write_text(json.dumps(dict(json.loads(calendar.read_text()), cutoff_local="10:00:00")))
    before = contents(ENTRY.parent)
    assert "different dataset" in command(capsys, "mock", "dataset", "-c", MOCK, code=2)["error"]
    assert contents(ENTRY.parent) == before


@pytest.mark.parametrize("region", ["TW", "DEFAULT", None])
def test_folder_region_wins_only_when_omitted(client, capsys, region):
    path = Path("alphas/JP/short_pressure.json")
    meta = json.loads(path.read_text())
    path.write_text(json.dumps(dict(meta, region="JP")))
    assert load_alpha(path).region == "JP"
    path.write_text(json.dumps(dict(meta, region=region)))
    with pytest.raises(AlphaMetaError, match="region"):
        discover_alphas("alphas", "JP")
    error = command(capsys, "alpha", "check", *workspace_args(client), "--dry-run", code=2)
    assert "region" in error["error"] and not WORK.exists()


@pytest.mark.parametrize("fault,match", [
    ("missing_py", "orphan"), ("missing_json", "orphan"), ("name", "file name"),
    ("family_field", "undeclared_fields"), ("parent_field", "missing_columns"), ("parent", "bad_parent"),
    ("tag", "signal_style"), ("directory", "alphas/JP"),
])
def test_dry_run_rejects_broken_workspace_links(client, capsys, fault, match):
    folder = Path("alphas/JP")
    path = folder / "neutral_pressure.json"
    meta = json.loads(path.read_text())
    if fault == "missing_py":
        (folder / "orphan.json").write_text("{}")
    elif fault == "missing_json":
        (folder / "orphan.py").write_text("")
    elif fault == "name":
        meta["name"] = "another_group"
    elif fault == "family_field":
        path = folder / "short_pressure.json"
        meta = json.loads(path.read_text())
        meta["reads"][0]["fields"] = ["typo"]
    elif fault == "parent_field":
        meta["reads"][0]["fields"] = ["typo"]
    elif fault == "parent":
        meta["reads"][0]["alpha"] = "missing"
    elif fault == "tag":
        meta["tags"]["signal_style"] = "unknown"
    path.write_text(json.dumps(meta))
    args = workspace_args(client)
    if fault == "directory":
        args[-1] = str(folder)
    error = command(capsys, "alpha", "run", *args, "--dry-run", code=2)
    assert match in error["error"] and not WORK.exists()


@pytest.mark.parametrize("family,key,value", [
    (None, "dataset_id", ""), (None, "region", "DEFAULT"), (None, "timezone", "Asia/Taipei"),
    (None, "calendar", "../calendar.json"), (None, "partitions_manifest", "/partitions.jsonl"),
    (None, "extra", 1), ("mkt/ohlcv", "fields", {"close": "money"}), ("mkt/ohlcv", "fields", {}),
    ("mkt/ohlcv", "grain", "daily"), ("mkt/ohlcv", "di_index", "instrument_id"),
    ("mkt/ohlcv", "known_at", None), ("mkt/ohlcv", "di_shift_back_days", True),
    ("mkt/ohlcv", "path_template", "fixed.parquet"), ("mkt/ohlcv", "path_template", "../{file_day}.parquet"),
    ("mkt/ohlcv", "path_template", "{file_day}/{unknown}.parquet"),
    ("mkt/ohlcv", "path_template", "other/{file_day}.parquet"),
    ("alt/short_interest", "data_source_type", "free_text"), ("barra/basis", "barra_model_id", ""),
    ("barra/basis", "factor_count", 62), ("barra/basis", "di_shift_back_days", 0),
])
def test_invalid_descriptors_are_named_and_refused(client, capsys, family, key, value):
    raw = json.loads(client.read_text())
    obj = raw["families"][family] if family else raw
    obj[key] = value
    client.write_text(json.dumps(raw))
    error = command(capsys, "alpha", "check", *workspace_args(client), "--dry-run", code=2)
    assert "dataset.json" in error["error"] and not WORK.exists()
    assert key in error["error"] or (key == "barra_model_id" and "model_id" in error["error"])


def test_relative_links_are_used_on_open_and_refresh(client, monkeypatch):
    import quant_engine.utils.config as config
    monkeypatch.setattr(config, "load_region", lambda *a: pytest.fail("unexpected region lookup"))
    raw = json.loads(client.read_text())
    folder = client.parent / "metadata"
    folder.mkdir()
    for key in ("partitions_manifest", "calendar"):
        old = client.parent / raw[key]
        old.rename(folder / old.name)
        raw[key] = f"metadata/{old.name}"
    client.write_text(json.dumps(raw))
    data = load_dataset(client)
    assert not data.catalog.read_log
    data.catalog.refresh()
    assert data.catalog.file_days("barra/basis") == list(data.calendar.sessions[:-1])
    alphas = discover_alphas("alphas", data.region_spec)
    with open_context(data, alphas["short_pressure"], data.calendar.sessions[-1]) as ctx:
        assert ctx.read("mkt/ohlcv.close").last().shape == (96, 1)


def test_client_needs_only_market_short_interest_and_precomputed_basis(client, capsys, monkeypatch):
    monkeypatch.setattr("quant_engine.utils.config.load_region", lambda *a: pytest.fail("unexpected region lookup"))
    root = Path("shared inputs")
    root.mkdir()
    raw = json.loads(client.read_text())
    names = ("mkt/ohlcv", "alt/short_interest", "barra/basis")
    raw["families"] = {name: raw["families"][name] for name in names}
    entry = root / "dataset.json"
    entry.write_text(json.dumps(raw))
    shutil.copyfile(client.parent / raw["calendar"], root / raw["calendar"])
    manifest = raw["partitions_manifest"]
    lines = (client.parent / manifest).read_text().splitlines(keepends=True)
    (root / manifest).write_text("".join(line for line in lines if json.loads(line)["dataset"] in names))
    for name in names:
        shutil.copytree(client.parent / name, root / name)
    before = contents(root)
    result = command(capsys, "alpha", "run", *workspace_args(entry))
    assert result["status_counts"] == {"FRESH": 10}
    assert before == contents(root)


def test_external_client_runs_without_repo_fixtures_or_region_configs(client, tmp_path):
    engine = tmp_path / "engine"
    for folder in ("quant_engine", "configs/taxonomy"):
        shutil.copytree(ROOT / folder, engine / folder, ignore=shutil.ignore_patterns("__pycache__"))
    job = tmp_path / "client.yaml"
    shutil.copyfile(JOB, job)
    for action in ("check", "run"):
        args = [sys.executable, "-B", "-m", "quant_engine", "alpha", action, "-c", job,
                "--dataset", client, "--alpha-dir", tmp_path / "alphas"]
        result = subprocess.run(args, env=dict(os.environ, PYTHONPATH=str(engine)), capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["ok"]
    assert (WORK / "store/JP/alpha/alpha_dictionary.json").is_file()
    assert not (engine / "data").exists()


def test_mislabeled_basis_cannot_publish_a_fresh_residual(client, capsys):
    raw = json.loads(client.read_text())
    raw["families"]["barra/basis"]["barra_model_id"] = "OTHER_MODEL"
    client.write_text(json.dumps(raw))
    result = command(capsys, "alpha", "run", *workspace_args(client), code=1)
    assert not result["ok"] and result["status_counts"] == {"FRESH": 5, "QUARANTINED": 5}
    receipts = OutputStore(result["store"]).receipts("alpha")
    assert {r.output_group for r in receipts if r.status == Status.FRESH} == {"short_pressure"}


def test_revisions_require_independent_snapshots_and_respect_cutoff(client):
    data = load_dataset(client)
    manifest = data.catalog.manifest
    lines = [json.loads(line) for line in manifest.read_text().splitlines()]
    name = "mkt/ohlcv"
    day, before, after = data.calendar.sessions[:3]
    old = next(row for row in lines if row["dataset"] == name and row["file_day"] == str(day))
    new = dict(old, revision_id="r1", snapshot_id=f"{name}:{day}:r1", available_time=f"{before}T09:00:00+09:00")
    lines.append(new)
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ConfigError, match="distinct paths"):
        data.catalog.refresh()

    raw = json.loads(client.read_text())
    template = "mkt/ohlcv/date={file_day}/{revision_id}.parquet"
    raw["families"][name]["path_template"] = template
    for row in lines:
        if row["dataset"] == name:
            path = template.format(**row)
            shutil.copyfile(client.parent / row["path"], client.parent / path)
            row["path"] = path
    client.write_text(json.dumps(raw))
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines))
    data = load_dataset(client)
    for decision, revision in ((before, "r0"), (after, "r1")):
        ref, reason = data.catalog.resolve(name, day, data.calendar.cutoff(decision))
        assert reason is None and ref.revision_id == revision
        assert data.catalog.read_log[-1] == (ref.snapshot_id, "integrity")


def test_workspace_checks_row_knowledge_independently_of_manifest(client, capsys):
    data = load_dataset(client)
    day = data.calendar.sessions[2]
    ref, = data.catalog.entries("mkt/ohlcv", data.calendar.prev_td(day, 1))
    path = data.catalog.path(ref)
    frame = pl.read_parquet(path)
    frame[0, "available_time"] = data.calendar.cutoff(day).isoformat()
    frame[1, "available_time"] = f"{day}T08:30:00.000000001+09:00"
    frame.write_parquet(path)
    with open_context(data, "alphas/JP/short_pressure.json", day) as ctx:
        close = ctx.read("mkt/ohlcv.close").last()[:, 0]
        assert close[0] == frame[0, "close"] and np.isnan(close[1])
    result = command(capsys, "alpha", "check", *workspace_args(client))
    ledger = json.loads(Path(result["artifact"]).read_text())["pit"]
    assert [row["late_rows_dropped"] for row in ledger] == [1, 0, 0, 0, 0]


@pytest.mark.parametrize("fault,reason", [
    ("missing", Reason.MISSING_PARTITION), ("uncommitted", Reason.NOT_COMMITTED),
    ("late", Reason.NOT_AVAILABLE_AT_CUTOFF),
])
def test_manifest_gates_apply_to_present_basis_files(client, capsys, fault, reason):
    data = load_dataset(client)
    day = data.calendar.sessions[-1]
    risk = data.calendar.prev_td(day, 2)
    ref, = data.catalog.entries("barra/basis", risk)
    assert data.catalog.path(ref).is_file()
    manifest = data.catalog.manifest
    lines = [json.loads(line) for line in manifest.read_text().splitlines()]
    row = next(line for line in lines if line["snapshot_id"] == ref.snapshot_id)
    if fault == "missing":
        lines.remove(row)
    elif fault == "late":
        row["available_time"] = f"{day}T08:30:01+09:00"
    else:
        row["status"] = "staged"
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines))
    summary = command(capsys, "alpha", "run", *workspace_args(client))
    assert summary["status_counts"] == {"FRESH": 9, "FALLBACK": 1}
    store = OutputStore(summary["store"])
    child = store.receipt("neutral_pressure", str(day), data.dataset_id)
    assert child.fallback_reason == reason and child.fallback_depth == 1
    assert child.resolved_di == str(data.calendar.prev_td(day, 1))
    assert child.source_file_days == {"barra/basis": [str(data.calendar.prev_td(day, 3))]}
    assert store.receipt("short_pressure", str(day), data.dataset_id).status == Status.FRESH
    assert json.loads((store.root / "fallback.jsonl").read_text())["commit_seq"] == child.commit_seq
    assert data.catalog.path(ref).is_file()


def test_wrong_field_type_fails_after_visibility_check(client):
    raw = json.loads(client.read_text())
    raw["families"]["mkt/ohlcv"]["fields"]["close"] = "int64"
    client.write_text(json.dumps(raw))
    data = load_dataset(client)
    day = data.calendar.sessions[0]
    assert data.catalog.resolve("mkt/ohlcv", day, data.calendar.cutoff(day)) == (None, Reason.NOT_AVAILABLE_AT_CUTOFF)
    assert not data.catalog.read_log
    cutoff = data.calendar.cutoff(data.calendar.next_td(day))
    assert data.catalog.resolve("mkt/ohlcv", day, cutoff) == (None, Reason.CORRUPT_PARTITION)


def test_external_inputs_cannot_be_output_directories(client, capsys):
    config = Path("external.yaml")
    raw = yaml.safe_load(JOB.read_text())
    for target in (client.parent, client.parent / "output", Path("alphas/JP")):
        config.write_text(yaml.safe_dump(dict(raw, work_dir=str(target))))
        error = command(capsys, "alpha", "run", "-c", config, "--dataset", client, "--alpha-dir", "alphas", code=2)
        assert "work_dir" in error["error"]
    assert not (client.parent / "output").exists()
    (client.parent / "metadata").symlink_to(client.parent.parent, target_is_directory=True)
    manifest = json.loads(client.read_text())
    manifest["partitions_manifest"] = "metadata/partitions.jsonl"
    client.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError, match="escapes"):
        load_dataset(client)


def test_retagging_a_family_updates_both_groups_without_recomputation(client, monkeypatch, capsys):
    args = workspace_args(client)
    result = command(capsys, "alpha", "run", *args)
    root = Path(result["store"])
    initial = contents(root)
    raw = json.loads(client.read_text())
    raw["families"]["alt/short_interest"]["data_source_type"] = "orderbook_flow"
    client.write_text(json.dumps(raw))
    monkeypatch.setattr("quant_engine.runtime.run_operator", lambda *a, **kw: pytest.fail("unexpected computation"))
    assert command(capsys, "alpha", "run", *args)["status_counts"] == {"FRESH": 10}
    final = contents(root)
    assert {p for p in initial if initial[p] != final[p]} == {Path("alpha_dictionary.json")}
    tags = json.loads(final[Path("alpha_dictionary.json")])["by_tag"]
    assert "data_source_type:short_interest" not in tags
    assert set(tags["data_source_type:orderbook_flow"]) == {
        PARENT, CHILD, f"{PARENT}.pressure", f"{PARENT}.pressure_rank", f"{CHILD}.pressure"}


def test_workspace_requires_both_inputs_and_protects_unowned_paths(client, capsys):
    for flags in ([], ["--alpha-dir", "alphas"], ["--dataset", client]):
        response = command(capsys, "alpha", "check", "-c", JOB, *flags, "--dry-run", code=2)
        assert "--dataset and --alpha-dir" in response["error"]
    assert not WORK.exists()
    WORK.mkdir(parents=True)
    (WORK / "notes.txt").write_text("research notes")
    for action in ("check", "run"):
        refusal = command(capsys, "alpha", action, *workspace_args(client), code=2)
        assert refusal["refusal"] == "not_owned"
    assert contents(WORK) == {Path("notes.txt"): b"research notes"}


def test_independent_target_uses_only_its_own_declared_inputs(client, capsys):
    raw = yaml.safe_load(JOB.read_text())
    config = Path("parent.yaml")
    config.write_text(yaml.safe_dump(dict(raw, alpha="short_pressure", region="TW")))
    args = ["-c", config, "--dataset", client, "--alpha-dir", "alphas"]
    assert "region" in command(capsys, "alpha", "check", *args, "--dry-run", code=2)["error"]
    config.write_text(yaml.safe_dump(dict(raw, alpha="short_pressure")))
    summary = command(capsys, "alpha", "run", *args)
    assert summary["groups"] == ["short_pressure"] and summary["status_counts"] == {"FRESH": 5}
    store = OutputStore(summary["store"])
    assert len(store.specs.records()) == 1
    assert all(r.alpha_id == PARENT for r in store.receipts("alpha"))
    assert command(capsys, "alpha", "run", *workspace_args(client))["status_counts"] == {"FRESH": 10}
    assert len(OutputStore(store.root).receipts("alpha")) == 10
