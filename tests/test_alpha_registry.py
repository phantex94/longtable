"""Immutable versions, validation gates, lifecycle transitions and cross-market discovery."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from quant_engine.api import OutputStore
from quant_engine.eval.ams.backend import Backend

from .test_production import BACKEND, ENTRY, INDEX, L1, L2, L3, MANIFEST, TAG, command, contents, read, write

SOURCE = Path("alphas/JP/short_pressure.json")


def submit(capsys, *args, path=SOURCE, owner="alice", backend=BACKEND, code=0):
    return command(capsys, "alpha", "submit", "--alpha", path, "--owner", owner, "--backend", backend,
                   "--registry", INDEX, *args, code=code)


def promote(capsys, identity, status, *args, code=0):
    return command(capsys, "alpha", "promote", "--alpha", identity, "--backend", BACKEND, "--registry", INDEX,
                   "--status", status, *args, code=code)


def test_unified_index_and_isolated_owner_names(production_project, capsys):
    before = contents(Path("examples"))
    assert submit(capsys, "--dry-run", "--dataset", ENTRY)["valid"]
    assert contents(Path("examples")) == before
    one = submit(capsys, path=SOURCE.with_suffix(".py"))
    two = submit(capsys, "--status", "approved", owner="bob")
    assert one["status"] == "staged" and two["status"] == "approved"
    assert "immutable" in submit(capsys, "--status", "approved", code=2)["error"]
    assert "immutable" in submit(capsys, "--dry-run", code=2)["error"]
    backend = Backend.read(BACKEND)
    alphas = [backend.versions[r["alpha_id"]].load(backend.market) for r in (one, two)]
    assert [type(a).__module__ for a in alphas] == [
        "qe_alpha_JP_alice__short_pressure_1", "qe_alpha_JP_bob__short_pressure_1",
    ]
    assert alphas[0].compute.__globals__ is not alphas[1].compute.__globals__
    tw = Path("examples/mock_backend_TW")
    for ext in (".json", ".py"):
        shutil.copyfile(SOURCE.with_suffix(ext), Path("alphas/TW") / SOURCE.with_suffix(ext).name)
    submit(capsys, "--status", "approved", path="alphas/TW/short_pressure.json", backend=tw)
    observed = read(INDEX)
    ids = {L1, L2, L3, one["alpha_id"], two["alpha_id"], "TW/alice__short_pressure@1"}
    assert set(observed["alphas"]) == ids
    tag = command(capsys, "guide", "dictionary", "--registry", INDEX, "--tag", TAG)
    assert set(tag["alphas"]) == ids and set(tag["matches"]) == ids | set(observed["fields"])
    assert tag["fields"]["TW/alice__short_pressure@1.pressure"]["level"] == "L1"
    command(capsys, "registry", "sync", "--backend", BACKEND, "--registry", INDEX)
    assert read(INDEX) == observed
    rebuilt = INDEX.with_name("rebuilt.json")
    command(capsys, "registry", "sync", "--backend", tw, "--backend", BACKEND, "examples/mock_backend_CN",
            "--registry", rebuilt)
    assert read(rebuilt) == observed


def test_approved_graph_with_two_owners_and_a_shared_parent(production_project, capsys):
    source = SOURCE.with_name("neutral_pressure.json")
    raw = read(source)
    raw["reads"][0]["alpha"] = "demo__short_pressure"
    source.write_text(json.dumps(raw))
    flags = ("--status", "approved", "--dataset", ENTRY)
    child = submit(capsys, *flags, path=source)
    signal = submit(capsys, *flags, path=SOURCE.with_name("pressure_signal.json"))
    assert child["parents"] == {"demo__short_pressure": L1}
    assert signal["parents"] == {"alice__neutral_pressure": child["alpha_id"]}
    raw = yaml.safe_load(MANIFEST.read_text())
    raw["L2"].append({"alpha_id": child["alpha_id"], "inputs": [L1 + ".pressure"]})
    raw["L3"].append({"alpha_id": signal["alpha_id"], "inputs": [child["alpha_id"] + ".pressure"]})
    write(MANIFEST, raw)
    result = command(capsys, "prod", "daily", "-c", MANIFEST, "--date", "2023-02-13")
    assert result["status_counts"] == {"FRESH": 5}
    store = OutputStore(Path(result["store"]))
    rows = {r.alpha_id: store.read(r) for r in store.receipts("alpha")}
    assert rows[L3].equals(rows[signal["alpha_id"]])
    assert rows[L2 + ":finite"].equals(rows[child["alpha_id"] + ":finite"])
    assert read(result["prod_state"])["sleeves"]["short_interest"]["field_count"] == 6


def test_transition_gates_do_not_change_source_or_bypass_approval(production_project, capsys):
    raw = read(SOURCE)
    SOURCE.write_text(json.dumps(dict(raw, version="1.1")))
    staged = submit(capsys, "--eval-ref", "research/short", "--eval-status", "reviewed", owner="demo")
    identity = staged["alpha_id"]
    assert identity == "JP/demo__short_pressure@1.1"
    manifest = MANIFEST.read_text().replace(L1, identity)
    MANIFEST.write_text(manifest)
    version = Path(staged["path"])
    code = {p: p.read_bytes() for p in version.glob("alpha.*")}
    assert "staged" in command(capsys, "prod", "plan", "-c", MANIFEST, code=2)["error"]
    assert not Path("data/prod").exists()
    plan = command(capsys, "prod", "plan", "-c", MANIFEST, "--allow-staged")
    assert identity in read(plan["prod_state"])["resolved_versions"]
    assert read(plan["prod_state"])["approvals"][identity] == "staged"
    for flags in ([], ["--allow-staged"]):
        command(capsys, "prod", "daily", "-c", MANIFEST, "--date", "2023-02-13", *flags, code=2)
    assert not Path(plan["store"]).exists()
    assert "transition" in promote(capsys, identity, "deprecated", code=2)["error"]
    assert promote(capsys, identity, "approved", "--dry-run")["valid"]
    assert read(INDEX)["alphas"][identity]["status"] == "staged"
    promote(capsys, identity, "approved")
    record = read(version / "submission.json")
    assert record["status"] == read(INDEX)["alphas"][identity]["status"] == "approved"
    assert record["eval_ref"] == "research/short" and record["eval_status"] == "reviewed"
    command(capsys, "prod", "daily", "-c", MANIFEST, "--date", "2023-02-13")
    assert read(plan["prod_state"])["approvals"][identity] == "approved"
    promote(capsys, identity, "deprecated")
    assert read(INDEX)["alphas"][identity]["status"] == "deprecated"
    assert "deprecated" in command(capsys, "prod", "plan", "-c", MANIFEST, "--allow-staged", code=2)["error"]
    assert "deprecated" in command(capsys, "prod", "backfill", "-c", MANIFEST, code=2)["error"]
    assert "transition" in promote(capsys, identity, "approved", code=2)["error"]
    assert all(p.read_bytes() == original for p, original in code.items())


@pytest.mark.parametrize("bad", [
    "open('unexpected', 'w')", "from pathlib import Path\nPath('unexpected').write_text('unsafe')",
    "import os as fs\nfs.listdir('.')", "import polars as pl\npl.scan_parquet('x')",
    "from polars import read_parquet as read\nread('x')", "from numpy import load as data",
    "import pyarrow.parquet as pq\npq.read_table('x')", "import builtins as core\ncore.open('x')",
    "exec('pass')", "eval('0')", "__import__('io')", "class Bad:\n    def read(self, ctx): return ctx.access.catalog",
])
def test_io_gate_precedes_any_python_execution(production_project, capsys, bad):
    path = SOURCE.with_suffix(".py")
    path.write_text("raise AssertionError('ran before AST validation')\n" + bad + "\n" + path.read_text())
    before = contents(Path("examples"))
    assert "unsafe alpha" in submit(capsys, code=2)["error"]
    assert not Path("unexpected").exists() and contents(Path("examples")) == before


@pytest.mark.parametrize("change,match", [
    ({"name": "../other"}, "name"), ({"version": ".."}, "version"), ({"owner": "other"}, "owner"),
    ({"region": "TW"}, "region"), ({"region": "DEFAULT"}, "region"),
    ({"outputs": ["pressure", "pressure"]}, "unique"),
    ({"outputs": [{"name": "a", "dtype": "price"}]}, "dtype"),
    ({"outputs": [{"name": "a", "nullable": "false"}]}, "nullable"),
    ({"outputs": [{"name": "a", "tags": {"economic_driver": "unknown"}}]}, "economic_driver"),
    ({"tags": {"industry": "tech"}}, "facet"), ({"outputs": ["use_day"]}, "reserved"),
])
def test_invalid_submission_is_side_effect_free(production_project, capsys, change, match):
    before = contents(Path("examples"))
    SOURCE.write_text(json.dumps({**read(SOURCE), **change}))
    assert match in submit(capsys, code=2)["error"]
    assert contents(Path("examples")) == before


def test_missing_links_region_owner_and_single_class(production_project, capsys):
    before = contents(Path("examples"))
    assert "region" in submit(capsys, backend="examples/mock_backend_TW", code=2)["error"]
    assert "owner" in submit(capsys, owner="../other", code=2)["error"]
    assert "parent" in submit(capsys, path=SOURCE.with_name("neutral_pressure.json"), code=2)["error"]
    code = SOURCE.with_suffix(".py")
    for text in (code.read_text() + "\nclass Second(Alpha): pass\n", "from quant_engine.access import Alpha\n"):
        code.write_text(text)
        assert "exactly one Alpha" in submit(capsys, code=2)["error"]
    assert contents(Path("examples")) == before


def test_optional_check_gate_refuses_bad_compute(production_project, capsys):
    path = SOURCE.with_suffix(".py")
    path.write_text(path.read_text().replace("alt/short_interest.short_ratio", "undeclared.field"))
    before = contents(Path("examples"))
    assert submit(capsys, "--dry-run", "--dataset", ENTRY)["valid"]
    assert "alpha check" in submit(capsys, "--dataset", ENTRY, code=2)["error"]
    assert contents(Path("examples")) == before


@pytest.mark.parametrize("extra,reason", [
    ('"name": "extra"', "duplicate key"),
    ('"params": {"value": NaN}', "finite"),
    ('"params": {"value": 1e999}', "finite"),
])
def test_ambiguous_json_is_refused(production_project, capsys, extra, reason):
    before = contents(Path("examples"))
    SOURCE.write_text("{" + extra + "," + SOURCE.read_text()[1:])
    assert reason in submit(capsys, code=2)["error"]
    assert contents(Path("examples")) == before


def test_sync_rechecks_parity_and_records_bitwise_separately(production_project, capsys):
    path = BACKEND / read(INDEX)["alphas"][L1]["path"] / "submission.json"
    record = read(path)
    args = ["registry", "sync", "--backend", BACKEND, "--registry", INDEX]
    record["check"]["bitwise_ok"] = False
    path.write_text(json.dumps(record))
    assert command(capsys, *args)["alphas"] == 3
    before = INDEX.read_bytes()
    record["check"]["parity_ok"] = False
    path.write_text(json.dumps(record))
    assert "parity_ok" in command(capsys, *args, code=2)["error"]
    assert INDEX.read_bytes() == before


def test_contract_and_implementation_are_required(production_project, capsys):
    path = SOURCE.with_suffix(".py")
    original = path.read_text()
    path.write_text("from quant_engine.access import Alpha\nclass Missing(Alpha): pass\n")
    assert "compute" in submit(capsys, code=2)["error"]
    path.write_text(original + """
    def spec(self, registry):
        from dataclasses import replace
        return replace(super().spec(registry), outputs=("different",))
""")
    assert "submitted contract" in submit(capsys, "--dataset", ENTRY, code=2)["error"]


@pytest.mark.parametrize("action", ["submit", "promote"])
def test_failed_index_publication_rolls_back_backend(production_project, monkeypatch, capsys, action):
    before = contents(Path("examples"))
    original = os.replace

    def fail_index(source, destination):
        if Path(destination) == INDEX:
            assert read(source)["alphas"] != read(INDEX)["alphas"]
            raise OSError("index publication interrupted")
        return original(source, destination)

    monkeypatch.setattr(os, "replace", fail_index)
    error = submit(capsys, code=2) if action == "submit" else promote(capsys, L1, "deprecated", code=2)
    assert "interrupted" in error["error"]
    assert contents(Path("examples")) == before
    assert not list(Path("examples").rglob("*.pending-*"))
    assert not list(Path("examples").rglob(".incoming-*"))


@pytest.mark.parametrize("owners,expected", [(("alice", "bob"), 2), (("alice", "alice"), 1)])
def test_concurrent_submissions(production_project, monkeypatch, owners, expected):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from quant_engine import cli
    from quant_engine.eval.ams import submission
    from quant_engine.utils.config import ConfigError

    ready = Barrier(2, timeout=10)
    writer = submission.writer

    def simultaneous(root):
        ready.wait()
        return writer(root)

    def publish(owner):
        args = cli.parser().parse_args(["alpha", "submit", "--alpha", str(SOURCE), "--backend", str(BACKEND),
                                        "--registry", str(INDEX), "--owner", owner])
        try:
            return submission.update(args)["alpha_id"]
        except ConfigError as exc:
            assert "immutable" in str(exc)
            return None

    monkeypatch.setattr(submission, "writer", simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, owners))
    assert sum(r is not None for r in results) == expected
    indexes = read(INDEX)
    assert set(indexes["alphas"]) == {L1, L2, L3} | {f"JP/{owner}__short_pressure@1" for owner in owners}
    assert set(indexes["alphas"]) == set(Backend.read(BACKEND).versions)


def test_submission_keeps_registry_outside_base_and_versions(production_project, capsys):
    before = contents(ENTRY.parent), contents(BACKEND)
    for path in (ENTRY.parent / "registry.json", BACKEND / "alphas/registry.json"):
        command(capsys, "alpha", "submit", "--alpha", SOURCE, "--backend", BACKEND, "--owner", "research",
                "--registry", path, "--dataset", ENTRY, code=2)
    assert (contents(ENTRY.parent), contents(BACKEND)) == before


def test_registry_rejects_symlinks_and_duplicate_markets(production_project, capsys):
    duplicate = Path("other")
    shutil.copytree(BACKEND, duplicate)
    before = INDEX.read_bytes()
    command(capsys, "registry", "sync", "--backend", BACKEND, duplicate, "--registry", INDEX, code=2)
    (BACKEND / "alphas/L1/alice__short_pressure").symlink_to(duplicate, target_is_directory=True)
    assert "directory" in submit(capsys, code=2)["error"]
    assert INDEX.read_bytes() == before
