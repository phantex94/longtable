"""Tests for AGENTS.md, cross-harness skill wiring, and the read-only guide CLI."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
import yaml

from quant_engine import cli, registry

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / ".agents" / "skills" / "longtable-ops"
SUB_SPACES = (
    "references/research-backfill.md",
    "references/daily-production.md",
    "references/alpha-authoring.md",
    "references/matrix-projection-and-modeling.md",
    "references/engine-maintenance.md",
    "references/cli-context-map.md",
)


def _run_json(capsys, argv: list[str]) -> dict:
    assert cli.main(argv) == 0, capsys.readouterr().err
    return json.loads(capsys.readouterr().out)


def test_guide_commands_and_default(capsys):
    default_out = _run_json(capsys, ["guide"])
    explicit_out = _run_json(capsys, ["guide", "commands"])
    assert default_out == explicit_out
    names = {row["command"] for row in explicit_out["commands"]}
    assert names == set(registry.COMMANDS)
    assert "alpha" in names and "guide" in names
    assert explicit_out["count"] == len(registry.COMMANDS)
    assert "run_record" not in explicit_out
    by_name = {row["command"]: row for row in explicit_out["commands"]}
    assert by_name["guide"]["configs"] == []
    assert len(by_name["access"]["configs"]) == 4
    for name, row in by_name.items():
        if name != "guide":
            assert row["configs"], f"missing configs for {name}"


def test_guide_configs_lists_shipped_yamls(capsys):
    out = _run_json(capsys, ["guide", "configs"])
    shipped = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("configs/*/*.yaml"))
    listed = sorted(item for items in out["by_command"].values() for item in items)
    assert out["total_files"] == len(shipped)
    assert listed == shipped


def test_guide_layers_reports_contract(capsys):
    out = _run_json(capsys, ["guide", "layers"])
    layers = {(row["layer"], row["name"]) for row in out["layers"]}
    assert {(0, "Backbone"), (1, "Lifecycle"), (2, "Operators"), (2, "Models"),
            (3, "Assembly and evaluation")} == layers
    assert any("sibling isolation" in rule.lower() for rule in out["rules"])


def test_guide_sizing_scenario_1_time_parallel(capsys):
    out = _run_json(capsys, [
        "guide", "sizing", "--tickers", "5000", "--days", "300",
        "--backdays", "120", "--alphas", "1", "--kernel-ms", "80", "--ram-gb", "32",
    ])
    assert out["scenario"] == "scenario_1_time_parallel"
    rec = out["recommendation"]
    assert rec["topology"] == "contiguous"
    assert rec["tasks"] == rec["shards"] == out["budget"]["workers"]
    assert out["budget"]["workers"] <= math.floor(32 / 2.0)
    assert out["budget"]["threads"] == 1
    assert out["budget"]["raw_budget_mb"] >= max(256, math.ceil(2 * 120 * 5000 * 10 * 8 / 1e6 * 1.35))
    assert any("cold small shards" in w.lower() for w in out["warnings"])


def test_guide_sizing_scenario_2a_alpha_parallel(capsys):
    out = _run_json(capsys, [
        "guide", "sizing", "--tickers", "5000", "--days", "1",
        "--backdays", "120", "--alphas", "50", "--kernel-ms", "80", "--ram-gb", "32",
    ])
    assert out["scenario"] == "scenario_2a_alpha_parallel"
    rec = out["recommendation"]
    assert rec["topology"] == "alpha_parallel"
    assert rec["read_mode"] == "shared_day"
    assert rec["chunks"] == rec["tasks"] == out["budget"]["workers"]
    assert out["budget"]["workers"] <= math.floor(32 / 2.0)
    assert any("1-alpha/task" in w.lower() for w in out["warnings"])


def test_guide_sizing_scenario_2b_light_single_process(capsys):
    out = _run_json(capsys, [
        "guide", "sizing", "--tickers", "5000", "--days", "1",
        "--backdays", "120", "--alphas", "50", "--kernel-ms", "1.5", "--ram-gb", "32",
    ])
    assert out["scenario"] == "scenario_2b_single_process"
    assert out["recommendation"]["mode"] == "single_process"
    assert out["recommendation"]["read_mode"] == "shared_day"
    assert out["recommendation"]["tasks"] == 1


def test_guide_sizing_tight_ram_and_large_budget(capsys):
    tight = _run_json(capsys, [
        "guide", "sizing", "--tickers", "5000", "--days", "300",
        "--backdays", "120", "--alphas", "1", "--daily-fields", "50",
        "--kernel-ms", "80", "--ram-gb", "3",
    ])
    assert tight["budget"]["max_workers_ram"] == 1
    assert tight["budget"]["workers"] == 1
    assert tight["budget"]["raw_budget_mb"] == math.ceil(2 * 120 * 5000 * 50 * 8 / 1e6 * 1.35)
    assert any("tight ram" in w.lower() for w in tight["warnings"])


@pytest.mark.parametrize("bad_args", [
    ["--tickers", "0"],
    ["--ram-gb", "-1"],
    ["--kernel-ms", "-5"],
    ["--daily-fields", "0"],
])
def test_guide_sizing_rejects_invalid_args(capsys, bad_args):
    assert cli.main(["guide", "sizing", *bad_args]) == 2
    assert "invalid_request" in capsys.readouterr().err


def test_guide_dry_run_and_help_epilogue(capsys):
    out = _run_json(capsys, ["guide", "sizing", "--dry-run"])
    assert out == {"command": "guide", "action": "sizing", "valid": True}
    help_text = cli.parser().format_help()
    assert "guide" in help_text
    assert ".agents/skills/longtable-ops/SKILL.md" in help_text
    sub_help = cli.parser()._subparsers._group_actions[0].choices["pipeline"].format_help()
    assert "--dry-run" in sub_help
    assert "longtable-ops" in sub_help


def test_agents_claude_and_skill_wiring():
    agents = ROOT / "AGENTS.md"
    assert agents.is_file()
    agent_lines = agents.read_text().splitlines()
    assert 80 <= len(agent_lines) <= 120

    claude = ROOT / "CLAUDE.md"
    assert claude.is_file()
    assert claude.read_text().strip() == "@AGENTS.md"

    symlink = ROOT / ".claude" / "skills"
    assert symlink.is_symlink()
    assert os.readlink(symlink) == "../.agents/skills"
    assert symlink.resolve() == (ROOT / ".agents" / "skills").resolve()

    skill_md = SKILL_DIR / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text()
    assert text.startswith("---\n")
    frontmatter = yaml.safe_load(text.split("---", 2)[1])
    assert frontmatter["name"] == "longtable-ops"
    assert frontmatter["description"]
    for rel in SUB_SPACES:
        assert (SKILL_DIR / rel).is_file(), f"missing {rel}"
        assert rel in text, f"{rel} not referenced in SKILL.md"


def test_agent_docs_sync_fallback_and_wiki():
    agents_text = (ROOT / "AGENTS.md").read_text()
    skill_text = (SKILL_DIR / "SKILL.md").read_text()
    daily_text = (SKILL_DIR / "references" / "daily-production.md").read_text()
    maint_text = (SKILL_DIR / "references" / "engine-maintenance.md").read_text()
    cli_map_text = (SKILL_DIR / "references" / "cli-context-map.md").read_text()
    wiki_url = "https://github.com/phantex94/longtable/wiki"

    for name, body in (
        ("AGENTS.md", agents_text),
        ("SKILL.md", skill_text),
        ("daily-production.md", daily_text),
        ("engine-maintenance.md", maint_text),
        ("cli-context-map.md", cli_map_text),
    ):
        assert "fallback.jsonl" in body, f"{name} missing fallback.jsonl"
        assert "receipts.jsonl" in body, f"{name} missing receipts.jsonl authority"
        assert wiki_url in body, f"{name} missing Wiki URL"

    for name, body in (("AGENTS.md", agents_text), ("engine-maintenance.md", maint_text)):
        assert "quant_engine/utils/fallback_logging.py" in body, f"{name} missing fallback_logging.py"
        assert "loguru>=0.7,<0.9" in body, f"{name} missing loguru dependency pin"
        assert "timing_fallback" in body, f"{name} missing timing_fallback test ref"

    assert "User-YAML-Configs" in agents_text and "User-CLI-Operations-Map" in agents_text
    assert "User-YAML-Configs" in cli_map_text and "User-CLI-Operations-Map" in cli_map_text
    assert "FALLBACK reuse count=N" in daily_text and "commit_seq" in daily_text
    assert "NOT_APPROVED" in agents_text and "NOT_APPROVED" in maint_text
    assert "loguru>=0.7,<0.9" in (ROOT / "requirements-dev.txt").read_text()
