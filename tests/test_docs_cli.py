"""Validate documented commands and execute tiny examples in a disposable project."""
from __future__ import annotations

import importlib.util
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from quant_engine import acceptance, cli

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "data", "results", ".git"}
ARCHIVE = ("docs", "archive")                                               # read-only historical contracts
HISTORY = {"docs/CHANGELOG.md", "results/DECISIONS.md"}                     # history may name what was removed
REMOVED = ("generate_mock.py", "benchmark_barra.py", "benchmark_ridge.py", "mock.generate_daily")
COMMAND = re.compile(r"python3? (?:-m quant_engine(?:\.[\w.]+)?|[\w./-]+\.py)(?:[^`|#\n(]*)")
PLACEHOLDERS = {"<profile>": "tiny", "tiny|dev": "tiny", "core|barra|ridge": "ridge", "residualize|dump": "residualize",
                "fit|infer|run": "fit", "full|incremental|sharded": "full"}
EXECUTE_ORDER = ("mock", "mock dataset", "alpha check", "alpha run", "alpha submit", "alpha promote", "registry sync",
                 "prod plan", "prod backfill", "prod daily", "barra residualize", "barra dump",
                 "ridge fit", "ridge infer", "ridge run", "pipeline", "backfill", "daily")


def doc_files() -> list[Path]:
    out = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        skipped = set(rel.parts) & SKIP_DIRS or rel.parts[:2] == ARCHIVE or rel.as_posix() in HISTORY
        if path.suffix in (".md", ".yaml") and not skipped:
            out.append(path)
    return out


def commands() -> list[tuple[str, str]]:
    found = []
    for path in doc_files():
        for line in path.read_text().splitlines():
            for k, v in PLACEHOLDERS.items():
                line = line.replace(k, v)
            for match in COMMAND.finditer(line):
                text = re.sub(r"\s*\[[^\]]*\]", "", match.group(0)).strip().rstrip(".,;:)")   # optional [..] parts
                if "<" not in text and len(shlex.split(text)) > 2 - text.count(" -m "):   # bare mentions are prose
                    found.append((path.relative_to(ROOT).as_posix(), text))
    return sorted(set(found))


def _kind(argv: list[str]) -> str:
    return " ".join(argv[:2]) if len(argv) > 1 and argv[1] in cli.ACTIONS.get(argv[0], ()) else argv[0]


def _review_backend(root: Path):
    folder = root / "data/review/JP"
    folder.mkdir(parents=True)
    shutil.copyfile(root / "examples/mock_backend_JP/region.yaml", folder / "region.yaml")


def test_docs_name_no_removed_commands():
    hits = [f"{p.relative_to(ROOT)}: {name}" for p in doc_files() for name in REMOVED if name in p.read_text()]
    assert not hits, hits


def test_docs_show_engine_commands():
    shown = {text for _, text in commands()}
    assert any(t.startswith("python -m quant_engine acceptance -c configs/acceptance/") for t in shown)
    assert any(t.startswith("python -m quant_engine daily -c") for t in shown)


@pytest.mark.parametrize("where,text", commands(), ids=lambda x: x if isinstance(x, str) and len(x) < 60 else None)
def test_documented_command_is_valid(where, text, capsys, request, monkeypatch):
    argv = shlex.split(text)[1:]
    if argv[:2] == ["-m", "quant_engine"]:
        args = argv[2:]
        if _kind(args) in ("alpha submit", "alpha promote"):
            _review_backend(request.getfixturevalue("production_project"))
            if _kind(args) == "alpha promote":
                assert cli.main(["alpha", "submit", "--alpha", "alphas/JP/short_pressure.json", "--owner", "research",
                                 "--backend", "data/review/JP", "--registry", "data/review/registry_index.json"]) == 0
        elif "--dataset" in args or "--registry" in args or args[0] == "prod":
            monkeypatch.chdir(request.getfixturevalue("regional_project"))
        assert cli.main([*args, "--dry-run"]) == 0, f"{where}: {text}: {capsys.readouterr().err}"
    elif argv[:2] == ["-m", "quant_engine.acceptance"]:
        acceptance.build_parser().parse_args(argv[2:])
    elif argv[0] == "-m":   # developer module of a case (e.g. quant_engine.eval.access.parity): must exist
        assert importlib.util.find_spec(argv[1]) is not None, f"{where}: module {argv[1]} does not exist"
    elif argv[0] == "mock/generate.py":
        args = [a for a in argv[1:] if a != "--dry-run"]
        done = subprocess.run([sys.executable, "mock/generate.py", *args, "--dry-run"], cwd=ROOT, capture_output=True)
        assert done.returncode == 0, f"{where}: {text}: {done.stderr.decode()[-500:]}"
    else:
        assert (ROOT / argv[0]).is_file(), f"{where}: script {argv[0]} does not exist"


@pytest.mark.slow
def test_documented_tiny_commands_run(tmp_path):
    """Execute the cheap tiny engine commands the docs show, in dependency order."""
    shown = {text for _, text in commands() if text.startswith("python -m quant_engine ")
             and ("tiny" in text or "registry sync" in text or "data/review/" in text)}
    runs = sorted((shlex.split(t)[3:] for t in shown), key=lambda a: EXECUTE_ORDER.index(_kind(a))
                  if _kind(a) in EXECUTE_ORDER else 99)
    # Config paths and run records are relative to the installed engine root.
    for folder in ("quant_engine", "mock", "configs", "alphas", "examples", "reference"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    _review_backend(tmp_path)
    executed = []
    for argv in runs:
        if _kind(argv) in EXECUTE_ORDER:
            subprocess.run([sys.executable, "-m", "quant_engine", *argv], cwd=tmp_path, check=True)
            executed.append(_kind(argv))
    assert {"mock", "mock dataset", "alpha check", "alpha run", "pipeline", "daily", "barra residualize"} <= set(executed)
    assert {"alpha submit", "alpha promote", "registry sync", "prod plan", "prod backfill", "prod daily"} <= set(executed)
