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

from longtable import acceptance, cli

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "data", "results", ".git"}
ARCHIVE = ("docs", "archive")                                               # read-only historical contracts
HISTORY = {"docs/CHANGELOG.md", "results/DECISIONS.md"}                     # history may name what was removed
REMOVED = ("generate_mock.py", "benchmark_barra.py", "benchmark_ridge.py", "mock.generate_daily")
_CLI_CMDS = "|".join(re.escape(c) for c in sorted(cli.COMMANDS))
COMMAND = re.compile(
    rf"(?:python3? (?:-m longtable(?:\.[\w.]+)?|[\w./-]+\.py)|\bltb (?:{_CLI_CMDS})\b)(?:[^`|#\n(]*)"
)
PLACEHOLDERS = {"<profile>": "tiny", "tiny|dev": "tiny", "core|barra|ridge": "ridge", "residualize|dump": "residualize",
                "fit|infer|run": "fit", "full|incremental|sharded": "full"}
EXECUTE_ORDER = ("mock", "barra residualize", "barra dump", "ridge fit", "ridge infer", "ridge run", "pipeline",
                 "backfill", "daily")


def doc_files() -> list[Path]:
    out = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        skipped = set(rel.parts) & SKIP_DIRS or rel.parts[:2] == ARCHIVE or rel.as_posix() in HISTORY
        if path.suffix in (".md", ".yaml") and not skipped:
            out.append(path)
    return out


def _cli_args(text: str) -> list[str] | None:
    tokens = shlex.split(text)
    if tokens[0] == "ltb":
        return tokens[1:]
    if len(tokens) >= 3 and tokens[1:3] == ["-m", "longtable"]:
        return tokens[3:]
    return None


def _is_runnable(tokens: list[str]) -> bool:
    if tokens[0] == "ltb":
        return len(tokens) > 2
    if len(tokens) >= 3 and tokens[1:3] == ["-m", "longtable"]:
        return len(tokens) > 3
    return len(tokens) > 2 - (1 if len(tokens) >= 2 and tokens[1] == "-m" else 0)


def commands() -> list[tuple[str, str]]:
    found = []
    for path in doc_files():
        for line in path.read_text().splitlines():
            for k, v in PLACEHOLDERS.items():
                line = line.replace(k, v)
            for match in COMMAND.finditer(line):
                text = re.sub(r"\s*\[[^\]]*\]", "", match.group(0)).strip().rstrip(".,;:)")   # optional [..] parts
                if "<" not in text and _is_runnable(shlex.split(text)):                       # bare mentions are prose
                    found.append((path.relative_to(ROOT).as_posix(), text))
    return sorted(set(found))


def _kind(argv: list[str]) -> str:
    return " ".join(argv[:2]) if argv[0] in cli.ACTIONS else argv[0]


def test_docs_name_no_removed_commands():
    hits = [f"{p.relative_to(ROOT)}: {name}" for p in doc_files() for name in REMOVED if name in p.read_text()]
    assert not hits, hits


def test_docs_show_engine_commands():
    shown = {text for _, text in commands()}
    assert any(t.startswith(("ltb acceptance -c configs/acceptance/",
                             "python -m longtable acceptance -c configs/acceptance/")) for t in shown)
    assert any(t.startswith(("ltb daily -c", "python -m longtable daily -c")) for t in shown)
    assert any(t.startswith("ltb ") for t in shown)
    assert _cli_args("ltb guide regions") == ["guide", "regions"]
    assert _cli_args("python -m longtable guide regions") == ["guide", "regions"]


@pytest.mark.parametrize("where,text", commands(), ids=lambda x: x if isinstance(x, str) and len(x) < 60 else None)
def test_documented_command_is_valid(where, text, capsys):
    cli_args = _cli_args(text)
    if cli_args is not None:
        assert cli.main([*cli_args, "--dry-run"]) == 0, f"{where}: {text}: {capsys.readouterr().err}"
        return
    argv = shlex.split(text)[1:]
    if argv[:2] == ["-m", "longtable.acceptance"]:
        acceptance.build_parser().parse_args(argv[2:])
    elif argv[0] == "-m":   # developer module of a case (e.g. longtable.eval.access.parity): must exist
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
    shown = {tuple(_cli_args(text)) for _, text in commands() if _cli_args(text) is not None and "tiny" in text}
    runs = sorted((list(a) for a in shown), key=lambda a: EXECUTE_ORDER.index(_kind(a))
                  if _kind(a) in EXECUTE_ORDER else 99)
    # Config paths and run records are relative to the installed engine root.
    for folder in ("longtable", "mock", "configs", "alphas", "reference"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    executed = []
    for argv in runs:
        if _kind(argv) in EXECUTE_ORDER:
            subprocess.run([sys.executable, "-m", "longtable", *argv], cwd=tmp_path, check=True)
            executed.append(_kind(argv))
    assert {"pipeline", "daily", "barra residualize"} <= set(executed)
