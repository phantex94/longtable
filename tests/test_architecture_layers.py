"""Enforce the dependency directions in docs/ARCHITECTURE_LAYERS.md."""
import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


ENGINE = Path(__file__).resolve().parents[1] / "quant_engine"
BACKBONE = {
    "__init__", "access", "alignment", "api", "catalog", "owned", "planner",
    "profiling", "records", "runtime", "segmented", "storage", "temporal", "utils",
}
ASSEMBLY = {
    "__main__", "acceptance", "benchmark", "book", "chain", "cli", "config",
    "eval", "evidence", "registry", "report", "scale",
}


ENTRY_POINTS = ("access.bench.__main__", "access.parity.__main__")


def _layer(module):
    if any(module == entry or module.startswith(entry + ".") for entry in ENTRY_POINTS):
        return 3
    root = module.split(".")[0]
    if root in BACKBONE:
        return 0
    if root == "lifecycle":
        return 1
    if root in {"operators", "models"}:
        return 2
    if root in ASSEMBLY:
        return 3
    raise AssertionError(f"Assign {module} to an architecture layer")


def _allowed(source, target):
    src = _layer(source)
    if src == 3:
        return True  # Assembly can import every layer.
    dst = _layer(target)
    if src == dst == 2:
        return source.split(".")[:2] == target.split(".")[:2]
    if source.startswith("operators.") and dst == 1:
        return False
    return dst <= src


def _imports(source, code):
    package = f"quant_engine.{source}".rpartition(".")[0]
    for node in ast.walk(ast.parse(code, filename=source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{base}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            name = node.args[0]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                if ast.unparse(node.func) in {"importlib.import_module", "import_module", "__import__"}:
                    yield node.lineno, resolve_name(name.value, package)


def _violations(source, code):
    _layer(source)  # Classify even files with no imports.
    for line, name in _imports(source, code):
        if name.startswith("quant_engine."):
            target = name.removeprefix("quant_engine.")
            if not _allowed(source, target):
                yield f"{source}:{line} -> {target}"


def test_architecture_layers():
    violations = []
    for path in sorted(ENGINE.rglob("*.py")):
        source = ".".join(path.relative_to(ENGINE).with_suffix("").parts)
        violations.extend(_violations(source, path.read_text()))
    assert not violations, "\n" + "\n".join(violations)


@pytest.mark.parametrize("source, code", [
    ("access.context", "from .parity.__main__ import main"),
    ("__init__", "from . import cli"),
    ("access.alpha", "def f():\n    from .. import lifecycle as lc"),
    ("lifecycle.__init__", "import os, quant_engine.models.ridge as ridge"),
    ("models.tree.train", "from .. import ridge"),
    ("models.ridge.lab", "from ...operators.barra import *"),
    ("operators.barra.kernel", "from quant_engine.operators import multivalue"),
    ("operators.multivalue.__init__", "from ...lifecycle import ModelPin"),
    ("models.__init__", "from .ridge import predict"),
    ("operators.barra.config", "from quant_engine import config as cfg"),
    ("models.tree.train", "importlib.import_module('quant_engine.models.ridge')"),
])
def test_guard_rejects_reverse_and_sibling_imports(source, code):
    assert list(_violations(source, code))


def test_guard_requires_explicit_layer_for_new_roots():
    with pytest.raises(AssertionError, match="Assign unknown"):
        list(_violations("unknown", ""))
