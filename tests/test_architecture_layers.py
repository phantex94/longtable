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
    loaders = {"importlib.import_module", "import_module", "__import__", "builtins.__import__"}
    calls = []
    for node in ast.walk(ast.parse(code, filename=source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib" and alias.asname:
                    loaders.add(f"{alias.asname}.import_module")
                if alias.name == "builtins" and alias.asname:
                    loaders.add(f"{alias.asname}.__import__")
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                target = f"{base}.{alias.name}"
                if target in loaders and alias.asname:
                    loaders.add(alias.asname)
                yield node.lineno, target
        elif isinstance(node, ast.Call):
            name = _argument(node, 0, "name")
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                calls.append((node, name.value))

    for call, name in calls:
        if ast.unparse(call.func) not in loaders:
            continue
        base = _argument(call, 1, "package")
        anchor = base.value if isinstance(base, ast.Constant) and isinstance(base.value, str) else package
        level = _argument(call, 4, "level")
        if isinstance(level, ast.Constant) and isinstance(level.value, int):
            name = "." * level.value + name
        target = resolve_name(name, anchor)
        yield call.lineno, target
        members = _argument(call, 3, "fromlist")
        if isinstance(members, (ast.List, ast.Tuple)):
            for member in members.elts:
                if isinstance(member, ast.Constant) and isinstance(member.value, str):
                    yield call.lineno, f"{target}.{member.value}"


def _argument(call, position, keyword):
    if len(call.args) > position:
        return call.args[position]
    return next((arg.value for arg in call.keywords if arg.arg == keyword), None)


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
    ("operators.barra.kernel", "importlib.import_module('.ridge', 'quant_engine.models')"),
    ("lifecycle.training", "importlib.import_module(name='quant_engine.cli')"),
    ("models.ridge.lab", "from importlib import import_module as load; load('quant_engine.operators.barra')"),
    ("models.ridge.lab", "import importlib as il; il.import_module(package='quant_engine.operators', name='.barra')"),
    ("access.context", "from importlib import import_module as load; load('.lab', package='quant_engine.models.ridge')"),
    ("lifecycle.training", "__import__('cli', globals(), level=2)"),
    ("access.context", "import builtins as b; b.__import__(name='quant_engine', fromlist=['cli'])"),
])
def test_guard_rejects_reverse_and_sibling_imports(source, code):
    assert list(_violations(source, code))


@pytest.mark.parametrize("code, target", [
    ("importlib.import_module('.training', 'quant_engine.lifecycle')", "quant_engine.lifecycle.training"),
    ("import importlib as il; il.import_module(name='.kernel', package=__package__)", "quant_engine.models.ridge.kernel"),
    ("from importlib import import_module as load; load(name='quant_engine.api')", "quant_engine.api"),
])
def test_guard_resolves_allowed_literal_imports(code, target):
    source = "models.ridge.lab"
    assert (1, target) in list(_imports(source, code))
    assert not list(_violations(source, code))


def test_guard_requires_explicit_layer_for_new_roots():
    with pytest.raises(AssertionError, match="Assign unknown"):
        list(_violations("unknown", ""))
