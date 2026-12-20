"""Enforce the dependency directions in docs/ARCHITECTURE_LAYERS.md."""
import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


ENGINE = Path(__file__).resolve().parents[1] / "quant_engine"
BACKBONE = {
    "__init__", "access", "alignment", "api", "catalog", "owned", "planner",
    "profiling", "projection", "records", "runtime", "segmented", "storage", "temporal", "utils",
}
ASSEMBLY = {
    "__main__", "acceptance", "ams", "benchmark", "book", "chain", "cli", "config",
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


LOADERS = {"importlib": ("import_module", "__import__"), "builtins": ("__import__",)}


def _imports(source, code):
    package = f"quant_engine.{source}".rpartition(".")[0]
    loaders = {f"{module}.{fn}": fn for module, names in LOADERS.items() for fn in names}
    loaders.update({"import_module": "import_module", "__import__": "__import__"})
    calls = []
    for node in ast.walk(ast.parse(code, filename=source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for fn in LOADERS.get(alias.name, ()):
                    loaders[f"{alias.asname or alias.name}.{fn}"] = fn
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                if alias.name in LOADERS.get(base, ()):
                    loaders[alias.asname or alias.name] = alias.name
                yield node.lineno, f"{base}.{alias.name}"
        elif isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            calls.append(node)

    for call in calls:
        loader = loaders.get(ast.unparse(call.func))
        if loader:
            for target in _literal_imports(call, loader, package):
                yield call.lineno, target


def _mapping(node):
    if isinstance(node, ast.Dict):
        return {key.value: value for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant)}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {kw.arg: kw.value for kw in node.keywords}
    return {}


def _arguments(call, loader):
    fields = ("name", "package") if loader == "import_module" else ("name", "globals", "locals", "fromlist", "level")
    args = []
    for arg in call.args:
        if isinstance(arg, ast.Starred) and isinstance(arg.value, (ast.List, ast.Tuple)):
            args.extend(arg.value.elts)
        else:
            args.append(arg)
    bound = dict(zip(fields, args))
    for kw in call.keywords:
        if kw.arg is None:
            bound.update(_mapping(kw.value))
        else:
            bound[kw.arg] = kw.value
    return bound


def _globals_package(node, package):
    namespace = _mapping(node)
    anchor = namespace.get("__package__")
    if isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
        return anchor.value
    name = namespace.get("__name__")
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value if "__path__" in namespace else name.value.rpartition(".")[0]
    return package


def _literal_imports(call, loader, package):
    args = _arguments(call, loader)
    name = args.get("name")
    if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
        return
    if loader == "import_module":
        base = args.get("package")
        anchor = base.value if isinstance(base, ast.Constant) and isinstance(base.value, str) else package
        yield resolve_name(name.value, anchor)
        return

    level = args.get("level")
    depth = level.value if isinstance(level, ast.Constant) and isinstance(level.value, int) else 0
    target = resolve_name("." * depth + name.value, _globals_package(args.get("globals"), package))
    yield target
    members = args.get("fromlist")
    if isinstance(members, (ast.List, ast.Tuple, ast.Set)):
        for member in members.elts:
            if isinstance(member, ast.Constant) and isinstance(member.value, str):
                yield f"{target}.{member.value}"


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
    ("operators.barra.kernel", "importlib.__import__('quant_engine.models.ridge', fromlist=['__name__'])"),
    ("lifecycle.training", "from importlib import __import__ as load; load('quant_engine.cli')"),
    ("operators.barra.kernel", "__import__('ridge', {'__package__': 'quant_engine.models'}, level=1)"),
    ("operators.barra.kernel", "import importlib as il; il.__import__('ridge', "
                               "globals={'__package__': 'quant_engine.models'}, level=1)"),
    ("lifecycle.training", "from builtins import __import__ as load; "
                           "load('cli', {'__name__': 'quant_engine.other'}, None, (), 1)"),
    ("operators.barra.kernel", "__import__('', {'__name__': 'quant_engine.models', '__path__': []}, "
                               "fromlist=('ridge',), level=1)"),
    ("operators.barra.kernel", "importlib.__import__(**{'name': 'quant_engine.models.ridge'})"),
    ("lifecycle.training", "__import__(*('cli', {'__package__': 'quant_engine'}), level=1)"),
])
def test_guard_rejects_reverse_and_sibling_imports(source, code):
    assert list(_violations(source, code))


@pytest.mark.parametrize("code, target", [
    ("importlib.import_module('.training', 'quant_engine.lifecycle')", "quant_engine.lifecycle.training"),
    ("import importlib as il; il.import_module(name='.kernel', package=__package__)", "quant_engine.models.ridge.kernel"),
    ("from importlib import import_module as load; load(name='quant_engine.api')", "quant_engine.api"),
    ("importlib.__import__('training', {'__package__': 'quant_engine.lifecycle'}, level=1)",
     "quant_engine.lifecycle.training"),
    ("from importlib import __import__ as load; load(name='kernel', globals=globals(), level=1)",
     "quant_engine.models.ridge.kernel"),
    ("__import__('api', globals={'__name__': 'quant_engine.models', '__package__': 'quant_engine'}, level=1)",
     "quant_engine.api"),
])
def test_guard_resolves_allowed_literal_imports(code, target):
    source = "models.ridge.lab"
    assert (1, target) in list(_imports(source, code))
    assert not list(_violations(source, code))


def test_guard_requires_explicit_layer_for_new_roots():
    with pytest.raises(AssertionError, match="Assign unknown"):
        list(_violations("unknown", ""))
