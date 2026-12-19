"""Shared YAML validation, repository paths and lab settings."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
READ_MODES = ("shared_day", "shared_rings", "independent")


class ConfigError(ValueError):
    """Invalid config; the message names the file and the dotted field."""


def take(raw: dict, keys: tuple[str, ...], where: str, src: str, optional: tuple[str, ...] = ()) -> dict:
    """The mapping, refused on unknown or missing fields (optional ones may be absent)."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: '{where or '<root>'}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(keys) - set(optional), key=str)
    missing = [k for k in keys if k not in raw]
    if unknown:
        raise ConfigError(f"{src}: unknown field(s) {', '.join(f'{where}{k}' for k in unknown)}")
    if missing:
        raise ConfigError(f"{src}: missing field(s) {', '.join(f'{where}{k}' for k in missing)}")
    return raw


def typed(value, kind, name: str, src: str, *, choices=None, low=None):
    ok = isinstance(value, kind) and not (kind is int and isinstance(value, bool))
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value, ok = float(value), True
    if not ok:
        raise ConfigError(f"{src}: '{name}' must be {kind.__name__}, got {value!r}")
    if choices is not None and value not in choices:
        raise ConfigError(f"{src}: '{name}' must be one of {list(choices)}, got {value!r}")
    if low is not None and value < low:
        raise ConfigError(f"{src}: '{name}' must be >= {low}, got {value!r}")
    return value


def list_of(value, kind, name, src, **kw) -> tuple:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{src}: '{name}' must be a non-empty list, got {value!r}")
    return tuple(typed(v, kind, f"{name}[{i}]", src, **kw) for i, v in enumerate(value))


def path_of(value, name, src) -> Path:
    path = Path(typed(value, str, name, src))
    return path if path.is_absolute() else ROOT / path


def existing(value, name, src) -> Path:
    path = path_of(value, name, src)
    if not path.is_file():
        raise ConfigError(f"{src}: '{name}' file not found: {path}")
    return path


def read_yaml(path: str | Path) -> tuple[dict, str]:
    """(mapping, raw text) of one YAML file; the text is copied into run manifests."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    text = path.read_text()
    return parse_yaml(text, str(path)), text


def parse_yaml(text: str, src: str) -> dict:
    """Validate YAML from a config file or a run manifest's embedded config text."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{src}: not valid YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: top level must be a mapping")
    return raw


def lab() -> dict:
    return json.loads((ROOT / "configs" / "lab.json").read_text())
