"""Layered configuration: code defaults < default.toml < profile < user file < ``--set`` values.

Sections: ``build``, ``link``, ``profile``, ``facts.<group>``, ``reader.<name>``. The app tells the loader which
fact groups and readers exist and the dataclass of each one's parameters; the loader checks every key and type and
names the layer, the key and the closest valid key in each error.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
import tomllib
import typing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from sensor_state.core.errors import UsageError
from sensor_state.core.spec import LinkConfig


class ConfigError(UsageError):
    code = "CONFIG"


@dataclass(frozen=True)
class BuildSection:
    reader: str = ""
    facts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProfileSection:
    description: str = ""


FIXED_SECTIONS: dict[str, type] = {"build": BuildSection, "link": LinkConfig, "profile": ProfileSection}


def packaged_profiles() -> list[str]:
    return sorted(p.name[:-5] for p in resources.files("sensor_state.config").joinpath("profiles").iterdir() if p.name.endswith(".toml"))


def _defaults(cls: type) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        out[f.name] = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
    return out


def _type_name(t: Any) -> str:
    return getattr(t, "__name__", str(t)).replace("typing.", "")


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Check a value against a type hint (int, float, bool, str, list[X]); ints are accepted as floats."""
    origin = typing.get_origin(hint)
    if origin is list:
        (inner,) = typing.get_args(hint)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        return [_coerce(v, inner, where) for v in value]
    if hint is bool:
        ok = isinstance(value, bool)
    elif hint is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif hint is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        value = float(value) if ok else value
    elif hint is str:
        ok = isinstance(value, str)
    else:
        raise ConfigError(f"{where}: unsupported parameter type {_type_name(hint)}")
    if not ok:
        raise ConfigError(f"{where}: expected {_type_name(hint)}, got {type(value).__name__} ({value!r})")
    return value


@dataclass(frozen=True)
class Effective:
    """All effective values and the layer each came from."""

    values: dict[str, dict[str, Any]]
    origins: dict[str, dict[str, str]]
    classes: Mapping[str, type]

    def section(self, name: str) -> Any:
        return self.classes[name](**self.values[name])

    def as_json(self) -> dict[str, Any]:
        return {"values": self.values, "origins": self.origins}

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.values, sort_keys=True).encode()).hexdigest()[:16]


def _closest(name: str, valid: Iterable[str]) -> str:
    hit = difflib.get_close_matches(name, list(valid), n=1, cutoff=0.5)
    return f" (closest: '{hit[0]}')" if hit else ""


def _flatten(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """TOML tables -> {section name: {key: value}}; `facts` and `reader` hold one table per name."""
    out: dict[str, dict[str, Any]] = {}
    for top, body in doc.items():
        if top in ("facts", "reader") and isinstance(body, Mapping):
            for name, table in body.items():
                out[f"{top}.{name}"] = dict(table) if isinstance(table, Mapping) else table
        else:
            out[top] = dict(body) if isinstance(body, Mapping) else body
    return out


def _apply(values: dict[str, dict[str, Any]], origins: dict[str, dict[str, str]], classes: Mapping[str, type],
           layer: Mapping[str, Mapping[str, Any]], origin: str, lenient: bool = False) -> None:
    """``lenient``: sections of fact groups or readers that are not installed are skipped (packaged defaults only)."""
    for section, table in layer.items():
        if lenient and section not in classes and section.split(".")[0] in ("facts", "reader"):
            continue
        if section not in classes:
            raise ConfigError(f"{origin}: unknown section '{section}'{_closest(section, classes)}")
        if not isinstance(table, Mapping):
            raise ConfigError(f"{origin}: '{section}' must be a table")
        hints = typing.get_type_hints(classes[section])
        for key, value in table.items():
            if key not in hints:
                valid = [f"{section}.{k}" for k in hints]
                raise ConfigError(f"{origin}: unknown key '{section}.{key}'{_closest(f'{section}.{key}', valid)}")
            values[section][key] = _coerce(value, hints[key], f"{origin}: '{section}.{key}'")
            origins[section][key] = origin


def _parse_set(text: str) -> tuple[str, str, Any]:
    lhs, sep, rhs = text.partition("=")
    if not sep or "." not in lhs:
        raise ConfigError(f"--set '{text}': use section.key=value, e.g. facts.object_radar.margin_m=0.3")
    section, key = lhs.strip().rsplit(".", 1)
    try:
        value = tomllib.loads(f"v = {rhs.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = rhs.strip()  # a bare word is a string
    return section, key, value


def load(
    params: Mapping[str, type],
    *,
    profile: str | None = None,
    user_file: str | Path | None = None,
    sets: Sequence[str] = (),
) -> Effective:
    """``params``: section name (``facts.<group>``, ``reader.<name>``) -> dataclass of its parameters."""
    classes: dict[str, type] = {**FIXED_SECTIONS, **params}
    values = {s: _defaults(c) for s, c in classes.items()}
    origins = {s: dict.fromkeys(values[s], "code default") for s in classes}
    pkg = resources.files("sensor_state.config")
    layers: list[tuple[str, str]] = [("default.toml", pkg.joinpath("default.toml").read_text(encoding="utf-8"))]
    if profile:
        path = pkg.joinpath("profiles", f"{profile}.toml")
        if not path.is_file():
            raise ConfigError(f"unknown profile '{profile}'{_closest(profile, packaged_profiles())}; "
                              f"available: {', '.join(packaged_profiles())}")
        layers.append((f"profile:{profile}", path.read_text(encoding="utf-8")))
    if user_file:
        p = Path(user_file)
        if not p.is_file():
            raise ConfigError(f"config file '{p.name}' does not exist")
        layers.append((f"file:{p.name}", p.read_text(encoding="utf-8")))
    for origin, text in layers:
        try:
            doc = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{origin}: not valid TOML ({exc})") from exc
        _apply(values, origins, classes, _flatten(doc), origin, lenient=origin == "default.toml")
    cli_layer: dict[str, dict[str, Any]] = {}
    for text in sets:
        section, key, value = _parse_set(text)
        cli_layer.setdefault(section, {})[key] = value
    _apply(values, origins, classes, cli_layer, "command line")
    return Effective(values, origins, classes)
