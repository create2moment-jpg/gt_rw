"""The CLI contract (DR-17): a JSON Schema file for the envelope and for the result of every command, and a tiny
validator for the subset of JSON Schema they use (type, required, properties, additionalProperties, items, enum,
minimum, const). Hosts can use the same files in their own contract tests."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

_TYPES: dict[str, Any] = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
}


def schema(name: str) -> dict[str, Any]:
    """The schema of ``envelope`` or of the result of one command (``build``, ``list``, ...)."""
    text = resources.files("sensor_state.contract").joinpath("schemas", f"{name}.schema.json").read_text(encoding="utf-8")
    return json.loads(text)


def _is(value: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, _TYPES[kind])


def check(value: Any, sch: dict[str, Any], path: str = "$") -> list[str]:
    """The problems of ``value`` against ``sch``; an empty list means it fits."""
    errors: list[str] = []
    kinds = sch.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_is(value, k) for k in kinds):
            return [f"{path}: expected {'/'.join(kinds)}, got {type(value).__name__}"]
    if "const" in sch and value != sch["const"]:
        errors.append(f"{path}: expected {sch['const']!r}")
    if "enum" in sch and value not in sch["enum"]:
        errors.append(f"{path}: {value!r} is not one of {sch['enum']}")
    if "minimum" in sch and isinstance(value, int | float) and value < sch["minimum"]:
        errors.append(f"{path}: {value} is below {sch['minimum']}")
    if isinstance(value, dict):
        for key in sch.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing '{key}'")
        props = sch.get("properties", {})
        for key, item in value.items():
            if key in props:
                errors += check(item, props[key], f"{path}.{key}")
            elif sch.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected '{key}'")
            elif isinstance(sch.get("additionalProperties"), dict):
                errors += check(item, sch["additionalProperties"], f"{path}.{key}")
    if isinstance(value, list) and "items" in sch:
        for i, item in enumerate(value):
            errors += check(item, sch["items"], f"{path}[{i}]")
    return errors
