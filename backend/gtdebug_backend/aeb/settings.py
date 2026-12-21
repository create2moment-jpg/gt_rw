"""Setting declarations of the AEB class groups (named in settings/registry.py DECLARING_MODULES) and the one place that applies them.
The AEB core (params, model, ...) stays free of the registry: it only holds the default constants; this module is read by the
backend callers (ext/aeb.py) and the CLIs (tools/aeb). The capture's recording trigger loads the core by path and uses the profile file.

The three groups are substrings of the lower-cased manifest class name (``params.class_kind``). Other
features keep their own class lists (they match differently, e.g. by exact name).

Precedence for a profile: a setting at its default leaves the profile as it is (a profile may list its own names); a setting
changed by the user replaces that group in every profile, and the profile key (key8) changes with it, so cached reports of the
old names are never reused.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from .params import DEFAULT_CYCLIST_NAMES, DEFAULT_PEDESTRIAN_NAMES, DEFAULT_VEHICLE_NAMES, Params

# setting key -> RelevanceCfg field
FIELDS = {"aeb.vehicle_classes": "vehicle_names", "aeb.pedestrian_classes": "pedestrian_names", "aeb.cyclist_classes": "cyclist_names"}


def check_names(value: Any) -> str | None:
    """Error text unless ``value`` is a non-empty list of non-blank strings."""
    if not isinstance(value, (list, tuple)) or not value:
        return "give at least one class name"
    if any(not isinstance(x, str) or not x.strip() for x in value):
        return "class names must be non-empty text"
    return None


_DEFAULTS = {"aeb.vehicle_classes": DEFAULT_VEHICLE_NAMES, "aeb.pedestrian_classes": DEFAULT_PEDESTRIAN_NAMES,
             "aeb.cyclist_classes": DEFAULT_CYCLIST_NAMES}
OWNER = "backend/gtdebug_backend/aeb (AEB surrogate simulator, relevance filter)"


def _s(key: str, label: str, what: str) -> dict:
    return {"key": key, "type": "list", "default": list(_DEFAULTS[key]), "label": label, "items": "str", "group": "advanced",
            "owner": OWNER, "validate": lambda v, _get=None: check_names(v),
            "description": f"Class names the AEB simulator treats as {what} (AEB tab and AEB reports; the capture's AEB "
                           "recording trigger uses the profile file). Matched as a substring of the lower-cased class name; at "
                           "least one name. Changing it changes the AEB profile key, so reports are recomputed."}


SETTINGS: list[dict] = [
    _s("aeb.vehicle_classes", "AEB: vehicle classes", "vehicles"),
    _s("aeb.pedestrian_classes", "AEB: pedestrian classes", "pedestrians"),
    _s("aeb.cyclist_classes", "AEB: cyclist classes", "cyclists"),
]


def _names(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if check_names(value) is not None:
        return default                    # an invalid stored value never reaches the simulator
    return tuple(dict.fromkeys(x.strip().lower() for x in value))


def describe_overrides(before: Params, after: Params) -> str:
    """The class groups that differ, for a CLI notice: ``aeb.vehicle_classes=car, truck; ...``."""
    return "; ".join(f"{key}={', '.join(getattr(after.relevance, fld))}" for key, fld in FIELDS.items()
                     if getattr(after.relevance, fld) != getattr(before.relevance, fld))


def apply_settings(params: Params, get: Callable[..., Any] | None = None) -> Params:
    """``params`` with the relevance class groups the user changed (read now, not at import). ``get(key, default)`` defaults to
    the settings registry; without it (or when it is unavailable) the profile is returned unchanged."""
    if get is None:
        try:
            from ..settings.registry import get
        except ImportError:
            return params
    changes: dict[str, Any] = {}
    for key, fld in FIELDS.items():
        default = _DEFAULTS[key]
        val = _names(get(key, list(default)), default)
        if val != default:
            changes[fld] = val
    return dataclasses.replace(params, relevance=dataclasses.replace(params.relevance, **changes)) if changes else params
