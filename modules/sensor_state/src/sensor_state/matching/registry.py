"""Matchers are found like readers: built in, or from a plug-in that is named (entry point group
``sensor_state.matchers``, or a module with ``MATCHER`` / ``MATCHERS``). Nothing runs just because it is installed."""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from collections.abc import Iterable

from sensor_state.core.errors import UsageError
from sensor_state.core.versions import PLUGIN_API
from sensor_state.matching.greedy_center_bev import MATCHER as _GREEDY
from sensor_state.matching.port import Matcher

_EXTRA: dict[str, Matcher] = {}
_FAILED: dict[str, str] = {}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")
GROUP = "sensor_state.matchers"


def register(matcher: Matcher) -> None:
    """Add a matcher for this process (plug-ins, tests, notebooks)."""
    _EXTRA[matcher.name] = matcher


def unregister(name: str) -> None:
    _EXTRA.pop(name, None)


def available() -> dict[str, Matcher]:
    return {_GREEDY.name: _GREEDY, **_EXTRA}


def get(name: str) -> Matcher:
    found = available()
    if name not in found:
        hint = "; plug-in matchers need --plugin NAME" + "".join(f" (plug-in '{n}' failed: {why})" for n, why in _FAILED.items())
        raise UsageError(f"unknown matcher '{name}'; available: {', '.join(sorted(found))}{hint}")
    return found[name]


def _declared(module: object) -> list[Matcher]:
    one = getattr(module, "MATCHER", None)
    many = getattr(module, "MATCHERS", None) or ()
    return [m for m in [one, *many] if m is not None and hasattr(m, "match") and hasattr(m, "name")]


def load(names: Iterable[str]) -> None:
    """Switch on the matchers of the named plug-ins. A plug-in that fails is recorded and does not stop the others."""
    for name in dict.fromkeys(names):
        if not _NAME.match(name):
            _FAILED[name] = "not a module or entry-point name"
            continue
        try:
            eps = [ep for ep in importlib.metadata.entry_points(group=GROUP) if ep.name == name]
            objects = [ep.load() for ep in eps]
            module = importlib.import_module(name) if not objects else None
            for obj in objects:
                found = _declared(obj) or ([obj] if hasattr(obj, "match") and hasattr(obj, "name") else [])
                for m in found:
                    register(m)
            if module is not None:
                declared = getattr(module, "PLUGIN_API", None)
                if (not isinstance(declared, tuple | list) or len(declared) != 2
                        or not declared[0] <= PLUGIN_API <= declared[1]):
                    raise UsageError(f"plug-in '{name}' does not declare PLUGIN_API = (low, high) that includes {PLUGIN_API}")
                for m in _declared(module):
                    register(m)
        except Exception as exc:  # isolated: reported by get() and doctor
            _FAILED[name] = f"{type(exc).__name__}: {exc}"
        else:
            _FAILED.pop(name, None)


def failures() -> dict[str, str]:
    return dict(_FAILED)
