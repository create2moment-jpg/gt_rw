"""Order of the fact groups, cache keys and the set of groups that must be computed again."""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from sensor_state.core.errors import PlanError
from sensor_state.core.spec import FactSpec


def _closest(name: str, names: Sequence[str]) -> str:
    hit = difflib.get_close_matches(name, list(names), n=1)
    return f" (closest: '{hit[0]}')" if hit else ""


def order(specs: Mapping[str, FactSpec], selected: Sequence[str]) -> list[FactSpec]:
    """Selected groups plus everything they need, each after the groups it needs. Stable for equal input."""
    for name in selected:
        if name not in specs:
            raise PlanError(f"unknown fact group '{name}'{_closest(name, list(specs))}")
    done: dict[str, FactSpec] = {}
    visiting: list[str] = []

    def visit(name: str) -> None:
        if name in done:
            return
        if name in visiting:
            cycle = " -> ".join([*visiting[visiting.index(name) :], name])
            raise PlanError(f"fact groups need each other in a circle: {cycle}")
        visiting.append(name)
        spec = specs[name]
        for need in spec.needs:
            if need not in specs:
                raise PlanError(f"fact group '{name}' needs '{need}', which does not exist{_closest(need, list(specs))}")
            visit(need)
        visiting.pop()
        done[name] = spec

    for name in selected:
        visit(name)
    return list(done.values())


def cache_keys(ordered: Sequence[FactSpec], params: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, str]:
    """Key per group: group version + parameters + the keys of the groups it needs + ``base`` (reader, dataset)."""
    keys: dict[str, str] = {}
    for spec in ordered:
        doc = {
            "group": spec.name,
            "version": spec.version,
            "params": dataclasses.asdict(params[spec.name]),
            "needs": {n: keys[n] for n in spec.needs},
            "base": base,
        }
        keys[spec.name] = hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return keys


def dirty_groups(
    ordered: Sequence[FactSpec],
    keys: Mapping[str, str],
    previous: Mapping[str, Mapping[str, Any]] | None,
    file_ok: Callable[[str, Mapping[str, Any]], bool],
    params: Mapping[str, Any] | None = None,
    base: Mapping[str, Any] | None = None,
    previous_base: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Groups to compute, each with the reason: no earlier result, other version, parameters or dataset, incomplete,
    damaged file, or a needed group is computed again."""
    dirty: dict[str, str] = {}
    for spec in ordered:
        entry = (previous or {}).get(spec.name)
        reason: str | None = None
        if entry is None:
            reason = "not in the store yet"
        elif entry.get("group_version") != spec.version:
            reason = f"group version changed ({entry.get('group_version')} -> {spec.version})"
        elif not entry.get("complete", False):
            reason = "an earlier build did not finish this group for every recording"
        elif entry.get("cache_key") == keys[spec.name] and any(n in dirty for n in spec.needs):
            reason = "needs " + ", ".join(n for n in spec.needs if n in dirty) + ", which is computed again"
        elif entry.get("cache_key") != keys[spec.name]:
            changed = [k for k, v in dataclasses.asdict(params[spec.name]).items() if (entry.get("params") or {}).get(k) != v] \
                if params else []
            if changed:
                reason = "parameters changed: " + ", ".join(changed)
            elif previous_base is not None and base is not None and previous_base != base:
                reason = "dataset, reader or link settings changed"
            else:
                reason = "a needed group changed" if any(n in dirty for n in spec.needs) else "cache key differs"
        elif not file_ok(spec.name, entry):
            reason = "file is missing or damaged"
        if reason is not None:
            dirty[spec.name] = reason
    return dirty
