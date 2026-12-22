"""Order of the fact groups, cache keys and the set of groups that must be computed again."""

from __future__ import annotations

import dataclasses
import difflib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.core import keys
from sensor_state.core.errors import PlanError
from sensor_state.core.levels import get_level
from sensor_state.core.spec import SCOPES, FactSpec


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


def check_specs(specs: Mapping[str, FactSpec], plugin_api: int) -> None:
    """The contract of every spec (DR-05, DR-07, DR-16): known level, key column, built scope, plug-in API range."""
    spines = {s.level: s.name for s in specs.values() if s.spine}
    for spec in specs.values():
        if spec.scope not in SCOPES:
            raise PlanError(f"fact group '{spec.name}': unknown scope '{spec.scope}'; choose one of {', '.join(SCOPES)}")
        if spec.scope != "recording":
            raise PlanError(f"fact group '{spec.name}' has scope '{spec.scope}', which is declared but not built yet "
                            "(only 'recording' works in this version)")
        try:
            level = get_level(spec.level)
        except ValueError as exc:
            raise PlanError(f"fact group '{spec.name}': {exc}") from exc
        names = [c.name for c in spec.columns]
        if spec.key_column not in names:
            raise PlanError(f"fact group '{spec.name}' has no column for its key '{spec.key_column}'")
        if not spec.spine and spec.key_column != level.key and level.key in names:
            raise PlanError(f"fact group '{spec.name}': key '{spec.key_column}' is not the key of level '{level.name}'")
        if not spec.spine and spec.level in spines and spines[spec.level] not in spec.needs:
            raise PlanError(f"fact group '{spec.name}' is on level '{spec.level}': list '{spines[spec.level]}' in needs")
        if level.within:  # several rows per row of the parent level: the key is the parent's
            lost = [c for c in level.row_key if c not in names]
            if lost:
                raise PlanError(f"fact group '{spec.name}' is on level '{level.name}': it has no column {', '.join(lost)}")
            if level.parent in spines and spines[level.parent] not in spec.needs:
                raise PlanError(f"fact group '{spec.name}' is on level '{level.name}': list '{spines[level.parent]}' in needs")
        low, high = spec.plugin_api
        if not low <= plugin_api <= high:
            raise PlanError(f"fact group '{spec.name}' supports plug-in API {low}..{high}, this program has {plugin_api}")


def check_params(ordered: Sequence[FactSpec], params: Mapping[str, Any]) -> None:
    """Refuse a build in which groups that belong together would use different values (``FactSpec.same_params``). Only groups of
    this build are compared."""
    here = {s.name for s in ordered}
    for spec in ordered:
        for other, names in spec.same_params.items():
            for n in names if other in here else ():
                mine, theirs = getattr(params[spec.name], n), getattr(params[other], n)
                if mine != theirs:
                    raise PlanError(f"facts.{other}.{n} is {theirs!r} but facts.{spec.name}.{n} is {mine!r}: they must be equal, "
                                    "otherwise the values per sensor do not fit the totals. Set both to the same value")


def fingerprints(ordered: Sequence[FactSpec], params: Mapping[str, Any], base: Mapping[str, Any], recording_key: str,
                 recording_fingerprint: str) -> dict[str, str]:
    """Name of the object of each group for one recording: group, version, settings, the objects it needs, the
    reader and its settings, and the content of the recording (DR-01). A change in one of them changes only this
    group and the groups that need it, only for this recording."""
    out: dict[str, str] = {}
    for spec in ordered:
        doc = {
            "group": spec.name,
            "version": spec.version,
            "params": dataclasses.asdict(params[spec.name]),
            "needs": {n: out[n] for n in spec.needs},
            "base": base,
            "recording": recording_key,
            "content": recording_fingerprint,
        }
        out[spec.name] = keys.fingerprint(json.dumps(doc, sort_keys=True, default=str))
    return out


def reasons(ordered: Sequence[FactSpec], params: Mapping[str, Any], previous: Mapping[str, Mapping[str, Any]],
            todo: Mapping[str, int]) -> dict[str, str]:
    """Why a group has recordings to compute: no earlier result, other version or settings, or just new/changed
    recordings. ``previous``: the groups of the newest dataset version; ``todo``: recordings to compute per group."""
    out: dict[str, str] = {}
    for spec in ordered:
        if not todo.get(spec.name):
            continue
        entry = previous.get(spec.name)
        if entry is None:
            out[spec.name] = "not in the store yet"
        elif entry.get("version") != spec.version:
            out[spec.name] = f"group version changed ({entry.get('version')} -> {spec.version})"
        else:
            now = dataclasses.asdict(params[spec.name])
            changed = [k for k, v in now.items() if (entry.get("params") or {}).get(k) != v]
            if changed:
                out[spec.name] = "parameters changed: " + ", ".join(changed)
            elif any(n in out for n in spec.needs):
                out[spec.name] = "needs " + ", ".join(n for n in spec.needs if n in out) + ", which is computed again"
            else:
                out[spec.name] = "new or changed recordings, or reader or link settings"
    return out
