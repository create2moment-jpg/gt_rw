"""Which run uses which set (SENSOR_SETS.md, section 2). Order: assigned (latest catalog entry wins, DR-02), then the config
name of the model, then ``all`` with a note. Asking only reads; ``assign`` appends one small catalog entry and changes neither
the run nor its id (DR-08)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from sensor_state.core.errors import UsageError
from sensor_state.sets.files import LoadedSet, check_same_set, load_set, put_set_file, read_set_file
from sensor_state.sets.model import SensorSet, SetError
from sensor_state.store.location import Location
from sensor_state.store.manifest import append_catalog, catalog_entries, check_layout, read_json

ASSIGN_KIND = "setassign"  # catalog entries of this kind are ignored by everything that asks for another kind
DEFAULT_SET = "all"
# The only place that maps a model's config name to a set: (text in the config name, set). Lower case; a config name that
# matches two different sets is not guessed.
CONFIG_NAME_TABLE: tuple[tuple[str, str], ...] = (("1v5r", "1v5r"), ("ground_truth", "gt_offline"))

Source = Literal["assigned", "config_name", "default"]


@dataclass(frozen=True)
class Resolved:
    """The set of a run and where it came from. ``notes`` are shown with the answer, never dropped."""

    run_id: str
    set: SensorSet
    set_origin: str  # packaged | store
    source: Source
    config_name: str | None
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "set": self.set.name, "fingerprint": self.set.fingerprint, "set_origin": self.set_origin,
                "source": self.source, "config_name": self.config_name, "notes": list(self.notes), "values": self.set.as_dict()}


def find_run(loc: Location, ref: str | None) -> tuple[str, dict[str, Any]]:
    """(run id, run catalog entry) for an id, the start of an id, a run name, or the newest run when ``ref`` is None."""
    if not check_layout(loc):
        raise UsageError("this store has no finished unit yet")
    runs = catalog_entries(loc, "run")
    if not runs:
        raise UsageError("there is no run in this store: use add-run first")
    if ref is None:
        return runs[-1]["id"], runs[-1]
    hits = [e for e in runs if e["id"] == ref] or [e for e in runs if e["id"].startswith(ref)] \
        or [e for e in runs if e.get("run_name") == ref]
    if not hits:
        raise UsageError(f"there is no run '{ref}' in this store")
    if len({e["id"] for e in hits}) > 1:
        raise UsageError(f"'{ref}' names {len(hits)} runs ({', '.join(e['id'][:8] for e in hits)}); give more of the id")
    return hits[-1]["id"], hits[-1]


def latest_assignment(loc: Location, run_id: str) -> dict[str, Any] | None:
    mine = [e for e in catalog_entries(loc, ASSIGN_KIND) if e.get("run_id") == run_id]
    return mine[-1] if mine else None  # the catalog is listed oldest first


def assignment_of(loc: Location, run_id: str) -> tuple[str, dict[str, Any]] | None:
    """(run id, entry) of the assignment that holds for a run: its own, else the one of the nearest run it was appended from
    (``add-run --append`` gives a longer run a new id; it is the same model)."""
    level, seen = [run_id], set()
    while level:
        for r in level:
            hit = latest_assignment(loc, r)
            if hit is not None:
                return r, hit
        seen.update(level)
        before = [x for r in level for x in (_run_manifest(loc, r).get("appended_from") or []) if isinstance(x, str)]
        level = [x for x in dict.fromkeys(before) if x not in seen]
    return None


def _run_manifest(loc: Location, run_id: str) -> dict[str, Any]:
    """The manifest of a run; empty when an earlier run is not in this store any more."""
    rel = f"runs/{run_id}/manifest.json"
    return read_json(loc, rel) if loc.is_file(loc.path(rel)) else {}


def assignments(loc: Location) -> dict[str, dict[str, Any]]:
    """The latest assignment per run id."""
    return {e["run_id"]: e for e in catalog_entries(loc, ASSIGN_KIND) if isinstance(e.get("run_id"), str)}


def _by_config(config_name: str | None) -> tuple[str | None, str]:
    """(set name or None, note)."""
    if not config_name:
        return None, "the run has no config name"
    low = config_name.lower()
    hits = sorted({s for part, s in CONFIG_NAME_TABLE if part in low})
    if len(hits) == 1:
        return hits[0], ""
    if hits:
        return None, f"config name '{config_name}' fits more than one set ({', '.join(hits)})"
    return None, f"config name '{config_name}' is in no rule"


def resolve(loc: Location, run: str | None = None) -> Resolved:
    """The set of a run. Reads only. A set that was assigned and cannot be loaded now is an error, never replaced silently."""
    run_id, _ = find_run(loc, run)
    manifest = read_json(loc, f"runs/{run_id}/manifest.json")
    raw = manifest.get("config_name")
    config_name = raw if isinstance(raw, str) and raw else None
    found = assignment_of(loc, run_id)
    if found is not None:
        source_run, given = found
        loaded = load_set(str(given.get("set")), loc)
        notes = [] if source_run == run_id else [f"taken over from run {source_run[:8]}, which this run continues"]
        if given.get("set_fingerprint") != loaded.set.fingerprint:
            notes.append(f"set '{loaded.set.name}' has other values than when it was assigned; its present values are used")
        return Resolved(run_id, loaded.set, loaded.origin, "assigned", config_name, tuple(notes))
    name, why = _by_config(config_name)
    if name is not None:
        loaded = load_set(name, loc)
        return Resolved(run_id, loaded.set, loaded.origin, "config_name", config_name)
    loaded = load_set(DEFAULT_SET, loc)
    return Resolved(run_id, loaded.set, loaded.origin, "default", config_name,
                    (f"{why}: set '{DEFAULT_SET}' is used; assign a set with `sets assign` to change it",))


def assign(loc: Location, run: str, set_name: str) -> dict[str, Any]:
    """Append the catalog entry "run R uses set S". Latest wins. The run's manifest and id stay as they are."""
    run_id, _ = find_run(loc, run)
    loaded: LoadedSet = load_set(set_name, loc)
    return append_catalog(loc, ASSIGN_KIND, run_id, {"run_id": run_id, "set": loaded.set.name, "set_fingerprint": loaded.set.fingerprint,
                                                     "set_origin": loaded.origin})


def take_assignment(src: Location, dst: Location, run_id: str) -> Callable[[], bool]:
    """Give ``dst`` the set that is assigned to the run in ``src`` (also one taken over from an earlier run), with the file of the store's own
    set. Now it is only checked: a set that cannot be read, or another set of the same name in ``dst``, is refused. The returned function writes, and
    says whether it wrote. An assignment that ``dst`` has already stays."""
    found = assignment_of(src, run_id)
    if found is None or latest_assignment(dst, run_id) is not None:
        return lambda: False
    given = {k: found[1].get(k) for k in ("set", "set_fingerprint", "set_origin")}
    name = str(found[1].get("set"))
    data = read_set_file(src, name) if load_set(name, src).origin == "store" else None
    if data is not None:
        check_same_set(dst, name, data, run_id)

    def put() -> bool:
        if data is not None:
            put_set_file(dst, name, data)
        append_catalog(dst, ASSIGN_KIND, run_id, {"run_id": run_id, **given})
        return True

    return put


def assigned_set(loc: Location, run_id: str) -> dict[str, Any] | None:
    """The assigned set that this store really uses for the run; None: none was assigned."""
    found = assignment_of(loc, run_id)
    if found is None:
        return None
    name = str(found[1].get("set"))
    try:
        loaded = load_set(name, loc)
    except SetError as exc:
        return {"set": name, "fingerprint": None, "origin": None, "problem": str(exc)}
    return {"set": name, "fingerprint": loaded.set.fingerprint, "origin": loaded.origin}
