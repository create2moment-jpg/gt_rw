"""Versions of a sensor state store and what a version contains, discovered from its manifest. Stdlib only.

Layout read (the part of the store format the workbench relies on): ``store.json`` (``layout_version``), ``catalog/*.json``
(one finished dataset version each: ``id``, ``kind``, ``created_utc``, ``dataset_name``, ``manifest``) and the manifest
``datasets/<id>/manifest.json`` with ``files``: group -> {``level``, ``key``, ``columns`` {name: text|int|real|bool},
``recordings`` {recording_key: {``file``, ``rows``}}, ``complete``, ``failed_recordings``, ``not_computed_columns``,
``unknown_share``, optional ``units`` / ``meaning`` per column}. Groups and columns are never listed here: a store with more
or fewer of them is read the same way. Nothing is written.
"""
from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from . import linked as LK
from .safepath import inside, safe_rel

LAYOUT_MAJOR = "2"
MAX_JSON_BYTES = 128 * 2**20
ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
TYPES = {"text": "VARCHAR", "int": "BIGINT", "real": "DOUBLE", "bool": "BOOLEAN"}
# the column of a unit suffix in a name (``distance_m``, ``speed_m_s``): only a fallback for stores that give no units
_UNIT_SUFFIX = (("_m_s2", "m/s²"), ("_m_s", "m/s"), ("_deg_s", "°/s"), ("_dbsm", "dBsm"), ("_ms", "ms"), ("_ns", "ns"),
                ("_deg", "°"), ("_kmh", "km/h"), ("_m", "m"), ("_s", "s"))


@dataclass
class Column:
    name: str
    type: str                     # text | int | real | bool
    group: str
    level: str
    unit: str = ""
    meaning: str = ""
    unknown_share: float | None = None
    not_computed: bool = False
    reason_column: str | None = None    # a ``*_status`` column of the same group that says why a value is unknown

    def doc(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "group": self.group, "level": self.level, "unit": self.unit,
                "meaning": self.meaning, "unknown_share": self.unknown_share, "not_computed": self.not_computed,
                "reason_column": self.reason_column}


@dataclass
class Group:
    name: str
    level: str
    key: str
    columns: dict[str, str]
    files: dict[str, list[Path]] = field(default_factory=dict)     # recording_key (or "") -> files that exist
    rows: dict[str, int] = field(default_factory=dict)
    missing: int = 0
    complete: bool = True
    failed: list[str] = field(default_factory=list)
    spine: bool = False
    not_computed: set[str] = field(default_factory=set)
    unknown_share: dict[str, float] = field(default_factory=dict)
    info: dict[str, dict[str, str]] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)      # the settings the group was computed with (margins, ...)

    def all_files(self) -> list[Path]:
        return [p for ps in self.files.values() for p in ps]

    def total_rows(self) -> int:
        return sum(self.rows.values())


@dataclass
class Version:
    id: str
    root: Path
    manifest: dict[str, Any]
    groups: dict[str, Group]
    problems: list[str]

    @property
    def complete(self) -> bool:
        return nothing_left_out(self.manifest) and not any(g.missing for g in self.groups.values())


def nothing_left_out(manifest: dict[str, Any]) -> bool:
    """Whether a dataset version has every recording in every group. Only what was left out counts: the notes of the reader in ``problems`` (a label
    whose size was raised, ...) do not. The same rule as in ``sensor_state/store/describe.py``."""
    files = manifest.get("files")
    return (isinstance(files, dict) and bool(files) and not manifest.get("failed_recordings") and not manifest.get("skipped_recordings")
            and all(isinstance(e, dict) and e.get("complete", True) and not e.get("failed_recordings") for e in files.values()))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            raise BadRequest(f"{path.name} is too large to read ({path.stat().st_size} bytes)")
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise NotFound(f"{path.name} cannot be read: {e.strerror or e}") from e
    except ValueError as e:
        raise BadRequest(f"{path.name} is not valid JSON ({str(e)[:120]}); build the store again") from e
    if not isinstance(doc, dict):
        raise BadRequest(f"{path.name} is not a JSON object; build the store again")
    return doc


def check_layout(root: Path) -> None:
    """A store of another layout major version is refused with the fix. A store without ``store.json`` is tried anyway."""
    marker = root / "store.json"
    if marker.is_file():
        v = str(_read_json(marker).get("layout_version", ""))
        if v.split(".")[0] != LAYOUT_MAJOR:
            raise BadRequest(f"this store has layout version {v!r}, the workbench reads {LAYOUT_MAJOR}.x; "
                             "build it again with the current sensor_state command line")


def list_versions(root: Path) -> list[dict[str, Any]]:
    """Catalog entries of kind ``dataset``, newest last: ``{id, created_utc, dataset_name, label_set, manifest}``. A results folder has one: the
    version of the scene facts it works on."""
    pin = LK.pinned(root)
    if pin is not None:
        got = [e for e in list_versions(LK.facts_root(root)) if e["id"] == pin]
        if not got:
            raise BadRequest(f"The results folder {root.name} belongs to other scene facts (version {pin[:8]}) than the sensor state store folder of the settings "
                             "holds. Open it with 'Show results' of its run in Run Control, which sets both folders.", {"fix": "set sensor_state.store_folder"})
        return got
    folder = root / "catalog"
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.glob("*.json")):
        try:
            e = _read_json(p)
        except (BadRequest, NotFound):
            continue                      # one damaged entry hides only itself
        if e.get("kind") == "dataset" and isinstance(e.get("id"), str) and ID_RE.match(e["id"]):
            out.append({k: e.get(k) for k in ("id", "created_utc", "dataset_name", "label_set", "manifest")})
    out = list({e["id"]: e for e in out}.values())        # a version that was entered again counts once, with its newest entry (the files are in order of time)
    out.sort(key=lambda e: (str(e.get("created_utc") or ""), e["id"]))
    return out


def _unit_of(name: str) -> str:
    for suffix, unit in _UNIT_SUFFIX:
        if name.endswith(suffix):
            return unit
    return ""


def _info(entry: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Units and meanings a store may give per column: ``units`` {col: str}, ``meaning`` / ``descriptions`` {col: str}, or
    ``column_info`` {col: {unit, meaning}}. Anything else is ignored."""
    out: dict[str, dict[str, str]] = {}
    for field_name, key in (("units", "unit"), ("meaning", "meaning"), ("descriptions", "meaning")):
        d = entry.get(field_name)
        if isinstance(d, dict):
            for c, v in d.items():
                if isinstance(c, str) and isinstance(v, str):
                    out.setdefault(c, {})[key] = v[:400]
    ci = entry.get("column_info")
    if isinstance(ci, dict):
        for c, d in ci.items():
            if isinstance(c, str) and isinstance(d, dict):
                for key in ("unit", "meaning"):
                    if isinstance(d.get(key), str):
                        out.setdefault(c, {})[key] = d[key][:400]
    return out


def _params(entry: dict[str, Any]) -> dict[str, Any]:
    """The group's ``params`` (small scalars and short lists only: they are shown to the user)."""
    p = entry.get("params")
    if not isinstance(p, dict):
        return {}
    return {str(k)[:64]: v for k, v in list(p.items())[:32]
            if isinstance(v, int | float | str | bool) or (isinstance(v, list) and len(v) <= 8 and all(isinstance(x, int | float | str) for x in v))}


def _file_entries(entry: dict[str, Any]) -> list[tuple[str, str, int]]:
    """(recording_key or "", relative path, rows) of a group: ``recordings`` {key: {file, rows}}, or ``files`` / ``file`` of a
    compacted copy (a list of paths or of {file, rows, recording_key})."""
    out: list[tuple[str, str, int]] = []
    recs = entry.get("recordings")
    if isinstance(recs, dict):
        for rk, e in recs.items():
            if isinstance(e, dict) and "file" in e:
                out.append((str(rk), e["file"], int(e.get("rows") or 0)))
    for item in (entry.get("files") if isinstance(entry.get("files"), list) else []) + ([entry["file"]] if "file" in entry else []):
        if isinstance(item, str):
            out.append(("", item, int(entry.get("rows") or 0)))
        elif isinstance(item, dict) and "file" in item:
            out.append((str(item.get("recording_key") or ""), item["file"], int(item.get("rows") or 0)))
    return out


def _group(root: Path, name: str, entry: dict[str, Any], problems: list[str]) -> Group | None:
    cols = entry.get("columns")
    if not isinstance(cols, dict) or not cols:
        problems.append(f"group {name}: no columns in the manifest")
        return None
    columns = {str(c): (t if t in TYPES else "text") for c, t in cols.items() if isinstance(c, str)}
    g = Group(name=name, level=str(entry.get("level") or ""), key=str(entry.get("key") or ""), columns=columns,
              complete=bool(entry.get("complete", True)),
              failed=[str(x) for x in entry.get("failed_recordings") or []][:50], spine=bool(entry.get("spine")),
              not_computed={str(c) for c in entry.get("not_computed_columns") or []},
              unknown_share={str(c): float(v) for c, v in (entry.get("unknown_share") or {}).items()
                             if isinstance(v, int | float)}, info=_info(entry),
              params=_params(entry))
    for rk, rel, rows in _file_entries(entry):
        path = inside(root, rel)                      # a path that leaves the store refuses the whole store
        if not path.is_file():
            g.missing += 1
            continue
        g.files.setdefault(rk, []).append(path)
        g.rows[rk] = g.rows.get(rk, 0) + rows
    return g


def default_version(root: Path, entries: list[dict[str, Any]] | None = None) -> str | None:
    """The dataset version (scene facts) the tool uses when none is named: the newest complete one, else the newest; None without any."""
    entries = list_versions(root) if entries is None else entries
    if not entries:
        return None
    return next((e["id"] for e in reversed(entries) if _is_complete(root, e)), entries[-1]["id"])


def open_version(root: Path, version: str | None) -> Version:
    """The named dataset version, or the newest complete one (else the newest). ``NotFound`` / ``BadRequest`` carry a plain fix."""
    check_layout(root)
    entries = list_versions(root)
    if not entries:
        raise NotFound("the store folder holds no finished dataset version (no entry in catalog/); build one with the sensor_state "
                       "command line, or set the right folder in the settings")
    if version:
        if not ID_RE.match(version) or not any(e["id"] == version for e in entries):
            raise NotFound(f"the store has no dataset version {version!r}")
        chosen = version
    else:
        chosen = str(default_version(root, entries))
    entry = next(e for e in entries if e["id"] == chosen)
    rel = safe_rel(entry.get("manifest") or f"datasets/{chosen}/manifest.json")
    facts = LK.facts_root(root)
    manifest = _read_json(inside(facts, rel))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise BadRequest("the manifest of this dataset version lists no fact groups; build the store again")
    problems = [str(p)[:200] for p in manifest.get("problems") or []][:20]
    groups: dict[str, Group] = {}
    for name, e in files.items():
        if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) and isinstance(e, dict):
            g = _group(facts, name, e, problems)
            if g is not None:
                groups[name] = g
    for g in groups.values():
        if g.missing:
            problems.append(f"group {g.name}: {g.missing} file(s) listed in the manifest are not in the store folder")
    return Version(chosen, root, manifest, groups, problems)


def _is_complete(root: Path, entry: dict[str, Any]) -> bool:
    try:
        return nothing_left_out(_read_json(inside(LK.facts_root(root), safe_rel(entry.get("manifest") or f"datasets/{entry['id']}/manifest.json"))))
    except (BadRequest, NotFound):
        return False


def version_summary(root: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """One row of the version list: cheap, from the manifest only."""
    out = {"id": entry["id"], "created_utc": entry.get("created_utc"), "dataset_name": entry.get("dataset_name"),
           "label_set": entry.get("label_set"), "complete": False, "recordings": None, "objects": None, "groups": []}
    try:
        m = _read_json(inside(LK.facts_root(root), safe_rel(entry.get("manifest") or f"datasets/{entry['id']}/manifest.json")))
    except (BadRequest, NotFound) as e:
        out["problem"] = e.message
        return out
    files = m.get("files") if isinstance(m.get("files"), dict) else {}
    out["groups"] = sorted(files)
    out["complete"] = _is_complete(root, entry)
    rec = m.get("recordings")
    out["recordings"] = rec.get("n") if isinstance(rec, dict) else None
    obj = files.get("object")
    out["objects"] = obj.get("rows") if isinstance(obj, dict) else None
    return out


def columns_of(v: Version) -> list[Column]:
    """Every column a table of this version can show, base group first, then the groups joined to it, without repeats."""
    base = base_group(v)
    order = [base, *sorted((g for g in joined(v, base)), key=lambda g: (_LEVEL_ORDER.get(g.level, 9), g.name))]
    seen: set[str] = set()
    out: list[Column] = []
    for g in order:
        status = next((c for c in g.columns if c.endswith("_status") and c != g.key), None)
        for name, typ in g.columns.items():
            if name in seen:
                continue
            seen.add(name)
            info = g.info.get(name, {})
            out.append(Column(name, typ, g.name, g.level, info.get("unit") or _unit_of(name), info.get("meaning", ""),
                              g.unknown_share.get(name), name in g.not_computed, status if status and status != name else None))
    return out


_LEVEL_ORDER = {"object": 0, "frame": 1, "track": 2, "recording": 3}


def base_group(v: Version) -> Group:
    """The group the table lists: the object-level spine (the facts of every labelled object)."""
    cands = [g for g in v.groups.values() if g.level == "object" and g.key]
    for pick in (lambda g: g.spine, lambda g: g.name == "object", lambda g: True):
        hit = [g for g in cands if pick(g)]
        if hit:
            return sorted(hit, key=lambda g: g.name != "object")[0]
    raise NotFound("this store has no object-level table, so there is nothing to list; build it with the sensor_state command line")


# Levels with several rows per key (one row per camera or per radar point of an object, SENSOR_SETS.md section 1): never joined to the object
# table, or every object would appear once per camera. Their rows are read on their own (``StateReader.parts``). Any other level whose
# manifest entry says ``within`` is kept out in the same way.
PART_LEVELS = ("camera_part", "radar_point")
PART_GROUPS = ("object_camera_part", "object_radar_point")


def is_part(g: Group) -> bool:
    return g.level in PART_LEVELS or g.name in PART_GROUPS


def joined(v: Version, base: Group) -> list[Group]:
    """Groups that can be attached to ``base`` rows: their key column is a column of ``base`` (object_key, frame_key, ...), one row per key."""
    return [g for g in v.groups.values() if g is not base and g.level in _LEVEL_ORDER and g.key and g.key in base.columns and g.key in g.columns]


class VersionCache:
    """The last few opened versions (the manifest of a big store is a few MB); keyed by id, dropped when the folder changes."""

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self._d: OrderedDict[tuple[str, str, int], Version] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, root: Path, version: str | None) -> Version:
        stamp = _stamp(root)
        key = (str(root), version or "", stamp)
        with self._lock:
            hit = self._d.get(key)
            if hit is not None:
                self._d.move_to_end(key)
                return hit
        v = open_version(root, version)                 # outside the lock: reading files
        with self._lock:
            idkey = (str(root), v.id, stamp)
            v = self._d.get(idkey, v)       # two first opens (None and the id) must end with one object: readers are matched by identity
            self._d[key] = v
            self._d[idkey] = v
            while len(self._d) > 2 * self.size:
                self._d.popitem(last=False)
        return v

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


def set_stamp(root: Path) -> tuple[int, tuple[tuple[str, int, int], ...]]:
    """``_stamp`` plus the fingerprint of the own set files (<store>/sets/*.toml: name, time, size): a set file edited by hand changes it,
    so no kept answer or connection of a set outlives the edit."""
    files: list[tuple[str, int, int]] = []
    try:
        for p in (root / "sets").glob("*.toml"):
            st = p.stat()
            files.append((p.name, st.st_mtime_ns, st.st_size))
    except OSError:
        pass
    return _stamp(root), tuple(sorted(files))


def changed_ns(root: Path) -> int:
    """When something was last added to the store (the catalog folder's time); 0 without a catalog."""
    try:
        return os.stat(root / "catalog").st_mtime_ns
    except OSError:
        return 0


def _stamp(root: Path) -> int:
    """Changes when a version is added to the store (``changed_ns``) or a results folder is linked again, so 'newest' is never stale."""
    return changed_ns(root) + LK.link_stamp(root)
