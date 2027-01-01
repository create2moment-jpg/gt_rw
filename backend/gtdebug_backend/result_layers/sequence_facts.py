"""What every sequence of the scene facts holds, for the sequence finder of the workbench (``frontend/js/tabs/ext/seq_finder.js``): road, light,
weather, special places, speed and how many objects of each class. Read only; never a place name, a street, a vehicle or the metadata text.

    find(view) -> {"state": "ready" | "reading" | "failed" | "none",      reading: ask again in a moment; none: no scene facts yet
                   "fields": [{"id", "label", "group", "kind": "tags" | "number", "unit"?, "steps"?: [numbers to click]}],      only fields that some sequence has a value for
                   "recordings": {recording key: {field id: [tag, ...] | number}}}                a value the data does not have is left out

The page filters by itself, so a change of a condition needs no request. Tags of a sequence are everything that occurs in it: a drive from a city to
a highway has both roads. ``objects.<class>`` counts different objects (tracks), not boxes. ``gt.once`` is the most labelled objects in one frame (how
dense a scene gets), ``gt.all`` the different ones of the whole sequence; both count the classes in ``MAIN`` only, never ignore regions."""
from __future__ import annotations

from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

from ..sensor_state_view import results as R
from ..sensor_state_view.linked import facts_root
from ..sensor_state_view.safepath import inside
from ..sensor_state_view.service import View
from .catalogue import facts_of
from .sequence_words import MIXED, Words, word

_TEXT = {"road": "road_type", "light": "time_of_day", "rain": "precipitation", "sky": "sky", "air": "atmosphere", "labels": "label_kind"}
_PLACES = {"on_highway": "highway", "on_ramp": "ramp", "in_tunnel": "tunnel", "at_intersection": "intersection", "on_roundabout": "roundabout"}      # per second
_YES = {"is_tunnel": "tunnel", "is_intersection": "intersection", "is_roundabout": "roundabout"}                                                     # per recording: yes, no, mixed
_META = {"is_highway": "highway", "is_ramp": "ramp"}                                                                                                # flags in the metadata
FIELDS: tuple[dict[str, Any], ...] = (
    {"id": "road", "label": "Road", "group": "Scene", "kind": "tags"}, {"id": "place", "label": "Place", "group": "Scene", "kind": "tags"},
    {"id": "drive", "label": "Our car", "group": "Scene", "kind": "tags"},
    {"id": "light", "label": "Light", "group": "Scene", "kind": "tags"}, {"id": "rain", "label": "Rain or snow", "group": "Scene", "kind": "tags"},
    {"id": "sky", "label": "Sky", "group": "Scene", "kind": "tags"}, {"id": "air", "label": "Air", "group": "Scene", "kind": "tags"},
    {"id": "labels", "label": "Labels", "group": "Recording", "kind": "tags"},
    {"id": "speed", "label": "Top speed", "group": "Recording", "kind": "number", "unit": "km/h"},
    {"id": "seconds", "label": "Labelled time", "group": "Recording", "kind": "number", "unit": "s"},
    {"id": "gt.once", "label": "GT objects at once", "group": "Objects", "kind": "number", "steps": [5, 10, 20, 30, 50, 75, 100]},
    {"id": "gt.all", "label": "GT objects in total", "group": "Objects", "kind": "number", "steps": [25, 50, 100, 200, 400]},
)
MAIN = ("PassengerCar", "LargeVehicle", "RidableVehicle", "Pedestrian")       # the classes the scores count; a rider or an animal is labelled besides


TURN_DEG, TURN_S, STAND_M_S = 30.0, 5.0, 0.3   # a turn at a crossing or in a roundabout; a bend of a highway turns less in that time


def driving(poses: list[tuple[float, float, float]]) -> list[str]:
    """What our car does in a sequence, from its poses [(s, heading in degrees, m/s)] in order of time: "turns left" / "turns right" (at least ``TURN_DEG``
    within ``TURN_S``), "straight" (drives and never turns that much), "stands" (at some moment). [] = fewer than two poses."""
    if len(poses) < 2:
        return []
    steps = ((b - a + 180.0) % 360.0 - 180.0 for (_, a, _), (_, b, _) in pairwise(poses))   # without the jump from 180 to -180
    heading, out, first = list(accumulate(steps, initial=0.0)), set[str](), 0
    for i, (t, _, _) in enumerate(poses):
        while poses[first][0] < t - TURN_S:
            first += 1
        window = [heading[i] - h for h in heading[first:i + 1]]
        out |= {"turns left"} if max(window) >= TURN_DEG else set()
        out |= {"turns right"} if min(window) <= -TURN_DEG else set()
    if not out and max(v for *_, v in poses) > STAND_M_S:
        out.add("straight")
    return sorted(out | ({"stands"} if min(v for *_, v in poses) < STAND_M_S else set()))


def read(root: Path, files: R.Parts, columns: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Recording key -> field id -> value, from the files of one dataset version."""
    import duckdb
    root = facts_root(root)

    def paths(group: str) -> list[str]:
        return [inside(root, p.file).as_posix() for ps in files.get(group, {}).values() for p in ps]

    con = duckdb.connect(":memory:", config={"threads": 2, "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    out: dict[str, dict[str, Any]] = {}
    try:
        con.execute("SET allowed_directories = ?", [[root.resolve().as_posix()]])
        con.execute("SET enable_external_access = false")
        have = columns.get("recording", {})
        take = [c for c in (*_TEXT.values(), *_YES, "duration_s", "meta_json") if c in have]
        if not take or not paths("recording"):
            return {}
        shown = [f"json_extract_string(meta_json, '$.map.{k}')" if have.get("meta_json") is not None else "NULL" for k in _META]
        for rk, *vals in con.execute(f"SELECT recording_key, {', '.join([*(c for c in take if c != 'meta_json'), *shown])} FROM read_parquet(?, union_by_name = true)", [paths("recording")]).fetchall():
            names = [c for c in take if c != "meta_json"]
            row, flags = dict(zip(names, vals, strict=False)), vals[len(names):]
            doc: dict[str, Any] = {f: [w] for f, c in _TEXT.items() if (w := word(row.get(c))) and w != MIXED}
            if row.get("precipitation") == "None":
                doc["rain"] = ["dry"]
            doc.update({f: ["changing"] for f, c in _TEXT.items() if row.get(c) == MIXED})
            doc["place"] = sorted({_YES[c] for c in _YES if row.get(c) in ("yes", MIXED)} | {name for name, v in zip(_META.values(), flags, strict=True) if v and "true" in str(v).lower()})
            if isinstance(row.get("duration_s"), int | float):
                doc["seconds"] = round(float(row["duration_s"]), 1)
            out[str(rk)] = doc
        _scenes(con, root, files, columns, out)
        if "ego_speed_m_s" in columns.get("frame", {}):
            for rk, v in con.execute("SELECT recording_key, max(ego_speed_m_s) FROM read_parquet(?, union_by_name = true) GROUP BY 1", [paths("frame")]).fetchall():
                if rk in out and v is not None and v == v:
                    out[rk]["speed"] = round(float(v) * 3.6)
        if {"frame_time_ns", "ego_yaw_deg", "ego_speed_m_s"} <= set(columns.get("frame", {})) and paths("frame"):
            drives: dict[str, list[tuple[float, float, float]]] = {}
            for rk, t, yaw, v in con.execute("SELECT recording_key, frame_time_ns, ego_yaw_deg, ego_speed_m_s FROM read_parquet(?, union_by_name = true) "
                                             "WHERE isfinite(ego_yaw_deg) AND isfinite(ego_speed_m_s) ORDER BY 1, 2", [paths("frame")]).fetchall():
                drives.setdefault(rk, []).append((t / 1e9, float(yaw), float(v)))
            for rk, poses in drives.items():
                if rk in out and (tags := driving(poses)):
                    out[rk]["drive"] = tags
        if "track_class" in columns.get("track", {}) and paths("track"):
            for rk, name, n in con.execute("SELECT recording_key, track_class, count(*) FROM read_parquet(?, union_by_name = true) GROUP BY 1, 2", [paths("track")]).fetchall():
                if rk in out and word(name):
                    out[rk][f"objects.{name}"] = int(n)                 # the class as the data writes it
        _crowd(con, columns.get("object", {}), paths("object"), out)
        for doc in out.values():
            if not doc["place"]:
                del doc["place"]
        return out
    finally:
        con.close()


def _crowd(con: Any, have: dict[str, Any], files: list[str], out: dict[str, dict[str, Any]]) -> None:
    """How many labelled objects a sequence has in its fullest frame, and in total. A labelled sequence without any has 0; without labels nothing is said."""
    if not files or not {"recording_key", "frame_key", "track_id", "kind", "class"} <= set(have):
        return
    for doc in out.values():
        if "labels" in doc:
            doc.update({"gt.once": 0, "gt.all": 0})
    rows = con.execute("WITH o AS (SELECT recording_key AS rk, frame_key AS f, track_id AS t FROM read_parquet(?, union_by_name = true) WHERE kind = 'object' AND list_contains(?, class)), "
                       "per AS (SELECT rk, max(n) AS once FROM (SELECT rk, count(*) AS n FROM o GROUP BY rk, f) GROUP BY rk) "
                       "SELECT rk, any_value(once), count(DISTINCT t) FROM o JOIN per USING (rk) GROUP BY rk", [files, list(MAIN)]).fetchall()
    for rk, once, total in rows:
        if rk in out:
            out[rk].update({"gt.once": int(once), "gt.all": int(total)})


def _scenes(con: Any, root: Path, files: R.Parts, columns: dict[str, dict[str, Any]], out: dict[str, dict[str, Any]]) -> None:
    """The facts per second, when the store has them: every road type and place that occurs. They are finer than the ones of the recording."""
    have = columns.get("frame_scene", {})
    flags = [c for c in _PLACES if c in have]
    of = {inside(root, p.file).as_posix(): rk for rk, ps in files.get("frame_scene", {}).items() if rk in out for p in ps}
    if not of or not (flags or "road_type" in have):
        return
    asked = ["list(DISTINCT road_type)" if "road_type" in have else "NULL", *(f"bool_or({c})" for c in flags)]
    for name, roads, *seen in con.execute(f"SELECT filename, {', '.join(asked)} FROM read_parquet(?, union_by_name = true, filename = true) GROUP BY 1", [list(of)]).fetchall():
        doc = out[of[str(name).replace("\\", "/")]]
        kinds = sorted({w for x in roads or [] if (w := word(x))})
        if kinds:
            doc["road"] = sorted({*kinds, *(x for x in doc.get("road", []) if x != "changing")})
        doc["place"] = sorted({*doc["place"], *(_PLACES[c] for c, v in zip(flags, seen, strict=True) if v)})


_facts = Words(read=read, name="sequence-facts")


def answer(root: Path, version: str | None, files: R.Parts, columns: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if version is None:
        return {"state": "none", "fields": [], "recordings": {}}
    got, state = _facts.get(root, version, files, columns)
    used = {k for doc in got.values() for k in doc}
    objects = [{"id": k, "label": k.partition(".")[2], "group": "Objects", "kind": "number"} for k in sorted(used) if k.startswith("objects.")]
    return {"state": state, "fields": [*(f for f in FIELDS if f["id"] in used), *objects], "recordings": got}


def find(view: View) -> dict[str, Any]:
    root = view.store_root()
    return answer(root, *facts_of(root))
