"""The weak spot finder's table of situations: every band edge and limit in ONE readable place.

Nothing here comes from looking at data. The defaults follow the sensors and the traffic: a camera sees well to about 40 m and
little beyond 100 m, radar needs a few points to confirm an object, a standing object looks different from a driving one, a
turning ego smears radar and lidar. Change an edge here, or give a TOML file with ``--bands FILE`` (no code change)::

    [distance_m]
    edges = [0, 15, 30, 60, 100]          # the last band is open to the end

    [limits]
    min_labels = 50
    min_recordings = 20

Every band dimension is ``key: (column, edges, unit, facts_of_boxes, words)``. A value is a half-open band ``[lo, hi)``; ``words`` says
how it reads after the class ("Cars 20 to 40 m away"). ``abs`` means the absolute value of the column.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from sensor_state.core.errors import UsageError

INF = float("inf")

# ---- limits (parameters of the command line too)
LIMITS: dict[str, float] = {
    "min_labels": 30,        # a situation needs at least this many labels (or boxes) ...
    "min_recordings": 10,    # ... in at least this many recordings; fewer recordings in the store: only a hint
    "min_reference": 10,     # objects of the same class and distance band outside the situation needed to use that band's own rate
    "min_events": 5,         # to be confirmed a situation needs this many misses (or false boxes) on the confirm half, in at least 3 recordings
    "overlap": 0.8,          # two situations that share more than this part of their misses are grouped
    "pair_gain": 0.10,       # a pair is listed only if its miss rate is this much above both of its singles (absolute)
    "pair_cost_keep": 0.8,   # in a group, the most exact member that still has this part of the strongest cost leads
    "examples": 5,
}

# ---- band dimensions, in the order they are tried. words: first / mid / last, {lo} {hi} filled in.
BANDS: dict[str, dict[str, Any]] = {
    "distance_m": {"column": "distance_m", "edges": [0, 10, 20, 40, 70, 100, INF], "boxes": True, "dim": "distance",
                   "first": "closer than {hi} m", "mid": "{lo} to {hi} m away", "last": "farther than {lo} m"},
    "occlusion": {"column": "label_occlusion", "edges": [0, 0.2, 0.5, INF], "boxes": False, "dim": "hidden share (labeller)", "pct": True,
                  "first": "mostly visible (labeller: under {hi} hidden)", "mid": "partly hidden by the labeller's count ({lo} to {hi})",
                  "last": "mostly hidden by the labeller's count (over {lo})"},
    "radar_points": {"column": "radar_points", "edges": [0, 1, 3, INF], "boxes": False, "dim": "radar points", "integer": True,
                     "first": "without radar points", "mid": "with {lo} to {hi} radar points", "last": "with {lo} or more radar points", "one": "with {lo} radar points"},
    "lidar_points": {"column": "lidar_points", "edges": [0, 1, 10, 50, 200, INF], "boxes": False, "dim": "lidar points", "integer": True,
                     "first": "without lidar points", "mid": "with {lo} to {hi} lidar points", "last": "with {lo} or more lidar points", "one": "with {lo} lidar points"},
    "object_speed": {"column": "speed_m_s", "edges": [0, 0.5, 3, 10, 20, INF], "boxes": True, "dim": "object speed",
                     "first": "standing (under {hi} m/s)", "mid": "moving {lo} to {hi} m/s", "last": "moving faster than {lo} m/s"},
    "ego_speed": {"column": "ego_speed_m_s", "edges": [0, 5, 15, 25, INF], "boxes": True, "dim": "our speed",
                  "first": "when we drive slower than {hi} m/s", "mid": "when we drive {lo} to {hi} m/s", "last": "when we drive faster than {lo} m/s"},
    "ego_turning": {"column": "ego_yaw_rate_deg_s", "abs": True, "edges": [0, 2, 6, INF], "boxes": True, "dim": "our turning",
                    "first": "while we drive straight", "mid": "while we turn gently", "last": "while we turn sharply"},
    "length": {"column": "length_m", "edges": [0, 2, 4.5, 7, 12, INF], "boxes": True, "dim": "box length",
               "first": "shorter than {hi} m", "mid": "{lo} to {hi} m long", "last": "longer than {lo} m"},
    "bearing": {"column": "bearing_deg", "edges": [-180, -90, -30, 30, 90, 180.0001], "boxes": True, "dim": "direction from us",
                "names": ["behind on the right", "ahead on the right", "straight ahead", "ahead on the left", "behind on the left"]},
    "track_age": {"column": "track_age_s", "edges": [0, 1, 3, INF], "boxes": False, "dim": "track age",
                  "first": "that just appeared (tracked under {hi} s)", "mid": "tracked {lo} to {hi} s", "last": "tracked longer than {lo} s"},
}

# ---- fixed named situations: key -> (columns needed, boxes?, dim title, [(value name, SQL condition, words)], SQL of "unknown")
NAMED: dict[str, dict[str, Any]] = {
    "place": {"needs": ("road_place", "lane_rel"), "boxes": True, "dim": "road place",
              "values": [("our lane", "road_place = 'lane' AND lane_rel = 0", "in our lane"),
                         ("next lane", "road_place = 'lane' AND lane_rel <> 0", "in a lane next to ours"),
                         ("beside road", "road_place = 'beside'", "beside the road"),
                         ("across road", "road_place = 'across'", "across our road")],
              "unknown": "road_place IS NULL OR (road_place = 'lane' AND lane_rel IS NULL)"},
    "our_way": {"needs": ("in_ego_path",), "boxes": True, "dim": "in our way",
                "values": [("in our way", "in_ego_path", "in our way"), ("not in our way", "NOT in_ego_path", "not in our way")],
                "unknown": "in_ego_path IS NULL"},
    "direction": {"needs": ("direction",), "boxes": False, "dim": "direction of travel",
                  "values": [("same way", "direction = 'same'", "driving our way"), ("oncoming", "direction = 'oncoming'", "oncoming"),
                             ("crossing", "direction = 'crossing'", "crossing our path"), ("standing", "direction = 'standing'", "standing")],
                  "unknown": "direction IS NULL"},
    "visibility": {"needs": ("camera_visibility",), "boxes": False, "dim": "camera view",
                   "values": [("visible", "camera_visibility = 'visible'", "clearly visible"), ("partly visible", "camera_visibility = 'partly_visible'", "partly visible"),
                              ("hidden by traffic", "camera_visibility = 'hidden_by_traffic'", "hidden by traffic"),
                              ("outside view", "camera_visibility = 'outside_view'", "outside the camera view")],
                   "unknown": "camera_visibility IS NULL"},
    "intersection": {"needs": ("at_intersection",), "boxes": True, "dim": "intersection",
                     "values": [("at intersection", "at_intersection", "at an intersection"), ("not at intersection", "NOT at_intersection", "away from intersections")],
                     "unknown": "at_intersection IS NULL"},
}

# ---- text facts of the recording; the values are read from the store (at most this many, the most frequent)
CATEGORIES: dict[str, dict[str, Any]] = {
    "road_type": {"column": "road_type", "dim": "road type", "words": "on {v} roads"},
    "time_of_day": {"column": "time_of_day", "dim": "time of day", "words": "at time of day {v}", "named": {"night": "at night", "day": "by day"}},
    "precipitation": {"column": "precipitation", "dim": "precipitation", "words": "with precipitation {v}", "named": {"none": "without precipitation"}},
}
MAX_CATEGORY_VALUES = 8

CLASS_WORDS = {"PassengerCar": "Cars", "LargeVehicle": "Large vehicles", "Pedestrian": "Pedestrians", "Bicycle": "Cyclists",
               "Motorcycle": "Motorcycles", "Cyclist": "Cyclists", "Truck": "Trucks", "Bus": "Buses"}


def load(path: str | None) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """The tables, with the edges and limits of a TOML file put over the defaults."""
    bands = {k: dict(v) for k, v in BANDS.items()}
    limits = dict(LIMITS)
    if not path:
        return bands, limits
    p = Path(path)
    if not p.is_file():
        raise UsageError(f"--bands: the file '{path}' does not exist")
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"--bands: '{path}' is not valid TOML: {exc}") from exc
    for key, val in doc.items():
        if key == "limits":
            for k, v in val.items():
                if k not in limits:
                    raise UsageError(f"--bands: unknown limit '{k}'; known: {', '.join(sorted(limits))}")
                limits[k] = float(v)
        elif key in bands:
            edges = val.get("edges")
            if not isinstance(edges, list) or len(edges) < 2 or any(isinstance(x, bool) or not isinstance(x, int | float) for x in edges) or edges != sorted(edges):
                raise UsageError(f"--bands: [{key}] edges must be an ascending list of at least two numbers")
            e = [float(x) for x in edges]
            if "names" in bands[key] and len(e) - 1 != len(bands[key]["names"]):
                raise UsageError(f"--bands: [{key}] has fixed names; keep {len(bands[key]['names']) + 1} edges")
            bands[key]["edges"] = e if key == "bearing" else [*e, INF] if e[-1] != INF else e
        else:
            raise UsageError(f"--bands: unknown table [{key}]; known: limits, {', '.join(bands)}")
    return bands, limits
