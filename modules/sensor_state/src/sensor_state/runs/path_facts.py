"""Path facts of predicted boxes (``prediction_path``, DR-29): where a box stands against the path ego drove.

The path belongs to the dataset version, not to the run (DR-08, DR-23), so these facts are part of the MATCH SET. They are
made from the stored ``frame`` table (``ego_x_m``, ``ego_y_m``, ``ego_yaw_deg``) and the parameters the dataset version used for
``object_path``, by ONE call to the function the labels use, :func:`sensor_state.facts._path.path_facts`. A box equal to a
label therefore gets the same numbers as that label, extension included (``path_beyond_m > 0``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sensor_state.facts import _path

BACKEND = "path_facts-v1"  # part of the fingerprint: another backend writes other files
PATH_GROUP = "object_path"  # the fact group of the dataset version that holds the settings

OK, OUT_OF_PATH, NO_SENSOR, NOT_COMPUTED = "ok", "out_of_path", "no_sensor", "not_computed"


def params_from_manifest(params: Mapping[str, Any]) -> _path.PathParams:
    """The geometry settings of the dataset version's ``object_path`` group (other settings of the group are ignored)."""
    fields = {f.name for f in dataclasses.fields(_path.PathParams)}
    kw: dict[str, Any] = {k: v for k, v in params.items() if k in fields}
    return _path.PathParams(**kw)


@dataclasses.dataclass(frozen=True)
class FramePoses:
    """Ego pose per frame of the dataset version, in time order (NaN = no ego sample)."""

    time_s: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    yaw_deg: np.ndarray


def prediction_path(poses: FramePoses, frame_pos: np.ndarray, selected: np.ndarray, x_m: np.ndarray, y_m: np.ndarray,
                    yaw_deg: np.ndarray, length_m: np.ndarray, width_m: np.ndarray, classes: Sequence[str | None],
                    params: _path.PathParams) -> dict[str, Any]:
    """Columns of ``prediction_path`` (without the key). ``frame_pos``: row of the linked frame in ``poses`` (-1 = not
    linked); ``selected``: the boxes to compute (the others are ``not_computed``); box columns are in car coordinates."""
    n = len(x_m)
    status = np.full(n, NOT_COMPUTED, dtype=object)
    cols: dict[str, Any] = {"pred_path_offset_m": np.full(n, np.nan), "pred_path_distance_m": np.full(n, np.nan),
                            "pred_path_beyond_m": np.full(n, np.nan), "pred_road_place": np.full(n, None, dtype=object),
                            "pred_lane_rel": np.full(n, None, dtype=object), "pred_in_ego_path": np.full(n, None, dtype=object),
                            "pred_heading_to_path_deg": np.full(n, np.nan)}
    todo = np.flatnonzero(selected & (frame_pos >= 0))
    known = np.isfinite(poses.x_m) & np.isfinite(poses.y_m) & np.isfinite(poses.yaw_deg)
    has_pose = known[frame_pos[todo]] if todo.size else np.zeros(0, dtype=bool)
    status[todo[~has_pose]] = NO_SENSOR
    use = todo[has_pose]
    if use.size:
        rows = np.flatnonzero(known)  # poses with a sample, in time order
        row_of = np.full(len(known), -1, dtype=np.int64)
        row_of[rows] = np.arange(rows.size)
        fp = frame_pos[use]
        yaw_e = np.radians(poses.yaw_deg[fp])
        c, s = np.cos(yaw_e), np.sin(yaw_e)
        xy = np.stack([poses.x_m[fp] + c * x_m[use] - s * y_m[use], poses.y_m[fp] + s * x_m[use] + c * y_m[use]], axis=1)
        res = _path.path_facts(np.stack([poses.x_m[rows], poses.y_m[rows]], axis=1), np.radians(poses.yaw_deg[rows]), poses.time_s[rows],
                               row_of[fp], xy, yaw_e + np.radians(yaw_deg[use]), np.stack([length_m[use], width_m[use]], axis=1),
                               [classes[i] for i in use.tolist()], params)
        status[use] = res.status
        cols["pred_path_offset_m"][use] = res.offset_m
        cols["pred_path_distance_m"][use] = res.distance_m
        cols["pred_path_beyond_m"][use] = res.beyond_m
        cols["pred_road_place"][use] = np.asarray(res.road_place, dtype=object)
        cols["pred_lane_rel"][use] = np.asarray(res.lane_rel, dtype=object)
        cols["pred_in_ego_path"][use] = np.asarray(res.in_path, dtype=object)
        cols["pred_heading_to_path_deg"][use] = res.heading_deg
    cols["pred_path_status"] = status
    return cols
