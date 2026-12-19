"""Ego motion from the data interface (Loomy ``EgoMotionData``), never entered by hand (schema 1.4).

Facts (reference, read-only):
- Loomy batches carry ``EgoMotionData`` under ``batch["odometry"][ValueKey.DATA]`` (``InputDataId.ODOM``;
  ``SD/task.py:359-363``). Class: ``xtorch/src/xtorch/data/definitions/bev.py:1051``: ``ego_poses`` vehicle->inertial
  [N,4,4] or [B,N,4,4], ``ego_pose_timestamps_ns`` [N] / [B,N], ``ego_velocities`` [..,3] m/s at the rear axle,
  ``ego_angular_rates`` (roll, pitch, yaw) rad/s, ISO axes.
- The head receives ``RelativeEgoMotionData`` under its ``ego_motion_key`` (``SD/head.py:701,736-743``), built by
  ``xtorch_common/datasets/alliance/relative_odometry_processor.py:89-146``: ``curr_T_prev = inv(T_curr)·T_prev``,
  ``dt_s = (ts_curr - ts_prev)/1e9``; identity / 0 s on the first frame of a sequence.

Measurement selection: after the Loomy synchronisation there is exactly one measurement per frame
(``relative_odometry_processor.py:120`` asserts ``number_of_measurements == 1``), so index 0 is used. If N > 1 the
latest measurement with ``timestamp <= frame timestamp`` is used (the last one when the frame timestamp is unknown
or earlier than all measurements); the chosen index is written to ``frame.ego_motion.measurement_index``.

Frame fields written (schemas/README.md, Schema 1.4):
- ``ego_pose``: world_from_ego, world = ego frame of the first frame of the sequence (as ``convert.EgoPoseTracker``)
- ``ego_motion``: ``{velocity: [vx,vy,vz], yaw_rate, angular_rates: [r,p,y], speed, source: "loomy_odometry",
  timestamp_ns, measurement_index}``
- ``rel_ego``: ``{curr_T_prev: 4x4, dt_s, source: "model_input" | "derived"}``

Pure stdlib except :func:`find_ego_motion` / :func:`ego_values`, which only call ``.tolist()``-style accessors and work
on fakes (nested lists) as well as torch tensors.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .convert import IDENTITY4, invert_rigid4, matmul4

SOURCE_LOOMY = "loomy_odometry"
FALLBACK_KEYS = ("odometry",)


def _tl(x: Any) -> Any:
    """Tensor / array / list -> nested python list (float64 precision kept for torch tensors)."""
    if hasattr(x, "detach"):
        x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
    return x.tolist() if hasattr(x, "tolist") else x


def _depth(x: Any) -> int:
    d = 0
    while isinstance(x, (list, tuple)) and x:
        d += 1
        x = x[0]
    return d


def yaw_of(T: Sequence[Sequence[float]]) -> float:
    return math.atan2(float(T[1][0]), float(T[0][0]))


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def select_measurement(timestamps_ns: Sequence[int], frame_ts_ns: int | None) -> int:
    """Index of the measurement used for a frame (see module doc)."""
    n = len(timestamps_ns)
    if n <= 1:
        return 0
    if not frame_ts_ns:
        return n - 1
    best = None
    for i, t in enumerate(timestamps_ns):
        if int(t) <= int(frame_ts_ns) and (best is None or int(t) >= int(timestamps_ns[best])):
            best = i
    return n - 1 if best is None else best


def _payload(v: Any) -> Any:
    if hasattr(v, "ego_poses"):
        return v
    if isinstance(v, dict):
        for x in v.values():
            if hasattr(x, "ego_poses"):
                return x
    return None


def find_ego_motion(batch: Any, preferred: Sequence[Any] = ()) -> tuple[Any, Any]:
    """``(key, EgoMotionData)`` from a batch, or ``(None, None)``.

    Tries ``preferred`` keys (the head's ego_motion_key, ``InputDataId.ODOM``), then ``"odometry"``, then scans the
    batch for any value carrying ``ego_poses`` (config-agnostic). A ``RelativeEgoMotionData`` has no ``ego_poses`` and
    is skipped.
    """
    if not hasattr(batch, "get"):
        return None, None
    tried = []
    for k in (*preferred, *FALLBACK_KEYS):
        if k is None or k in tried:
            continue
        tried.append(k)
        try:
            present = k in batch
        except TypeError:
            present = False
        if present:
            p = _payload(batch[k])
            if p is not None:
                return k, p
    for k, v in batch.items():
        p = _payload(v)
        if p is not None:
            return k, p
    return None, None


def ego_values(data: Any, b: int = 0, frame_ts_ns: int | None = None) -> dict:
    """Pose (4x4), timestamp, velocity, angular rates of batch element ``b`` at the selected measurement."""
    poses = _tl(data.ego_poses)
    ts = _tl(data.ego_pose_timestamps_ns)
    vel = _tl(data.ego_velocities)
    ang = _tl(data.ego_angular_rates)
    if _depth(poses) == 4:  # batched [B, N, 4, 4]
        poses, ts, vel, ang = poses[b], ts[b], vel[b], ang[b]
    if _depth(poses) == 2:  # single [4, 4]
        poses, ts, vel, ang = [poses], [ts] if not isinstance(ts, list) else ts, [vel], [ang]
    if not isinstance(ts, list):
        ts = [ts]
    i = select_measurement([int(t) for t in ts], frame_ts_ns)
    return {"pose": [[float(v) for v in row] for row in poses[i]], "timestamp_ns": int(ts[i]),
            "velocity": [float(v) for v in vel[i]], "angular_rates": [float(v) for v in ang[i]], "index": i,
            "num_measurements": len(ts)}


def ego_motion_record(values: dict, source: str = SOURCE_LOOMY) -> dict:
    vel, ang = values["velocity"], values["angular_rates"]
    return {"velocity": vel, "yaw_rate": ang[2] if len(ang) > 2 else None, "angular_rates": ang,
            "speed": math.sqrt(sum(v * v for v in vel)), "source": source,
            "timestamp_ns": values["timestamp_ns"], "measurement_index": values["index"]}


class AbsoluteEgoTracker:
    """world_from_ego and the derived curr_T_prev from absolute (inertial) poses; world = first frame of the sequence."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._T0_inv = None
        self._prev = None
        self._prev_ts = None

    def update(self, T_curr: Sequence[Sequence[float]], ts_ns: int) -> tuple[list, dict]:
        T = [[float(v) for v in row] for row in T_curr]
        if self._T0_inv is None:
            self._T0_inv = invert_rigid4(T)
        world = matmul4(self._T0_inv, T)
        if self._prev is None:  # first frame: identity, 0 s (as relative_odometry_processor on a new sequence)
            rel = {"curr_T_prev": [row[:] for row in IDENTITY4], "dt_s": 0.0, "source": "derived"}
        else:
            rel = {"curr_T_prev": matmul4(invert_rigid4(T), self._prev), "dt_s": (int(ts_ns) - self._prev_ts) / 1e9,
                   "source": "derived"}
        self._prev, self._prev_ts = T, int(ts_ns)
        return world, rel


def rel_consistency(derived: Sequence[Sequence[float]], model: Sequence[Sequence[float]]) -> dict:
    """Translation / yaw error between the pose-derived curr_T_prev and the model input's rel_odometry."""
    dt = [float(derived[i][3]) - float(model[i][3]) for i in range(3)]
    return {"translation_err_m": math.sqrt(sum(v * v for v in dt)),
            "yaw_err_deg": abs(math.degrees(wrap(yaw_of(derived) - yaw_of(model)))),
            "max_abs_diff": max(abs(float(derived[i][j]) - float(model[i][j])) for i in range(4) for j in range(4))}


def yaw_rate_from_rel(rel: dict | None) -> float | None:
    """Fallback yaw rate (rad/s) from curr_T_prev: yaw(prev in curr) = -Δyaw of the ego."""
    if not rel or not rel.get("dt_s"):
        return None
    return -yaw_of(rel["curr_T_prev"]) / float(rel["dt_s"])


class FrameEgo:
    """Per-capture helper: one call per frame returns the 1.4 frame fields (+ consistency check).

    ``model_rel`` is the model input's curr_T_prev (``raw["rel_ego_pose"]``) or None; ``fallback`` an
    ``EgoPoseTracker`` used when the batch has no EgoMotionData.
    """

    def __init__(self, fallback: Any = None, preferred_keys: Sequence[Any] = (), source: str = SOURCE_LOOMY) -> None:
        self.source = source          # ego_motion.source: "loomy_odometry", or "scene_<odometry source>" on a raw recording
        self.abs = AbsoluteEgoTracker()
        self.fallback = fallback
        self.preferred = list(preferred_keys)
        self.key = None
        self.missing_noted = False
        self.prev_ts = None

    def reset(self) -> None:
        self.abs.reset()
        if self.fallback is not None:
            self.fallback.reset()
        self.prev_ts = None

    def frame_fields(self, batch: Any, frame_ts_ns: int | None, model_rel: Any = None,
                     model_dt_s: float | None = None, b: int = 0) -> tuple[dict, dict]:
        """(fields to merge into the frame JSON, capture_checks.ego)."""
        key, data = find_ego_motion(batch, self.preferred)
        checks: dict = {}
        model_rel = _tl(model_rel) if model_rel is not None else None
        if data is None:
            if self.fallback is None:
                return {}, {"source": "none"}
            pose = self.fallback.update(model_rel)
            out = {"ego_pose": pose}
            if model_rel is not None:
                out["rel_ego"] = {"curr_T_prev": model_rel, "dt_s": model_dt_s, "source": "model_input"}
            return out, {"source": "model_rel_chain"}
        self.key = key
        vals = ego_values(data, b, frame_ts_ns)   # batch element b (batched capture: one sequence per slot)
        world, derived = self.abs.update(vals["pose"], vals["timestamp_ns"])
        out = {"ego_pose": world, "ego_motion": ego_motion_record(vals, self.source)}
        if model_rel is not None:
            out["rel_ego"] = {"curr_T_prev": model_rel, "dt_s": model_dt_s if model_dt_s is not None
                              else derived["dt_s"], "source": "model_input"}
            checks = {"source": self.source, **rel_consistency(derived["curr_T_prev"], model_rel),
                      "dt_err_s": (abs(derived["dt_s"] - model_dt_s) if model_dt_s is not None else None)}
        else:
            out["rel_ego"] = derived
            checks = {"source": self.source}
        return out, checks


__all__ = ["AbsoluteEgoTracker", "FrameEgo", "ego_motion_record", "ego_values", "find_ego_motion", "rel_consistency",
           "select_measurement", "yaw_of", "yaw_rate_from_rel"]
