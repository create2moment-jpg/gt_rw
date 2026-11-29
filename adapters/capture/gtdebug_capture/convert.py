"""Convert captured raw values (numpy arrays or python lists) into schema-v1 frame records and tensors.

Stdlib only; works on numpy arrays through ``.tolist()`` / ``__array_interface__`` without importing numpy.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from . import geometry
from .hooks import level_rank

IDENTITY4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def tolist(v: Any) -> Any:
    return v.tolist() if hasattr(v, "tolist") else v


# --------------------------------------------------------------------------------------------------------------
# Ego pose
# --------------------------------------------------------------------------------------------------------------


def matmul4(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def invert_rigid4(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Inverse of a rigid 4x4 transform [R t; 0 1] -> [R^T, -R^T t; 0 1]."""
    r = [[m[j][i] for j in range(3)] for i in range(3)]
    t = [m[0][3], m[1][3], m[2][3]]
    ti = [-(r[i][0] * t[0] + r[i][1] * t[1] + r[i][2] * t[2]) for i in range(3)]
    return [r[0] + [ti[0]], r[1] + [ti[1]], r[2] + [ti[2]], [0.0, 0.0, 0.0, 1.0]]


class EgoPoseTracker:
    """world_from_ego per frame from the model's relative odometry.

    The model receives ``relative_ego_poses`` = curr_T_last (fusion_head.py:1271-1273, 1555-1582). With world :=
    ego frame of the first frame of the sequence: world_from_curr = world_from_last @ inv(curr_T_last).
    """

    def __init__(self) -> None:
        self.pose = [row[:] for row in IDENTITY4]
        self.started = False

    def reset(self) -> None:
        self.__init__()

    def update(self, curr_T_last: Sequence[Sequence[float]] | None) -> list[list[float]]:
        if not self.started or curr_T_last is None:
            self.started = True
            return [row[:] for row in self.pose]
        self.pose = matmul4(self.pose, invert_rigid4(curr_T_last))
        return [row[:] for row in self.pose]


# --------------------------------------------------------------------------------------------------------------
# GT and detections
# --------------------------------------------------------------------------------------------------------------


def gt_records(
    *,
    class_ids: Sequence[int],
    centers: Sequence[Sequence[float]],
    dims_lwh: Sequence[Sequence[float]],
    rotations: Sequence[Sequence[Sequence[float]]],
    mask: Sequence[bool],
    track_ids: Sequence[int] | None = None,
    velocities: Sequence[Sequence[float]] | None = None,
    source_labels: Sequence[str] | None = None,
) -> list[dict]:
    """GT boxes of one frame from BevBox3dGTTuple fields (xtorch/data/definitions/bev.py:305-335).

    Valid boxes: ``mask``. Ignore boxes: masked-out boxes that still carry a non-zero size (MM/utils/bbox.py:356-357).
    Padding (mask False, size 0) is dropped. ``manual`` is derived from the source label string (contains "manual");
    None when no source label is available (semantics of source_labels not verified, see README).
    """
    out: list[dict] = []
    for i, valid in enumerate(mask):
        dims = [float(v) for v in dims_lwh[i]]
        ignore = not bool(valid)
        if ignore and not any(d != 0.0 for d in dims):
            continue
        src = source_labels[i] if source_labels is not None and i < len(source_labels) else None
        out.append({
            "id": len(out),
            "track_id": int(track_ids[i]) if track_ids is not None else -1,
            "cls": int(class_ids[i]),
            "center": [float(v) for v in centers[i]],
            "size": dims,
            "yaw": geometry.yaw_from_rotation_matrix(rotations[i]),
            "velocity": [float(v) for v in velocities[i]] if velocities is not None else [0.0, 0.0],
            "ignore": ignore,
            "manual": None if src is None else ("manual" in str(src).lower()),
        })
    return out


def detection_records(det: dict) -> list[dict]:
    """Decoded top-K detections (no score threshold) from the InferenceBoxDecoder hook."""
    query = tolist(det["query"])
    score = tolist(det["score"])
    cls = tolist(det["cls"])
    center = tolist(det["center"])
    size = tolist(det["size"])
    quat = tolist(det["quaternion"])
    vel = tolist(det.get("velocity")) if det.get("velocity") is not None else None
    tid = tolist(det.get("track_id")) if det.get("track_id") is not None else None
    out = []
    for k in range(len(query)):
        out.append({
            "id": k,
            "query": int(query[k]),
            "cls": int(cls[k]),
            "score": float(score[k]),
            "center": [float(v) for v in center[k]],
            "size": [float(v) for v in size[k]],
            "yaw": geometry.yaw_from_quaternion_xyzw(quat[k]),
            "velocity": [float(v) for v in vel[k]] if vel is not None else [0.0, 0.0],
            "track_id": int(tid[k]) if tid is not None else -1,
        })
    return out


# --------------------------------------------------------------------------------------------------------------
# Projections
# --------------------------------------------------------------------------------------------------------------


def project_sample_points(
    sample_points: Sequence[Sequence[Sequence[float]]], cameras: Sequence[dict]
) -> tuple[list, list, list]:
    """Per layer/query/camera pixel coords, bundle validity and the model's normalized grid.

    Returns (cam_uv [L][N][C][2], cam_valid [L][N][C] (0/1), grid [L][N][C][2]).
    """
    uv_all, valid_all, grid_all = [], [], []
    for layer in sample_points:
        uv_l, val_l, grid_l = [], [], []
        for p in layer:
            uv_q, val_q, grid_q = [], [], []
            for cam in cameras:
                r = geometry.project_vehicle_point(p, cam)
                uv_q.append([r["u"], r["v"]])
                val_q.append(1 if r["valid"] else 0)
                grid_q.append(list(r["grid"]))
            uv_l.append(uv_q)
            val_l.append(val_q)
            grid_l.append(grid_q)
        uv_all.append(uv_l)
        valid_all.append(val_l)
        grid_all.append(grid_l)
    return uv_all, valid_all, grid_all


# --------------------------------------------------------------------------------------------------------------
# Tensors
# --------------------------------------------------------------------------------------------------------------


def _stack(layers: Any) -> Any:
    """List of per-layer arrays -> nested list (numpy-free); a single array passes through."""
    if isinstance(layers, list) and layers:
        return _stack_arrays(layers)
    return layers


def build_tensors(raw: dict, level: str, *, cam_uv: Any = None, cam_valid: Any = None) -> dict[str, tuple]:
    """Schema-v1 tensor dict (name -> (dtype, value)) for one frame. Missing inputs are skipped."""
    r = level_rank(level)
    t: dict[str, tuple] = {}
    n = raw.get("num_slots")
    if r >= level_rank("standard") and n is not None:
        num_memory = int(raw.get("num_memory", 0))
        num_learned = n - num_memory
        t["q.slot_type"] = ("u8", [0] * num_learned + [1] * num_memory)
        if raw.get("track_id") is not None:
            t["q.track_id"] = ("i32", raw["track_id"])
        if raw.get("num_misses") is not None:
            t["q.num_misses"] = ("i32", raw["num_misses"])
        if raw.get("ref_point") is not None:
            t["q.ref_point"] = ("f32", raw["ref_point"])
        for key, name, dtype in (
            ("layer_score", "q.layer.score", "f32"),
            ("layer_cls", "q.layer.cls", "u8"),
            ("layer_center", "q.layer.center", "f32"),
            ("layer_size", "q.layer.size", "f32"),
            ("layer_yaw", "q.layer.yaw", "f32"),
        ):
            if raw.get(key) is not None:
                t[name] = (dtype, raw[key])
    if r >= level_rank("detailed"):
        if raw.get("sample_point"):
            t["q.layer.sample_point"] = ("f32", _stack(raw["sample_point"]))
        if cam_uv is not None:
            t["q.layer.cam_uv"] = ("f32", cam_uv)
        if cam_valid is not None:
            t["q.layer.cam_valid"] = ("u8", cam_valid)
        if raw.get("sensor_norm"):
            t["q.layer.sensor_norm"] = ("f32", _stack(raw["sensor_norm"]))
        if raw.get("attn_topk_idx"):
            t["q.layer.attn_topk_idx"] = ("i32", _stack(raw["attn_topk_idx"]))
            t["q.layer.attn_topk_w"] = ("f32", _stack(raw["attn_topk_w"]))
    if r >= level_rank("full"):
        emb = raw.get("embedding")
        if emb:
            t["q.layer.embedding"] = ("f16", _stack(emb))
        for fm_id, arr in (raw.get("fm") or {}).items():
            t[f"fm.{fm_id}"] = ("u8", arr)
        if raw.get("grid_cam_norm"):
            # extra (non-schema, tolerated by readers): model's normalized grid_sample input per camera
            t["x.layer.grid_cam_norm"] = ("f32", _stack(raw["grid_cam_norm"]))
    return t


def _stack_arrays(layers: list) -> Any:
    """Stack per-layer numpy arrays without importing numpy at module level (falls back to nested lists)."""
    first = layers[0]
    if hasattr(first, "__array_interface__"):
        import numpy as np  # available on the GPU machine whenever arrays are numpy

        return np.stack(layers)
    return [tolist(x) for x in layers]


def classes_from_mapping(name_to_id: dict[str, int]) -> list[str]:
    """``model.classes`` list indexed by raw label id (gaps named ``id_<k>``)."""
    if not name_to_id:
        return []
    size = max(name_to_id.values()) + 1
    classes = [f"id_{k}" for k in range(size)]
    for name, idx in name_to_id.items():
        if 0 <= idx < size:
            classes[idx] = name
    return classes


def finite_or_none(x: float) -> float | None:
    return x if math.isfinite(x) else None
