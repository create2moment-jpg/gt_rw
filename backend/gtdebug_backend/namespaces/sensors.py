"""``s``: sensors, cameras, point tensors and ego motion (plugin ``sensor.player``)."""
from __future__ import annotations

from typing import Any

from ..api.bundle import Namespace

CAMERA_MODELS = ("cylindrical", "deformed_cylinder")


def check_manifest(m: dict[str, Any]) -> list[str]:
    p: list[str] = []
    cams = m["model"].get("cameras", [])
    if not isinstance(cams, list):
        p.append("model.cameras: expected list")
    else:
        for i, c in enumerate(cams):
            if not isinstance(c, dict) or not isinstance(c.get("id"), str):
                p.append(f"model.cameras[{i}].id: expected string")
            elif c.get("model", "cylindrical") not in CAMERA_MODELS:
                p.append(f"model.cameras[{i}].model: only 'cylindrical' / 'deformed_cylinder' are supported")
    return p


def check_frame(run: Any, fr: dict[str, Any]) -> list[str]:
    cams = fr.get("cameras")
    if cams is None:
        return []
    if not isinstance(cams, list):
        return ["cameras: expected list"]
    p: list[str] = []
    for i, c in enumerate(cams):
        if not isinstance(c, dict):
            p.append(f"cameras[{i}]: expected object")
            continue
        p += [f"cameras[{i}].{k}: missing" for k in ("id", "image_size", "intrinsics", "R", "t") if k not in c]
    return p


def prepare_frame(fr: dict[str, Any]) -> None:
    fr.setdefault("cameras", [])


NAMESPACE = Namespace(
    id="s", version="1.0.0", check_manifest=check_manifest, check_frame=check_frame, prepare_frame=prepare_frame,
    owns={"manifest": ("model.cameras", "model.sensors", "model.camera_export"),
          "frame": ("cameras", "ego_pose", "ego_motion", "rel_ego", "sensor_stats"),
          "tensors": ("s0.*",)})
