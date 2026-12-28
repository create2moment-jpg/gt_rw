"""``det3d``: classes, ground-truth boxes, detections (plugin ``task.det3d``)."""
from __future__ import annotations

from typing import Any

from ..api.bundle import Namespace, is_int, is_num, is_vec

_NEED = (("gt", ("id", "cls", "center", "size", "yaw"), ("yaw",)),
         ("detections", ("id", "cls", "score", "center", "size", "yaw"), ("yaw", "score")))
_MAX_PROBLEMS = 40


def check_manifest(m: dict[str, Any]) -> list[str]:
    cls = m["model"].get("classes")
    ok = isinstance(cls, list) and cls and all(isinstance(c, str) for c in cls)
    return [] if ok else ["model.classes: expected non-empty list of strings"]


def check_frame(run: Any, fr: dict[str, Any]) -> list[str]:
    p: list[str] = []
    n_cls = len(run.model["classes"])
    for key, need, numbers in _NEED:
        items = fr.get(key)
        if not isinstance(items, list):
            p.append(f"{key}: expected list")
            continue
        ids: set[int] = set()
        for i, o in enumerate(items):
            if not isinstance(o, dict):
                p.append(f"{key}[{i}]: expected object")
                continue
            for k in need:
                if k not in o:
                    p.append(f"{key}[{i}].{k}: missing")
            if "id" in o:
                if not is_int(o["id"]):
                    p.append(f"{key}[{i}].id: expected integer")
                elif o["id"] in ids:
                    p.append(f"{key}[{i}].id: duplicate id {o['id']}")
                else:
                    ids.add(o["id"])
            if "cls" in o and (not is_int(o["cls"]) or not 0 <= o["cls"] < n_cls):
                p.append(f"{key}[{i}].cls: expected integer in [0, {n_cls})")
            for k in ("center", "size"):
                if k in o and not is_vec(o[k], 3):
                    p.append(f"{key}[{i}].{k}: expected 3 numbers")
            for k in numbers:
                if k in o and not is_num(o[k]):
                    p.append(f"{key}[{i}].{k}: expected number")
            if len(p) > _MAX_PROBLEMS:
                break
    return p


def prepare_frame(fr: dict[str, Any]) -> None:
    for g in fr["gt"]:
        g.setdefault("track_id", -1)
        g.setdefault("ignore", False)
        g.setdefault("manual", False)
        # labels without motion GT (e.g. real manual labels, reference loader S4 in integrations/gtwb_integ_ref/SOURCES.md) carry no velocity:
        # keep the [0, 0] default for readers but flag it, so Doppler / speed statistics do not assume "static"
        g.setdefault("velocity_known", g.get("velocity") is not None)
        g.setdefault("velocity", [0.0, 0.0])
    for d in fr["detections"]:
        d.setdefault("track_id", -1)
        if d.get("velocity") is None:            # own key, set only here: readers that know velocity_known keep their behaviour for detections
            d["velocity_missing"] = True         # the default below is a placeholder, not a standing object (aeb/runinput.py)
        d.setdefault("velocity", [0.0, 0.0])


NAMESPACE = Namespace(
    id="det3d", version="1.0.0", check_manifest=check_manifest, check_frame=check_frame, prepare_frame=prepare_frame,
    owns={"manifest": ("model.classes", "model.bev_range", "model.score_threshold", "model.score_threshold_tracking",
                       "model.max_detections", "model.capabilities.subclasses", "reference_metrics"),
          "frame": ("gt", "detections")})
