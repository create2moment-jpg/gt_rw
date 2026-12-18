"""Read a workbench bundle (through ``evidence.dataset.RunBundle``) into benchmark terms: GT, frames, detections.

``gt_sha256`` covers only what scoring uses (frame identity and GT boxes). ``RunBundle.scene_hash`` is deliberately
not used for it: it also covers ego pose, camera calibration and sensor tensors, which change with capture options
(image downscaling, capture level) while the labels stay the same.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..evidence.dataset import BundleDatasetAdapter, RunBundle
from ..evidence.domain import EvidenceError, canonical_json, sha256_text
from ..guard import pace
from ..store import StoreError
from . import PLACEHOLDER_CLASS_RE, BenchError
from .curves import GtBox
from .exchange import Detection, FrameKey, PredictionFrame, parse_detection


@dataclass(frozen=True)
class GtData:
    """Ground truth of one bundle."""

    bundle: RunBundle
    classes: tuple[str, ...]                       # manifest.model.classes, verbatim
    eval_classes: tuple[str, ...]                  # named classes; id_<k> placeholders are never scored classes
    timestamps: dict[FrameKey, int | None]
    frames: dict[FrameKey, tuple[GtBox, ...]]

    @property
    def frames_sha256(self) -> str:
        return sha256_text(canonical_json([[s, i, self.timestamps[(s, i)]] for s, i in sorted(self.timestamps)]))

    @property
    def gt_sha256(self) -> str:
        rows = []
        for key in sorted(self.frames):
            boxes = sorted(
                ([g.ignore, "" if g.ignore else g.cls_name, list(g.center), list(g.size), g.yaw,
                  None if g.velocity is None else list(g.velocity)] for g in self.frames[key]),
                key=canonical_json)
            rows.append([key[0], key[1], sha256_text(canonical_json(boxes))])
        return sha256_text(canonical_json(rows))

    def source(self) -> dict[str, Any]:
        """The ``gt_source`` identity block of the bundle manifest."""
        m = self.bundle.manifest()
        src = m.get("source") or {}
        profile = self.bundle.run.profile
        return {"run_id": m.get("run_id"), "source_kind": src.get("kind"), "config_name": profile.get("config_name"),
                "task_id": profile.get("task_id"), "split": src.get("split"),
                "split_shas": sorted(str(s) for s in src.get("split_shas") or []),
                "schema_version": m.get("schema_version")}

    def bev_range(self) -> dict[str, list[float]]:
        """manifest.model.bev_range (read by the capture from the model, decision 0002); refused when absent."""
        raw = (self.bundle.manifest().get("model") or {}).get("bev_range")
        out = {}
        for axis in ("x", "y", "z"):
            lim = raw.get(axis) if isinstance(raw, Mapping) else None
            if not (isinstance(lim, list) and len(lim) == 2 and all(isinstance(v, (int, float)) for v in lim)
                    and lim[0] < lim[1]):
                raise BenchError(f"bundle has no usable model.bev_range.{axis} (expected [low, high])")
            out[axis] = [float(lim[0]), float(lim[1])]
        return out


def open_bundle(ref: str, runs_dir: str) -> RunBundle:
    """A run id under `runs_dir`, or a bundle directory."""
    try:
        return BundleDatasetAdapter(runs_dir).resolve([ref])[0]
    except (EvidenceError, StoreError) as e:
        raise BenchError(str(e)) from e


def _frame(bundle: RunBundle, seq: str, index: int) -> dict:
    try:
        return bundle.frame(seq, index)
    except StoreError as e:
        raise BenchError(e.message) from e


def _finite(values: Any, n: int) -> tuple[float, ...] | None:
    if not isinstance(values, list) or len(values) != n or not all(isinstance(v, (int, float)) for v in values):
        return None
    try:
        out = tuple(float(v) for v in values)
    except OverflowError:
        return None
    return out if all(math.isfinite(v) for v in out) else None


def _gt_box(g: Mapping[str, Any], classes: tuple[str, ...], where: str) -> GtBox:
    center, size, yaw = _finite(g["center"], 3), _finite(g["size"], 3), _finite([g["yaw"]], 1)
    if center is None or size is None or yaw is None:
        raise BenchError(f"{where}: GT box {g.get('id')} has a non-finite centre, size or yaw")
    # Labels without motion GT get velocity [0, 0] + velocity_known False from the reader (store.Run._load_frame).
    velocity = _finite(g.get("velocity"), 2) if g.get("velocity_known", True) else None
    return GtBox(classes[g["cls"]], (center[0], center[1], center[2]), (size[0], size[1], size[2]), yaw[0],
                 None if velocity is None else (velocity[0], velocity[1]), bool(g.get("ignore")))


def load_gt(bundle: RunBundle) -> GtData:
    classes = tuple(bundle.classes())
    timestamps: dict[FrameKey, int | None] = {}
    frames: dict[FrameKey, tuple[GtBox, ...]] = {}
    for seq in bundle.sequences():
        for index in bundle.frame_indices(seq):
            pace(frames=len(frames))
            fr = _frame(bundle, seq, index)
            timestamps[(seq, index)] = fr.get("timestamp_ns")
            frames[(seq, index)] = tuple(_gt_box(g, classes, f"{seq}/{index}") for g in fr["gt"])
    eval_classes = tuple(c for c in classes if not PLACEHOLDER_CLASS_RE.match(c))
    return GtData(bundle, classes, eval_classes, timestamps, frames)


def bundle_detections(bundle: RunBundle) -> dict[FrameKey, PredictionFrame]:
    """The bundle's own ``detections`` in exchange terms (same validation as a predictions file)."""
    classes = bundle.classes()
    out: dict[FrameKey, PredictionFrame] = {}
    for seq in bundle.sequences():
        for index in bundle.frame_indices(seq):
            pace(frames=len(out))
            fr = _frame(bundle, seq, index)
            dets: list[Detection] = []
            for i, d in enumerate(fr["detections"]):
                track = d.get("track_id")
                dets.append(parse_detection(
                    {"cls_name": classes[d["cls"]], "score": d["score"], "center": d["center"], "size": d["size"],
                     "yaw": d["yaw"], "velocity": d.get("velocity"),
                     "track_id": track if isinstance(track, int) and track >= 0 else None},
                    f"{seq}/{index}.detections[{i}]"))
            out[(seq, index)] = PredictionFrame(seq, index, fr.get("timestamp_ns"), tuple(dets))
    return out
