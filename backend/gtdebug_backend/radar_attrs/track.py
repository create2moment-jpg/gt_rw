"""Time series of one track: how the radar attributes of one box evolve frame by frame (one sequence, synchronous)."""
from __future__ import annotations

import warnings
from typing import Any

from ..guard import checkpoint
from ..sensors.derived import box_points
from ..sensors.points import load_cloud
from ..store import NotFound, StoreError
from . import features as FT
from . import groups as G


def track_series(run: Any, seq: str, track_id: int, cfg: dict, selection: list[dict], kind: str = "det") -> dict:
    """{frames, group, features: {name: [..]}, fields: {name: [median per frame]}} of the boxes with ``track_id`` in ``seq``
    (``kind`` "det" = detections, "gt" = ground-truth boxes, e.g. the FN group; track ids of the two are different namespaces and
    are never mixed). None entries = no value in that frame."""
    np = FT.require_numpy()
    from ..sensors.npkernels import NpPointGrid
    if kind not in ("det", "gt"):
        raise ValueError(f"kind must be det or gt, got {kind!r}")
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
    frames: list[int] = []
    groups: list[str] = []
    feats: dict[str, list] = {n: [] for n in FT.BOX_FEATURES}
    fields: list[str] = []
    meds: dict[str, list] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pos, index in enumerate(run.seq_frames[seq]):
            if pos % 20 == 0:
                checkpoint(frames=f"{seq}#{index}")
            try:
                boxes = [b for b in G.frame_boxes(run, seq, index, cfg["dist_thr"], cfg["score_thr"], selection)
                         if b["kind"] == kind and b["track_id"] == track_id]
                cloud = load_cloud(run, seq, index, cfg["sensor"]) if boxes else None
            except (StoreError, ValueError, OSError):
                continue
            if cloud is None:
                continue
            if not fields:
                fields = FT.analysed_fields(cloud, cfg["exclude"])
                meds = {f: [] for f in fields}
            b = boxes[0]
            xs, ys = np.asarray(cloud.cols["x"], dtype=np.float64), np.asarray(cloud.cols["y"], dtype=np.float64)
            nan_col = np.full(cloud.k, np.nan, dtype=np.float32)
            fmat = np.column_stack([np.asarray(cloud.cols.get(f, nan_col), dtype=np.float32) for f in fields]) \
                if fields and cloud.k else np.zeros((cloud.k, len(fields)), dtype=np.float32)
            cols = {k: np.asarray(c, dtype=np.float64) for k, n in (("vr", "radial_velocity_over_ground"), ("dt", "delta_t"),
                                                                    ("role", "device_role")) if (c := cloud.col(n)) is not None}
            cols.update(FT.scan_cols(np, run, cloud, cfg)[0])
            idx = np.asarray(box_points(cloud, b["box"], NpPointGrid(xs, ys, cloud.k)), dtype=np.intp)
            f, m = FT.box_values(np, cloud, idx, b["box"], fmat, cols, cfg, None)
            frames.append(index)
            groups.append(b["group"])
            for n, v in zip(FT.BOX_FEATURES, f, strict=True):
                feats[n].append(v)
            for n, v in zip(fields, m, strict=True):
                meds[n].append(v)
    return {"seq": seq, "track_id": track_id, "kind": kind, "frames": frames, "groups": groups, "features": feats, "fields": meds}
