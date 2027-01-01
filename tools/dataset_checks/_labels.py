"""The labels and frames of one recording as the arrays the rules of ``sensor_state`` work on (not a check itself)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC = str(Path(__file__).resolve().parents[2] / "modules" / "sensor_state" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from sensor_state.metrics import label_rules, label_time, turning  # noqa: E402

__all__ = ["label_rules", "label_time", "read", "turning"]
NONE = math.nan


def read(reader: Any, key: str) -> tuple[label_rules.Labels, label_rules.Frames, dict[str, np.ndarray], list[int]] | None:
    """(labels in the order of the rules, labelled frames, {speed, pose_ms, heading} per label, stored index per frame); None without labelled frames."""
    frames = sorted((f for f in reader.frames(key) if f.labelled), key=lambda f: f.frame_time_ns)
    if not frames:
        return None
    t0, rows, more = frames[0].frame_time_ns, [], []
    for n, f in enumerate(frames):
        e = f.ego
        head = NONE if e is None else math.atan2(e.rotation[1, 0], e.rotation[0, 0])
        for b in reader.labels(key, f.index):
            if b.kind != "object":
                continue
            wx, wy = (NONE, NONE) if e is None else (e.rotation @ np.asarray(b.center, dtype=float) + e.translation)[:2]
            rows.append((key, n, (f.frame_time_ns - t0) / 1e9, "" if b.track_id is None else str(b.track_id), b.label_class or "", b.center[0], b.center[1], b.size[0], wx, wy,
                         math.degrees(head + b.yaw_rad), NONE if e is None else e.yaw_rate_deg_s, NONE, NONE))
            more.append((NONE if e is None else e.speed_m_s, f.offsets_ms.get("ego") or 0.0, math.degrees(head)))
    texts = (0, 3, 4)
    cols = [np.array([r[i] for r in rows], dtype=str if i in texts else int if i == 1 else float) for i in range(14)]
    a = label_rules.Labels(*cols)
    o = np.lexsort((a.frame, a.track, a.recording))
    m = np.array(more, dtype=float).reshape(-1, 3)[o]
    ms = lambda name: np.array([NONE if (v := f.offsets_ms.get(name)) is None else float(v) for f in frames])  # noqa: E731
    fr = label_rules.Frames(np.array([key] * len(frames)), np.arange(len(frames)), np.array([(f.frame_time_ns - t0) / 1e9 for f in frames]),
                            np.array([NONE if f.ego is None else f.ego.yaw_rate_deg_s for f in frames]), ms("lidar"), ms("ego"))
    return a.take(o), fr, {"speed": m[:, 0], "pose_ms": m[:, 1], "heading": m[:, 2]}, [f.index for f in frames]
