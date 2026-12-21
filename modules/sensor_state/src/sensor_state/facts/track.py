"""Fact group `track`: one row per track (labelled objects with a track id)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from sensor_state.core import keys
from sensor_state.core.model import RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._common import col, iter_objects, mode


def compute(data: RecordingData, inputs: Mapping[str, Columns], params: Any) -> Columns:
    tracks: dict[Any, list[tuple[int, str | None, float]]] = {}
    for fi, b in iter_objects(data):
        if b.kind == "object" and b.track_id is not None:
            tracks.setdefault(b.track_id, []).append(
                (data.frames[fi].frame_time_ns, b.label_class, math.hypot(b.center[0], b.center[1]))
            )
    cols: Columns = {c.name: [] for c in SPEC.columns}
    for tid, obs in tracks.items():
        cols["track_key"].append(keys.track_key(data.recording_key, tid))
        cols["recording_key"].append(data.recording_key)
        cols["track_class"].append(mode([o[1] for o in obs if o[1] is not None]))
        cols["track_frames"].append(len(obs))
        cols["track_first_ns"].append(min(o[0] for o in obs))
        cols["track_last_ns"].append(max(o[0] for o in obs))
        cols["track_min_distance_m"].append(min(o[2] for o in obs))
    return cols


SPEC = FactSpec(
    name="track",
    version=1,
    level="track",
    description="One row per track: class, length in frames, first and last time, nearest distance.",
    compute=compute,
    columns=(
        col("track_key", "text", "", "key (recording, track id)", "never empty", "derived"),
        col("recording_key", "text", "", "recording", "never empty", "dataset"),
        col("track_class", "text", "", "most frequent class", "no class in any label", "label"),
        col("track_frames", "int", "count", "frames with this track", "never empty", "label"),
        col("track_first_ns", "int", "ns", "time of the first label", "never empty", "label"),
        col("track_last_ns", "int", "ns", "time of the last label", "never empty", "label"),
        col("track_min_distance_m", "real", "m", "nearest distance on the ground", "never empty", "label"),
    ),
)
