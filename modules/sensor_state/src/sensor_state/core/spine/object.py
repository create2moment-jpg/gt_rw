"""Fact group `object`: one row per label, ignore regions included (kind='ignore'), nothing removed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sensor_state.core import keys
from sensor_state.core.common import col, frame_key_list, iter_objects, object_keys
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec


@dataclass(frozen=True)
class Params:
    unknown_label_kinds: list[str] = field(default_factory=lambda: ["auto"])  # these label kinds have placeholder values
    unknown_label_fields: list[str] = field(default_factory=lambda: ["occlusion", "truncation"])  # ... in these fields
    light_values: list[str] = field(default_factory=lambda: ["On", "Off"])  # any other light value is unknown


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    names = [c.name for c in SPEC.columns]
    cols: Columns = {n: [] for n in names}
    frame_keys = frame_key_list(data)
    object_keys_ = object_keys(data)  # stops on duplicates
    placeholder = data.info.label_kind in params.unknown_label_kinds
    hide_occlusion = placeholder and "occlusion" in params.unknown_label_fields
    hide_truncation = placeholder and "truncation" in params.unknown_label_fields

    def light(v: str | None) -> str | None:
        return v if v in params.light_values else None

    for key, (fi, b) in zip(object_keys_, iter_objects(data), strict=True):
        x, y, z = b.center
        has_track = b.track_id is not None
        row = {
            "object_key": key,
            "frame_key": frame_keys[fi],
            "recording_key": data.recording_key,
            "track_key": keys.track_key(data.recording_key, data.dataset.label_set, b.track_id) if b.track_id is not None and b.kind == "object" else None,
            "label_set": data.dataset.label_set,
            "track_id": str(b.track_id if has_track else b.instance_id),
            "key_source": "track" if has_track and b.kind == "object" else "instance",
            "kind": b.kind,
            "class": b.label_class,
            "source_class": b.source_class,
            "x_m": x,
            "y_m": y,
            "z_m": z,
            "length_m": b.size[0],
            "width_m": b.size[1],
            "height_m": b.size[2],
            "yaw_deg": math.degrees(b.yaw_rad),
            "distance_m": math.hypot(x, y),
            "bearing_deg": math.degrees(math.atan2(y, x)),
            "label_vx_m_s": b.velocity[0] if b.velocity else None,
            "label_vy_m_s": b.velocity[1] if b.velocity else None,
            "label_occlusion": None if hide_occlusion else b.occlusion,
            "label_truncation": None if hide_truncation else b.truncation,
            "brake_light": light(b.brake_light),
            "turn_left": light(b.turn_left),
            "turn_right": light(b.turn_right),
        }
        for n in names:
            cols[n].append(row[n])
    return cols


_LBL = "label"
_BOX = "label box, car coordinates at the label time"
_LIGHT = "On, Off; `Unsure`, `NotSet` and anything else are unknown"

SPEC = FactSpec(
    name="object",
    version=2,
    level="object",
    spine=True,
    description="One row per label box (objects and ignore regions) with its place, size and label attributes.",
    params=Params,
    compute=compute,
    columns=(
        col("object_key", "text", "", "key (frame, kind, track id or instance id)", "never empty", "derived"),
        col("frame_key", "text", "", "frame", "never empty", "derived"),
        col("recording_key", "text", "", "recording", "never empty", "dataset"),
        col("track_key", "text", "", "track", "no track id, or an ignore region", _LBL),
        col("label_set", "text", "", "label stream and version", "never empty", "dataset"),
        col("track_id", "text", "", "track id, or the instance id without one (see key_source)", "never empty", _LBL),
        col("key_source", "text", "", "track, instance: which id the object key was made from (instance when track_key is empty)", "never empty", "derived"),
        col("kind", "text", "", "object, ignore", "never empty", _LBL),
        col("class", "text", "", "class of the label set", "label has none", _LBL),
        col("source_class", "text", "", "original name, e.g. Van", "label has none", _LBL),
        col("x_m", "real", "m", f"centre forward, {_BOX}", "never empty", _LBL),
        col("y_m", "real", "m", f"centre left, {_BOX}", "never empty", _LBL),
        col("z_m", "real", "m", f"centre up, {_BOX}", "never empty", _LBL),
        col("length_m", "real", "m", "box length", "never empty", _LBL),
        col("width_m", "real", "m", "box width", "never empty", _LBL),
        col("height_m", "real", "m", "box height", "never empty", _LBL),
        col("yaw_deg", "real", "deg", "box heading, -180 to 180, left positive", "never empty", _LBL),
        col("distance_m", "real", "m", "distance of the centre on the ground", "never empty", "derived"),
        col("bearing_deg", "real", "deg", "0 = ahead, left positive", "never empty", "derived"),
        col("label_vx_m_s", "real", "m/s", "speed in the label, forward", "the label has no speed", _LBL),
        col("label_vy_m_s", "real", "m/s", "speed in the label, left", "the label has no speed", _LBL),
        col("label_occlusion", "real", "", "0-1", "label has none; unknown for automatic labels (placeholder)", _LBL, "B"),
        col("label_truncation", "real", "", "0-1", "label has none; unknown for automatic labels (placeholder)", _LBL, "B"),
        col("brake_light", "text", "", _LIGHT, "label says unsure or has none", _LBL),
        col("turn_left", "text", "", _LIGHT, "label says unsure or has none", _LBL),
        col("turn_right", "text", "", _LIGHT, "label says unsure or has none", _LBL),
    ),
)
