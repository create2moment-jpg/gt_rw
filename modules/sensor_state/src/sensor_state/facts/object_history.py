"""Fact group `object_history`: not calculated yet. Rows are written with empty values and status `not_computed`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sensor_state.core.model import RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._common import col, not_computed, object_key_col, status_col

_NB = "not calculated yet"


def compute(data: RecordingData, inputs: Mapping[str, Columns], params: Any) -> Columns:
    return not_computed(SPEC, data, inputs, "history_status")


SPEC = FactSpec(
    name="object_history",
    version=1,
    level="object",
    description="Age of the track and whether evidence came back. Not calculated yet.",
    needs=("object",),
    compute=compute,
    columns=(
        object_key_col(),
        status_col("history_status", "reason for empty history values"),
        col("track_age_s", "real", "s", "since the first label", _NB, "track", computed=False),
        col("track_gap_s", "real", "s", "since the previous label", _NB, "track", computed=False),
        col("seen_by", "text", "", "radar+lidar, radar, lidar, none; unknown if one sensor is missing", _NB, "radar, lidar", computed=False),
        col("seen_again", "bool", "", "evidence has returned after at least one frame without any", _NB, "radar, lidar", computed=False),
        col("seen_again_s", "real", "s", "time since then; empty if never", _NB, "radar, lidar", computed=False),
    ),
)
