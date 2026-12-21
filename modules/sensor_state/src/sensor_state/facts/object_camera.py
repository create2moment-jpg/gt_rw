"""Fact group `object_camera`: not calculated yet. Rows are written with empty values and status `not_computed`."""

from __future__ import annotations

from sensor_state.core.common import col, not_computed, object_key_col, status_col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec

_NB = "not calculated yet"


def compute(ctx: Context) -> Columns:
    return not_computed(SPEC, ctx, "camera_status")


SPEC = FactSpec(
    name="object_camera",
    version=1,
    level="object",
    description="Which cameras see each object. Not calculated yet.",
    needs=("object",),
    compute=compute,
    sensors=("camera",),
    columns=(
        object_key_col(),
        status_col("camera_status", "reason for empty camera values"),
        col("cameras_in_view", "int", "count", "cameras whose image contains the centre", _NB, "calibration", computed=False),
        col("best_camera", "text", "", "camera that sees most of the object", _NB, "calibration", computed=False),
        col("outside_image_share", "real", "", "0-1, share of the box outside every image", _NB, "calibration", computed=False),
    ),
)
