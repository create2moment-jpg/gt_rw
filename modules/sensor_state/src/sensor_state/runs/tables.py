"""The tables of runs and match sets (MODULE_INTERFACE section 5). They are written through the same store port as the
fact tables, so each one is declared like a fact group (name, columns, key) but is made by ``add-run`` or ``match``,
never by a fact: they are not found by ``facts.discover()``.

Columns that are the same for every row of a unit (``run_id``, ``match_set_id``) are not stored in the files, so that
the files of a recording stay valid when a run grows (more recordings later); the views add them (``views.py``).
"""

from __future__ import annotations

from sensor_state.core.common import STATUS_RULE, col
from sensor_state.core.context import Context
from sensor_state.core.spec import Column, FactSpec

PREDICTION_VERSION = 1
MATCH_TABLES_VERSION = 2  # 2: pred_heading_to_path_deg; the default lowest score with path facts is the lowest stored score


def _never_compute(_: Context):  # pragma: no cover - the tables are written by commands
    raise RuntimeError("this table is made by a command, not by a fact")


def _spec(name: str, key: str, level: str, description: str, columns: tuple[Column, ...], version: int) -> FactSpec:
    return FactSpec(name=name, version=version, level=level, description=description, columns=columns,
                    compute=_never_compute, key=key)


def _status(name: str, meaning: str, values: str) -> Column:
    return col(name, "text", "", f"{meaning} ({values})", STATUS_RULE, "derived")


_PRED = "prediction of the model"

PREDICTION = _spec("prediction", "prediction_key", "prediction",
    "One row per saved box of the model. No label and no path information (DR-08).",
    (
        col("prediction_key", "text", "", "key: run family, recording, prediction time, number in the frame", "never empty", "derived"),
        col("recording_key", "text", "", "recording (split hash)", "never empty", "source"),
        col("prediction_time_ns", "int", "ns", "time of the model output (camera time)", "never empty", "source"),
        col("pred_index", "int", "", "number in its frame: by score (highest first), then x, then y", "never empty", "derived"),
        col("score", "real", "", "score of the box", "never empty", "source"),
        col("pred_class", "text", "", "class, as the module names it (class map of the reader)", "never empty", "source"),
        col("pred_source_class", "text", "", "class as the source named it", "never empty", "source"),
        col("pred_x_m", "real", "m", f"centre forward, {_PRED}", "never empty", "source"),
        col("pred_y_m", "real", "m", f"centre left, {_PRED}", "never empty", "source"),
        col("pred_z_m", "real", "m", f"centre up, {_PRED}", "never empty", "source"),
        col("pred_length_m", "real", "m", "box length", "never empty", "source"),
        col("pred_width_m", "real", "m", "box width", "never empty", "source"),
        col("pred_height_m", "real", "m", "box height", "never empty", "source"),
        col("pred_yaw_deg", "real", "deg", "box heading, -180 to 180, left positive", "the quaternion is not a rotation", "source"),
        col("pred_vx_m_s", "real", "m/s", "speed forward as the model gives it (absolute velocity in car axes)", "the source has none", "source", "B"),
        col("pred_vy_m_s", "real", "m/s", "speed left", "the source has none", "source", "B"),
        col("pred_track_id", "int", "", "number given by the model (not unique over the recording)", "the source has none", "source"),
        col("pred_distance_m", "real", "m", "distance of the centre on the ground", "never empty", "derived"),
    ), PREDICTION_VERSION)

PREDICTION_FRAME = _spec("prediction_frame", "recording_key", "recording",
    "One row per frame the model evaluated, empty ones included (primary data of the run).",
    (
        col("recording_key", "text", "", "recording (split hash)", "never empty", "source"),
        col("prediction_time_ns", "int", "ns", "time of the model output", "never empty", "source"),
        col("frame_number", "int", "", "the model's own frame number", "the source has none", "source"),
        col("n_predictions", "int", "count", "boxes stored for this frame (0 = evaluated, nothing above the score limit)", "never empty", "derived"),
    ), PREDICTION_VERSION)

RUN_FRAME = _spec("run_frame", "recording_key", "recording",
    "Link of every evaluated frame of the run to a frame of the dataset version. A labelled frame without a row here was "
    "not evaluated by the model: its objects are not misses.",
    (
        col("recording_key", "text", "", "recording (split hash)", "never empty", "source"),
        col("prediction_time_ns", "int", "ns", "time of the model output", "never empty", "source"),
        col("frame_key", "text", "", "linked frame of the dataset version", "no frame within the link window", "derived"),
        col("link_offset_ms", "real", "ms", "frame time minus prediction time", "no frame found", "derived"),
        _status("link_status", "result of the link", "ok, no_frame, not_labelled"),
        col("n_predictions", "int", "count", "boxes of the run in this frame", "never empty", "derived"),
    ), MATCH_TABLES_VERSION)

MATCH = _spec("match", "recording_key", "recording",
    "One row per label of an evaluated frame and per box without a label, for every rule. The pairs were made once at the "
    "lowest score stored; the score limit of the rule only sets the result.",
    (
        col("rule_id", "text", "", "rule", "never empty", "derived"),
        col("recording_key", "text", "", "recording (split hash)", "never empty", "derived"),
        col("frame_key", "text", "", "frame of the dataset version", "never empty", "derived"),
        col("object_key", "text", "", "label; empty for boxes without a label", "no label", "derived"),
        col("prediction_key", "text", "", "box; empty for misses", "no box", "derived"),
        _status("result", "what happened to the object or box", "hit, miss, false, below_score, ignored, not_supported, outside_range"),
        col("score", "real", "", "score of the box", "miss", "derived"),
        col("match_distance_m", "real", "m", "centre distance on the ground of the pair", "no pair", "derived"),
        col("x_error_m", "real", "m", "prediction minus label", "no pair", "derived"),
        col("y_error_m", "real", "m", "prediction minus label", "no pair", "derived"),
        col("speed_error_m_s", "real", "m/s", "difference of the absolute speeds, prediction minus label", "no pair, or a speed is unknown", "derived", "B"),
        col("vx_error_m_s", "real", "m/s", "forward speed, prediction minus label", "same", "derived", "B"),
        col("vy_error_m_s", "real", "m/s", "sideways speed, prediction minus label", "same", "derived", "B"),
        col("yaw_error_deg", "real", "deg", "heading, prediction minus label, signed, -180 to 180 (measures use the absolute value)", "no pair, or a heading is unknown", "derived"),
        col("length_error_m", "real", "m", "prediction minus label", "no pair", "derived"),
    ), MATCH_TABLES_VERSION)

PREDICTION_PATH = _spec("prediction_path", "prediction_key", "prediction",
    "Path facts of the boxes of a match set: where the box stands against the path ego drove (DR-29). Part of the match "
    "set because the path belongs to the dataset version, not to the run.",
    (
        col("prediction_key", "text", "", "box", "never empty", "derived"),
        _status("pred_path_status", "reason for empty path values", "ok, out_of_path, no_sensor, not_computed"),
        col("pred_path_offset_m", "real", "m", "sideways distance of the box centre to the path ego drove, left positive (estimate)", "see status", "derived", "B"),
        col("pred_path_distance_m", "real", "m", "arc length of the box minus arc length of ego at the frame; negative = behind", "see status", "derived", "B"),
        col("pred_path_beyond_m", "real", "m", "0 = on the driven path; > 0 = metres beyond its end (extension)", "see status", "derived", "C"),
        col("pred_road_place", "text", "", "lane, across, beside: as road_place of the labels", "see status", "derived", "B"),
        col("pred_lane_rel", "int", "", "lane estimate as lane_rel of the labels; only where pred_road_place is lane", "see status", "derived", "B"),
        col("pred_in_ego_path", "bool", "", "the box reaches into the strip one lane wide around the driven path", "see status", "derived", "B"),
        col("pred_heading_to_path_deg", "real", "deg", "box heading minus path direction at the nearest point, -180 to 180 (as heading_to_path_deg of the labels)", "see status", "derived", "B"),
    ), MATCH_TABLES_VERSION)

SPECS = {s.name: s for s in (PREDICTION, PREDICTION_FRAME, RUN_FRAME, MATCH, PREDICTION_PATH)}
