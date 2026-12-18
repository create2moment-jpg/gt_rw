"""Evidence schema v1: tables, columns, units and descriptions (single source for DDL, the schema API
and schemas/evidence_v1.md).

Conventions: continuous raw quantities (no buckets; brief §4), units in column names
(_m, _deg, _s, _hz, _m_s, _m_s2, _m_s3, _deg_s, _px, _dbsm), booleans as INTEGER 0/1, NULL = not available
(e.g. sensor columns without schema-1.2 point tensors). Ego frame: x forward, y left, z up.
Camera-dependent columns (``in_<camera>_fov``, ``in_<group>_fov``) are added per dataset from the cameras
of the bundles, so the schema stays config-agnostic (decision 0002).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    name: str
    type: str          # INTEGER | REAL | TEXT
    unit: str = ""
    description: str = ""


@dataclass(frozen=True)
class Table:
    name: str
    grain: str
    description: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    indexes: tuple[tuple[str, ...], ...] = ()
    kind: str = "table"          # table | view
    layer: str = ""              # dataset | model | evaluation | meta


def C(name, type_, unit="", desc=""):
    return Column(name, type_, unit, desc)


_GEOM = [
    C("x_m", "REAL", "m", "box centre x (forward), ego frame"),
    C("y_m", "REAL", "m", "box centre y (left), ego frame"),
    C("z_m", "REAL", "m", "box centre z (up), ego frame"),
    C("length_m", "REAL", "m", "box length (full extent)"),
    C("width_m", "REAL", "m", "box width"),
    C("height_m", "REAL", "m", "box height"),
    C("yaw_deg", "REAL", "deg", "heading about +z from +x, (-180, 180]"),
    C("distance_m", "REAL", "m", "BEV radial distance from the ego origin, hypot(x, y)"),
    C("azimuth_deg", "REAL", "deg", "atan2(y, x); positive = left of ego"),
    C("side", "TEXT", "", "'left' (y >= 0) or 'right' (y < 0)"),
    C("lateral_m", "REAL", "m", "signed lateral offset (= y_m, left positive)"),
    C("longitudinal_m", "REAL", "m", "signed longitudinal offset (= x_m, forward positive)"),
    C("vx_m_s", "REAL", "m/s", "velocity x (over ground, ego axes)"),
    C("vy_m_s", "REAL", "m/s", "velocity y (over ground, ego axes)"),
    C("speed_m_s", "REAL", "m/s", "hypot(vx, vy)"),
]

_EGO_CTX = [
    C("ego_speed_m_s", "REAL", "m/s", "ego speed of the frame (from ego poses)"),
    C("ego_accel_m_s2", "REAL", "m/s^2", "ego longitudinal acceleration of the frame"),
    C("ego_yaw_rate_deg_s", "REAL", "deg/s", "ego yaw rate of the frame (signed, left positive)"),
]

SCENE_STATE = Table(
    "scene_state", "one row per sequence", "Scene characteristics and reusable scene attributes (brief §3, §4 Scene).",
    (
        C("seq_id", "TEXT", "", "sequence id"),
        C("seq_name", "TEXT", "", "sequence name from the manifest (if any)"),
        C("num_frames", "INTEGER", "count", "frames in the dataset for this sequence"),
        C("duration_s", "REAL", "s", "last minus first timestamp"),
        C("mean_sampling_frequency_hz", "REAL", "Hz", "(num_frames - 1) / duration_s"),
        C("min_frame_interval_s", "REAL", "s", "smallest delta-t between consecutive frames"),
        C("max_frame_interval_s", "REAL", "s", "largest delta-t (dropped frames show here)"),
        C("ego_speed_mean_m_s", "REAL", "m/s", "mean ego speed"),
        C("ego_speed_max_m_s", "REAL", "m/s", "max ego speed"),
        C("ego_abs_accel_max_m_s2", "REAL", "m/s^2", "max |ego acceleration|"),
        C("ego_abs_yaw_rate_max_deg_s", "REAL", "deg/s", "max |ego yaw rate|"),
        C("ego_path_length_m", "REAL", "m", "driven distance (sum of BEV pose steps)"),
        C("gt_per_frame_mean", "REAL", "count", "mean non-ignored GT boxes per frame (object density)"),
        C("gt_per_frame_max", "INTEGER", "count", "max non-ignored GT boxes in a frame"),
        C("num_gt_tracks", "INTEGER", "count", "distinct GT track ids"),
        C("static_track_fraction", "REAL", "fraction", "GT tracks with mean speed < 0.5 m/s (parked/static proxy)"),
        C("ignore_boxes_per_frame_mean", "REAL", "count", "mean ignore boxes per frame"),
        C("manual_fraction", "REAL", "fraction", "share of GT boxes flagged manual"),
        C("metadata_json", "TEXT", "", "extra manifest keys of the sequence (weather, lighting, location ...) as JSON"),
    ), ("seq_id",), layer="dataset")

FRAME_STATE = Table(
    "frame_state", "one row per frame", "Timing, ego motion, counts and sensor characteristics per frame (brief §3, §4).",
    (
        C("seq_id", "TEXT", "", "sequence id"),
        C("frame_index", "INTEGER", "", "frame index (bundle)"),
        C("frame_pos", "INTEGER", "", "0-based position within the sequence"),
        C("timestamp_ns", "INTEGER", "ns", "frame timestamp"),
        C("timestamp_s", "REAL", "s", "timestamp_ns / 1e9"),
        C("frame_interval_s", "REAL", "s", "delta-t to the previous frame (NULL for the first)"),
        C("sampling_frequency_hz", "REAL", "Hz", "1 / frame_interval_s"),
        C("temporal_window_frames", "INTEGER", "count", "frames of history available (frame_pos + 1)"),
        C("temporal_window_seconds", "REAL", "s", "time since the first frame of the sequence"),
        C("ego_x_m", "REAL", "m", "ego position x (world)"),
        C("ego_y_m", "REAL", "m", "ego position y (world)"),
        C("ego_z_m", "REAL", "m", "ego position z (world)"),
        C("ego_yaw_deg", "REAL", "deg", "ego heading (world)"),
        C("ego_speed_m_s", "REAL", "m/s", "ego speed, central difference of poses"),
        C("ego_accel_m_s2", "REAL", "m/s^2", "d(speed)/dt"),
        C("ego_jerk_m_s3", "REAL", "m/s^3", "d(accel)/dt"),
        C("ego_yaw_rate_deg_s", "REAL", "deg/s", "d(yaw)/dt, left positive"),
        C("ego_pitch_rate_deg_s", "REAL", "deg/s", "d(pitch)/dt"),
        C("ego_roll_rate_deg_s", "REAL", "deg/s", "d(roll)/dt"),
        C("ego_lat_accel_m_s2", "REAL", "m/s^2", "speed * yaw rate (lateral acceleration)"),
        C("num_gt", "INTEGER", "count", "non-ignored GT boxes"),
        C("num_gt_ignored", "INTEGER", "count", "ignore boxes"),
        C("num_gt_manual", "INTEGER", "count", "GT boxes flagged manual"),
        C("num_cameras", "INTEGER", "count", "cameras with calibration in the frame"),
        C("num_camera_images", "INTEGER", "count", "cameras with an image file"),
        C("lidar_points_total", "INTEGER", "count", "lidar points in the frame (NULL without point tensors)"),
        C("radar_points_total", "INTEGER", "count", "radar points in the frame (NULL without point tensors)"),
        C("sensor_points_json", "TEXT", "", "per-sensor point counts {sensor_id: count} (NULL without point tensors)"),
        C("scene_hash", "TEXT", "", "sha256 of the frame's GT, ego pose, cameras and sensor tensors (identity check across runs)"),
    ), ("seq_id", "frame_index"), layer="dataset")

OBJECT_STATE_BASE = Table(
    "object_state", "one row per GT box per frame",
    "GT geometry, class, motion, visibility, occlusion, sensor evidence and temporal context (brief §3, §5).",
    (
        C("obj_key", "INTEGER", "", "surrogate key (stable within a dataset version)"),
        C("seq_id", "TEXT", "", "sequence id"),
        C("frame_index", "INTEGER", "", "frame index"),
        C("timestamp_s", "REAL", "s", "frame timestamp"),
        C("gt_id", "INTEGER", "", "GT box id within the frame (bundle id)"),
        C("track_id", "INTEGER", "", "GT track id (-1 none)"),
        C("class", "TEXT", "", "class name"),
        C("class_id", "INTEGER", "", "class index in the dataset class list"),
        *_GEOM,
        C("cams_visible", "INTEGER", "count", "cameras whose cylindrical projection of the box centre is valid (NULL without cameras)"),
        C("best_cam", "TEXT", "", "camera with the most box points in the image (ties: list order)"),
        C("best_cam_u_px", "REAL", "px", "centre u in best_cam"),
        C("best_cam_v_px", "REAL", "px", "centre v in best_cam"),
        C("truncation_fraction", "REAL", "fraction", "1 - max over cameras of the share of the 9 box points (centre + corners) inside the image"),
        C("occlusion_fraction", "REAL", "fraction", "geometric BEV proxy: share of the box's azimuth extent covered by closer GT boxes"),
        C("lidar_points_in_gt_box", "INTEGER", "count", "lidar points inside the 3D box (NULL without lidar tensors)"),
        C("radar_points_in_gt_box", "INTEGER", "count", "radar points inside the BEV box footprint (NULL without radar tensors)"),
        C("radar_rcs_mean_dbsm", "REAL", "dBsm", "mean RCS of the radar points in the box (needs an 'rcs' field)"),
        C("radar_doppler_residual_m_s", "REAL", "m/s", "mean |measured - expected radial velocity| of the radar points in the box (needs a radial velocity field)"),
        C("nearby_gt_count", "INTEGER", "count", "other non-ignored GT boxes within the density radius (manifest extraction.density_radius_m, default 10 m)"),
        C("nearest_gt_dist_m", "REAL", "m", "BEV distance to the nearest other non-ignored GT box"),
        *_EGO_CTX,
        C("track_age_s", "REAL", "s", "time since the first observation of this GT track"),
        C("track_age_frames", "INTEGER", "count", "observations of this GT track so far (1 = first)"),
        C("observation_gap_s", "REAL", "s", "time since the previous observation of this track (NULL for the first)"),
        C("post_occlusion", "INTEGER", "0/1", "visible now and not visible at the previous observation (recovery frame)"),
        C("visible", "INTEGER", "0/1", "cams_visible > 0 or lidar points > 0 (NULL when neither is known)"),
        C("manual", "INTEGER", "0/1", "manual label flag"),
        C("ignore", "INTEGER", "0/1", "ignore region (never matched; excluded from metrics)"),
    ), ("obj_key",), (("seq_id", "frame_index"), ("seq_id", "track_id"), ("class",), ("distance_m",)), layer="dataset")

TRACK_STATE = Table(
    "track_state", "one row per GT track", "Temporal history: age, gaps, occlusion episodes, recovery, motion (brief §3, §5).",
    (
        C("seq_id", "TEXT", "", "sequence id"),
        C("track_id", "INTEGER", "", "GT track id"),
        C("class", "TEXT", "", "majority class"),
        C("first_frame", "INTEGER", "", "first frame index"),
        C("last_frame", "INTEGER", "", "last frame index"),
        C("first_timestamp_s", "REAL", "s", ""),
        C("last_timestamp_s", "REAL", "s", ""),
        C("num_frames", "INTEGER", "count", "observations"),
        C("lifetime_frames", "INTEGER", "count", "sequence frames from first to last (inclusive)"),
        C("age_s", "REAL", "s", "last - first timestamp"),
        C("coverage_fraction", "REAL", "fraction", "num_frames / lifetime_frames"),
        C("num_gaps", "INTEGER", "count", "spans of missing observations inside the lifetime"),
        C("max_gap_frames", "INTEGER", "count", "longest span of missing observations"),
        C("observation_gap_s", "REAL", "s", "largest time between consecutive observations"),
        C("invisible_frames", "INTEGER", "count", "observations with visible = 0"),
        C("occlusion_episodes", "INTEGER", "count", "maximal runs of invisible observations"),
        C("longest_occlusion_s", "REAL", "s", "duration of the longest invisible run"),
        C("recovered_after_occlusion", "INTEGER", "0/1", "visible again after an occlusion episode"),
        C("enters_late", "INTEGER", "0/1", "first frame is after the sequence start"),
        C("leaves_early", "INTEGER", "0/1", "last frame is before the sequence end"),
        C("min_distance_m", "REAL", "m", ""),
        C("mean_distance_m", "REAL", "m", ""),
        C("max_distance_m", "REAL", "m", ""),
        C("mean_speed_m_s", "REAL", "m/s", ""),
        C("max_speed_m_s", "REAL", "m/s", ""),
        C("manual_fraction", "REAL", "fraction", "share of manual observations"),
    ), ("seq_id", "track_id"), layer="dataset")

MODEL = Table(
    "model", "one row per model (= bundle/run)", "Registered models and their provenance (brief §12).",
    (
        C("model_id", "TEXT", "", "run key (directory name); the run id in workbench deep links"),
        C("manifest_run_id", "TEXT", "", "run_id inside the bundle manifest"),
        C("source_path", "TEXT", "", "bundle directory at materialisation time"),
        C("created", "TEXT", "", "bundle creation time"),
        C("source_kind", "TEXT", "", "capture | synthetic"),
        C("capture_level", "TEXT", "", ""),
        C("bundle_schema_version", "TEXT", "", "artifact schema version of the bundle"),
        C("config_name", "TEXT", "", "model config (resolved profile)"),
        C("task_id", "TEXT", "", ""),
        C("head_type", "TEXT", "", ""),
        C("checkpoint", "TEXT", "", ""),
        C("checkpoint_sha256", "TEXT", "", ""),
        C("classes_json", "TEXT", "", "model class list"),
        C("content_sha256", "TEXT", "", "content hash of the bundle files read (prediction_version)"),
        C("num_frames", "INTEGER", "count", "frames covered"),
        C("num_predictions", "INTEGER", "count", "decoded predictions stored"),
        C("is_gt_source", "INTEGER", "0/1", "this bundle supplied the dataset's GT/scene state"),
    ), ("model_id",), layer="model")

MODEL_FRAME = Table(
    "model_frame", "one row per model x frame", "Frame coverage of each model (populations are intersected over compared models).",
    (
        C("model_id", "TEXT"), C("seq_id", "TEXT"), C("frame_index", "INTEGER"),
        C("num_predictions", "INTEGER", "count", "decoded predictions in the frame"),
    ), ("model_id", "seq_id", "frame_index"), layer="model")

PREDICTION_BASE = Table(
    "prediction", "one row per decoded prediction", "Structured model outputs, retained after evaluation (brief §3, §6).",
    (
        C("pred_key", "INTEGER", "", "surrogate key"),
        C("model_id", "TEXT", "", ""),
        C("seq_id", "TEXT", "", ""),
        C("frame_index", "INTEGER", "", ""),
        C("timestamp_s", "REAL", "s", ""),
        C("det_id", "INTEGER", "", "detection id within the frame (bundle id)"),
        C("query_slot", "INTEGER", "", "decoder query slot"),
        C("slot_kind", "TEXT", "", "learned | memory | radar | other (resolved profile)"),
        C("class", "TEXT", "", "predicted class name"),
        C("class_id", "INTEGER", "", "predicted class index mapped to the dataset class list (-1 unknown)"),
        C("score", "REAL", "", "confidence"),
        *_GEOM,
        C("track_id", "INTEGER", "", "predicted track id (-1 none)"),
        C("cams_visible", "INTEGER", "count", "cameras where the predicted centre projects validly"),
        C("lidar_points_in_pred_box", "INTEGER", "count", "lidar points in the predicted 3D box (score >= pred_evidence_min_score; else NULL)"),
        C("radar_points_in_pred_box", "INTEGER", "count", "radar points in the predicted BEV box (as above)"),
        C("in_ignore_region", "INTEGER", "0/1", "centre inside an ignore box"),
    ), ("pred_key",), (("model_id", "seq_id", "frame_index"), ("model_id", "seq_id", "track_id")), layer="model")

MATCH_CONFIG = Table(
    "match_config", "one row per matching configuration", "Versioned matching configurations (brief §6).",
    (
        C("match_config_id", "TEXT", "", "<strategy>-d<dist>-s<score>-<ca|cag>"),
        C("strategy", "TEXT", "", "greedy_center_bev (mirrors the reference _match_boxes)"),
        C("dist_thr_m", "REAL", "m", "TP iff BEV centre distance < this"),
        C("score_thr", "REAL", "", "predictions below are BELOW"),
        C("class_aware", "INTEGER", "0/1", "same-class matching only"),
        C("matcher_version", "TEXT", "", ""),
        C("params_json", "TEXT", "", "full configuration as JSON"),
    ), ("match_config_id",), layer="evaluation")

MATCH = Table(
    "match", "one row per prediction and per GT box per (model, match config)",
    "Persisted frame-level matching with status and cost, not only a boolean (brief §6).",
    (
        C("match_config_id", "TEXT"), C("model_id", "TEXT"), C("seq_id", "TEXT"), C("frame_index", "INTEGER"),
        C("pred_key", "INTEGER", "", "prediction (NULL for FN/IGNORED rows)"),
        C("obj_key", "INTEGER", "", "matched GT (TP) or the GT of an FN/IGNORED row"),
        C("status", "TEXT", "", "TP | FP | BELOW (predictions); FN | IGNORED (GT)"),
        C("dist_m", "REAL", "m", "matching cost: BEV centre distance of the pair (TP)"),
        C("nearest_obj_key", "INTEGER", "", "FP/BELOW: nearest non-ignored GT of any class"),
        C("nearest_dist_m", "REAL", "m", "distance to nearest_obj_key"),
    ), (), (("match_config_id", "model_id", "seq_id", "frame_index"), ("pred_key",), ("obj_key",)), layer="evaluation")

EVALUATION_RECORD = Table(
    "evaluation_record", "one row per TP pair, FP prediction and FN GT per (model, match config)",
    "Canonical comparison records: the single source of headline metrics and diagnostics (brief §3, §15).",
    (
        C("eval_key", "INTEGER", "", "surrogate key"),
        C("match_config_id", "TEXT"), C("model_id", "TEXT"), C("seq_id", "TEXT"), C("frame_index", "INTEGER"),
        C("timestamp_s", "REAL", "s", ""),
        C("status", "TEXT", "", "TP | FP | FN"),
        C("obj_key", "INTEGER", "", "GT (TP, FN)"),
        C("gt_id", "INTEGER", "", ""),
        C("gt_track_id", "INTEGER", "", ""),
        C("pred_key", "INTEGER", "", "prediction (TP, FP)"),
        C("det_id", "INTEGER", "", ""),
        C("pred_track_id", "INTEGER", "", ""),
        C("class", "TEXT", "", "GT class (TP, FN) or predicted class (FP)"),
        C("pred_class", "TEXT", "", "predicted class (TP, FP)"),
        C("score", "REAL", "", "prediction score (TP, FP)"),
        C("distance_m", "REAL", "m", "GT distance (TP, FN) or prediction distance (FP)"),
        C("loc_err_m", "REAL", "m", "TP: BEV centre error (mATE definition, DD-07 §5.1)"),
        C("loc_err_3d_m", "REAL", "m", "TP: 3D centre error"),
        C("vel_err_m_s", "REAL", "m/s", "TP: L2 velocity error (mAVE definition)"),
        C("yaw_err_deg", "REAL", "deg", "TP: |wrapped yaw difference| in [0, 180] (mAOE definition)"),
        C("size_err", "REAL", "", "TP: 1 - aligned 3D IoU of the sizes (mASE definition)"),
        C("iou_bev", "REAL", "", "TP: rotated BEV IoU"),
        C("id_switch", "INTEGER", "0/1", "TP: the GT track was last matched to a different predicted track (tracks.py semantics)"),
        C("nearest_gt_dist_m", "REAL", "m", "FP: distance to the nearest non-ignored GT"),
        C("nearest_gt_class", "TEXT", "", "FP: class of that GT"),
        C("in_ignore_region", "INTEGER", "0/1", "FP: centre inside an ignore box"),
    ), ("eval_key",), (("match_config_id", "model_id", "status"), ("obj_key",), ("pred_key",)), layer="evaluation")

FP_FORENSICS = Table(
    "fp_forensics", "one row per FP evaluation record",
    "FP categories (instantaneous / persistent / ghost_track / duplicate), hypotheses and context (brief §7, §8).",
    (
        C("eval_key", "INTEGER", "", "evaluation_record key"),
        C("match_config_id", "TEXT"), C("model_id", "TEXT"), C("seq_id", "TEXT"), C("frame_index", "INTEGER"),
        C("pred_key", "INTEGER"), C("det_id", "INTEGER"), C("pred_track_id", "INTEGER"),
        C("class", "TEXT", "", "predicted class"),
        C("score", "REAL"),
        C("category", "TEXT", "", "duplicate > ghost_track > persistent > instantaneous (first that applies)"),
        C("hypotheses", "TEXT", "", "comma-separated FP hypothesis codes (hypotheses.py rules)"),
        C("hyp_duplicate", "INTEGER", "0/1"), C("hyp_localization", "INTEGER", "0/1"),
        C("hyp_class_confusion", "INTEGER", "0/1"), C("hyp_background", "INTEGER", "0/1"),
        C("hyp_temporal_carryover", "INTEGER", "0/1"), C("hyp_fov_border", "INTEGER", "0/1"),
        C("hyp_late_layer_rise", "INTEGER", "0/1"), C("hyp_ignore_region", "INTEGER", "0/1"),
        C("chain_kind", "TEXT", "", "track (predicted track id) | spatial (same-class FP chain without track ids)"),
        C("chain_id", "INTEGER", "", "track id, or a spatial chain number"),
        C("fp_run_frames", "INTEGER", "count", "length of the consecutive FP run containing this FP"),
        C("fp_run_position", "INTEGER", "", "1-based position within that run (persistence so far)"),
        C("track_lifetime_frames", "INTEGER", "count", "frames the predicted track/chain is present (score >= score_thr)"),
        C("track_lifetime_s", "REAL", "s", ""),
        C("track_tp_frames", "INTEGER", "count", "frames the track is TP"),
        C("track_fp_frames", "INTEGER", "count", "frames the track is FP"),
        C("track_max_score", "REAL", "", ""),
        C("track_mean_score", "REAL", "", ""),
        C("score_delta_prev", "REAL", "", "score change since the previous frame of the chain (confidence trajectory)"),
        C("slot_kind", "TEXT"),
        C("distance_m", "REAL", "m"), C("azimuth_deg", "REAL", "deg"), C("side", "TEXT"),
        C("cams_visible", "INTEGER", "count"),
        C("lidar_points_in_pred_box", "INTEGER", "count"), C("radar_points_in_pred_box", "INTEGER", "count"),
        C("sensor_disagreement", "INTEGER", "0/1", "camera-visible XOR lidar points > 0; without lidar (1v5r) the radar points in the box; NULL without either"),
        C("nearby_gt_count", "INTEGER", "count", "non-ignored GT within the density radius of the FP"),
        C("nearest_gt_dist_m", "REAL", "m"), C("nearest_gt_class", "TEXT"),
        C("in_ignore_region", "INTEGER", "0/1"),
        *_EGO_CTX,
        C("frame_interval_s", "REAL", "s"),
    ), ("eval_key",), (("match_config_id", "model_id", "category"),), layer="evaluation")

FP_SIGNATURE = Table(
    "fp_signature", "one row per FP evaluation record per (model, match config), when materialised with --signatures",
    "FP trace signatures (features/fp_population.md): ranked backtrace factors and key measured values per FP, plus "
    "the FP cluster it belongs to. Computed by the FP backtrace (light traces with sensor evidence) with the match "
    "config's distance/score thresholds. Join: eval_key -> evaluation_record / fp_forensics, pred_key -> prediction, "
    "(seq_id, frame_index) -> frame_state.",
    (
        C("eval_key", "INTEGER", "", "evaluation_record key of the FP"),
        C("match_config_id", "TEXT"), C("model_id", "TEXT"), C("seq_id", "TEXT"), C("frame_index", "INTEGER"),
        C("pred_key", "INTEGER"), C("det_id", "INTEGER"), C("query_slot", "INTEGER"),
        C("signature_version", "TEXT", "", "trace signature version (explain/signature.py SIGNATURE_VERSION)"),
        C("kind", "TEXT", "", "measured | hypothesis (kind of the top factor)"),
        C("explain_captured", "INTEGER", "0/1", "the frame has schema-1.3 explain tensors (else hypothesis-only signature)"),
        C("trace_status", "TEXT", "", "status the backtrace's own matching gives the detection (FP expected)"),
        C("top_factor", "TEXT", "", "rank-1 factor code (radar_driven, duplicate, memory_carryover, ...)"),
        C("top_weight", "REAL", "", "its weight (comparable within one trace only)"),
        C("top_basis", "TEXT", "", "ablation | contribution | matching | tensor | rule"),
        C("factor_2", "TEXT"), C("factor_2_weight", "REAL"), C("factor_3", "TEXT"), C("factor_3_weight", "REAL"),
        C("factors_json", "TEXT", "", "up to 8 ranked factors [{code, weight, weight_norm, kind, basis}]"),
        C("dominant_sensor", "TEXT", "", "camera | lidar | radar with the largest share"),
        C("dominant_share", "REAL", "fraction", "its share"),
        C("sensor_share_source", "TEXT", "", "ablation (measured) | contribution (measured) | norm_excess (hypothesis)"),
        C("camera_share", "REAL", "fraction"), C("lidar_share", "REAL", "fraction"), C("radar_share", "REAL", "fraction"),
        C("camera_ablation_drop", "REAL", "", "score drop when camera maps are removed for this slot (x.ablate_score)"),
        C("lidar_ablation_drop", "REAL", ""), C("radar_ablation_drop", "REAL", ""),
        C("match_margin", "REAL", "", "Hungarian cost of this slot minus the winner's for the nearest GT (NULL beyond 8 m)"),
        C("match_decided_by", "TEXT", "", "box | label | bias: the term group that decided the margin"),
        C("match_self_won", "INTEGER", "0/1"), C("never_assigned", "INTEGER", "0/1", "never assigned a GT at any layer (trained as background)"),
        C("logit_margin_to_thr", "REAL", "logit", "final logit minus logit(score threshold)"),
        C("rank", "INTEGER", "", "rank of the final score among all slots (0 = best)"),
        C("rank_margin_to_k", "INTEGER", "", "places inside the top-k cut"),
        C("class_margin", "REAL", "logit", "top-2 logit difference"),
        C("slot_group", "TEXT", "", "radar | learned | memory | ... (manifest slot groups)"),
        C("is_memory", "INTEGER", "0/1"),
        C("kept_by_boost", "INTEGER", "0/1", "kept in memory for the next frame only by the active-track boost"),
        C("ancestor_kept_by_boost", "INTEGER", "0/1", "memory slots: an ancestor in the last 3 frames was kept only by the boost"),
        C("lineage_gt_lost", "INTEGER", "0/1", "memory slots: the lineage matched a GT earlier and lost it"),
        C("cross_layer", "INTEGER", "", "first layer of the final run above the score threshold"),
        C("sattn_share", "REAL", "fraction", "self-attention share of the update at the crossing layer"),
        C("nearest_same_gt_dist_m", "REAL", "m", "nearest non-ignored same-class GT"),
        C("lidar_points_in_box", "INTEGER", "count"), C("radar_points_in_box", "INTEGER", "count"),
        C("points_in_box_json", "TEXT", "", "points per sensor in the box {sensor_id: count}"),
        C("track_lifetime_frames", "INTEGER", "count", "frames the predicted track is present (score >= threshold)"),
        C("cluster_id", "TEXT", "", "FP cluster (explain/similarity.py; per model and match config)"),
        C("cluster_label", "TEXT"), C("cluster_rank", "INTEGER", "", "1 = largest cluster"),
        C("cluster_size", "INTEGER", "count"),
        C("planted_cause", "TEXT", "", "synthetic runs: planted FP cause"),
        C("signature_json", "TEXT", "", "the full signature"),
    ), ("eval_key",), (("match_config_id", "model_id", "cluster_id"), ("pred_key",)), layer="evaluation")

STAGE_CACHE = Table(
    "stage_cache", "one row per materialised stage", "Content/version cache keys of the materialised stages (brief §12).",
    (
        C("stage", "TEXT", "", "dataset | pred:<model> | eval:<model>:<match_config> | sig:<model>:<match_config>"),
        C("kind", "TEXT"), C("fingerprint", "TEXT", "", "sha256 of the stage inputs and versions"),
        C("computed_at", "TEXT"), C("rows", "INTEGER", "count"), C("details_json", "TEXT"),
    ), ("stage",), layer="meta")

PROVENANCE = Table(
    "provenance", "key/value", "Dataset manifest fields (JSON values) for SQL access to lineage.",
    (C("key", "TEXT"), C("value_json", "TEXT")), ("key",), layer="meta")

STATIC_TABLES = (SCENE_STATE, FRAME_STATE, OBJECT_STATE_BASE, TRACK_STATE, MODEL, MODEL_FRAME, PREDICTION_BASE,
                 MATCH_CONFIG, MATCH, EVALUATION_RECORD, FP_FORENSICS, FP_SIGNATURE, STAGE_CACHE, PROVENANCE)
# Tables added after evidence schema 1.0.0 (additive): an older store without them stays valid until it is
# materialised again (CREATE TABLE IF NOT EXISTS adds them; dataset fingerprints are unchanged).
OPTIONAL_TABLES = ("fp_signature",)

# Object-state columns that exist on the prediction side under the same name/meaning (pred_as_object view).
PRED_AS_OBJECT_SHARED = ("seq_id", "frame_index", "timestamp_s", "class", "class_id", "x_m", "y_m", "z_m", "length_m",
                         "width_m", "height_m", "yaw_deg", "distance_m", "azimuth_deg", "side", "lateral_m",
                         "longitudinal_m", "vx_m_s", "vy_m_s", "speed_m_s", "cams_visible")


def sanitize(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]", "_", name.lower())
    return s if re.match(r"^[a-z_]", s) else "c_" + s


def camera_columns(camera_ids: list[str]) -> list[Column]:
    """in_<cam>_fov per camera, plus in_<group>_fov for prefixes shared by >= 2 cameras (tv_front, tv_left -> tv)."""
    cols = [C(f"in_{sanitize(c)}_fov", "INTEGER", "0/1", f"box centre projects validly into camera {c} (cylindrical model)")
            for c in camera_ids]
    for g, members in camera_groups(camera_ids).items():
        cols.append(C(f"in_{sanitize(g)}_fov", "INTEGER", "0/1", f"in the FoV of any of {', '.join(members)}"))
    return cols


def camera_groups(camera_ids: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for c in camera_ids:
        if "_" in c:
            groups.setdefault(c.split("_", 1)[0], []).append(c)
    ids = {sanitize(c) for c in camera_ids}
    return {g: m for g, m in groups.items() if len(m) >= 2 and sanitize(g) not in ids}


@dataclass
class DatasetSchema:
    """The concrete schema of one dataset version (static tables + camera columns)."""
    camera_ids: list[str] = field(default_factory=list)

    def tables(self) -> list[Table]:
        cams = tuple(camera_columns(self.camera_ids))
        out = [self._with_cams(t, cams) for t in STATIC_TABLES]
        out.extend(self.views())
        return out

    @staticmethod
    def _with_cams(t: Table, cams: tuple) -> Table:
        if t.name not in ("object_state", "prediction"):
            return t
        cols = list(t.columns)  # camera flags go right after cams_visible
        i = [c.name for c in cols].index("cams_visible") + 1
        cols[i:i] = cams
        return Table(t.name, t.grain, t.description, tuple(cols), t.primary_key, t.indexes, t.kind, t.layer)

    def table(self, name: str) -> Table:
        for t in self.tables():
            if t.name == name:
                return t
        raise KeyError(name)

    def views(self) -> list[Table]:
        cams = camera_columns(self.camera_ids)
        obj = self._with_cams(self._static("object_state"), tuple(cams))
        ev = self._static("evaluation_record")
        shared = list(PRED_AS_OBJECT_SHARED) + [c.name for c in cams]
        pao_cols = [C("pred_key", "INTEGER"), C("model_id", "TEXT"), C("det_id", "INTEGER"), C("score", "REAL"),
                    C("pred_track_id", "INTEGER"), C("slot_kind", "TEXT")]
        pao_cols += [c for name in shared for c in obj.columns if c.name == name]
        pao_cols += [C("lidar_points_in_gt_box", "INTEGER", "count", "= prediction.lidar_points_in_pred_box"),
                     C("radar_points_in_gt_box", "INTEGER", "count", "= prediction.radar_points_in_pred_box"),
                     *_EGO_CTX, C("ignore", "INTEGER", "0/1", "always 0"),
                     C("in_ignore_region", "INTEGER", "0/1")]
        obj_names = {c.name for c in obj.columns}
        gt_eval_cols = list(obj.columns) + [c for c in ev.columns if c.name not in obj_names]
        return [
            Table("pred_as_object", "one row per prediction",
                  "Predictions in the object_state vocabulary, so a cohort predicate can be applied to FPs "
                  "(columns with GT-only meaning are absent).", tuple(pao_cols), kind="view", layer="evaluation"),
            Table("gt_eval", "one row per GT evaluation record (TP/FN)",
                  "evaluation_record (status TP/FN) joined with object_state: recall per any object population.",
                  tuple(gt_eval_cols), kind="view", layer="evaluation"),
        ]

    def _static(self, name: str) -> Table:
        for t in STATIC_TABLES:
            if t.name == name:
                return t
        raise KeyError(name)

    # ---- DDL
    def ddl(self) -> list[str]:
        out = []
        for t in self.tables():
            if t.kind != "table":
                continue
            cols = ", ".join(f'"{c.name}" {c.type}' for c in t.columns)
            pk = f", PRIMARY KEY ({', '.join(t.primary_key)})" if t.primary_key else ""
            out.append(f'CREATE TABLE IF NOT EXISTS "{t.name}" ({cols}{pk})')
            for ix in t.indexes:
                out.append(f'CREATE INDEX IF NOT EXISTS "ix_{t.name}_{"_".join(ix)}" ON "{t.name}" ({", ".join(ix)})')
        out.extend(self.view_ddl())
        return out

    def view_ddl(self) -> list[str]:
        cams = [c.name for c in camera_columns(self.camera_ids)]
        shared = [c for c in PRED_AS_OBJECT_SHARED] + cams
        sel = ", ".join(f'p."{c}"' for c in shared)
        pao = ('CREATE VIEW IF NOT EXISTS pred_as_object AS SELECT p.pred_key, p.model_id, p.det_id, p.score, '
               f'p.track_id AS pred_track_id, p.slot_kind, {sel}, '
               'p.lidar_points_in_pred_box AS lidar_points_in_gt_box, p.radar_points_in_pred_box AS radar_points_in_gt_box, '
               'f.ego_speed_m_s, f.ego_accel_m_s2, f.ego_yaw_rate_deg_s, 0 AS "ignore", p.in_ignore_region '
               'FROM prediction p LEFT JOIN frame_state f ON f.seq_id = p.seq_id AND f.frame_index = p.frame_index')
        obj = self.table("object_state")
        obj_names = [c.name for c in obj.columns]
        ev_extra = [c.name for c in self._static("evaluation_record").columns if c.name not in set(obj_names)]
        ge = ('CREATE VIEW IF NOT EXISTS gt_eval AS SELECT '
              + ", ".join(f'o."{c}"' for c in obj_names) + ", " + ", ".join(f'e."{c}"' for c in ev_extra)
              + " FROM evaluation_record e JOIN object_state o ON o.obj_key = e.obj_key WHERE e.status IN ('TP', 'FN')")
        return [pao, ge]

    def describe(self) -> list[dict]:
        return [{"name": t.name, "kind": t.kind, "layer": t.layer, "grain": t.grain, "description": t.description,
                 "primary_key": list(t.primary_key),
                 "columns": [{"name": c.name, "type": c.type, "unit": c.unit, "description": c.description}
                             for c in t.columns]} for t in self.tables()]

    def markdown(self) -> str:
        lines = []
        for t in self.tables():
            lines.append(f"### `{t.name}` ({t.kind}, {t.grain})\n")
            lines.append(t.description + "\n")
            if t.primary_key:
                lines.append(f"Primary key: `{', '.join(t.primary_key)}`.\n")
            lines.append("| Column | Type | Unit | Meaning |")
            lines.append("|---|---|---|---|")
            for c in t.columns:
                lines.append(f"| `{c.name}` | {c.type} | {c.unit} | {c.description.replace('|', chr(92) + '|')} |")
            lines.append("")
        return "\n".join(lines)
