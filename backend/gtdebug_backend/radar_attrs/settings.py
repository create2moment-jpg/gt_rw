"""Setting declarations of the radar attribute analysis (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/radar_attrs (radar attribute analysis, W40)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, **kw}


SETTINGS: list[dict] = [
    _s("radar_attrs.workers", "int", 4, "Radar attribute workers", "Worker processes of the radar attribute analysis "
       "(one sequence per unit; also bounded by server.process_workers).", min=1, max=64, locked=True),
    _s("radar_attrs.points_per_group", "int", 6000, "Point sample per group", "Radar points kept per context group "
       "(TP / FP / FN / background ...), per sequence and again over the whole run, for the point-level histograms; bounds the stored result.",
       min=200, max=200000),
    _s("radar_attrs.max_box_rows", "int", 5000, "Box rows per group", "Most box rows kept per group, per sequence and "
       "again over the whole run (the per-box feature table the separability and presets work on); a uniform random subset above it.", min=100, max=100000),
    _s("radar_attrs.output_points", "int", 1000, "Scatter points per group", "Points / boxes per group sent to the "
       "browser for the scatter plots (click to open the frame).", min=100, max=20000),
    _s("radar_attrs.bg_points_per_frame", "int", 2000, "Background points per frame", "Radar points sampled per frame "
       "from outside every box (near the road) as the background group.", min=0, max=100000),
    _s("radar_attrs.frame_stride_bg", "int", 3, "Background frame stride", "Every n-th frame contributes background points.",
       min=1, max=1000),
    _s("radar_attrs.road_band_m", "float", 8.0, "Road band", "Background points lie within this lateral distance of the "
       "ego driving line.", min=1.0, max=100.0, unit="m"),
    _s("radar_attrs.range_bins", "list", [0.0, 20.0, 40.0, 80.0], "Range bins", "Lower edges of the range bins of the "
       "separability table (the last bin is open).", items="float", min=0.0, max=1000.0, unit="m"),
    _s("radar_attrs.bootstrap_n", "int", 200, "Bootstrap resamples", "Sequence resamples for the AUROC interval "
       "(needs >= 5 sequences, else the interval is not given).", min=0, max=5000),
    _s("radar_attrs.min_boxes", "int", 5, "Minimum boxes", "A separability cell needs at least this many boxes in each group.",
       min=2, max=1000),
    _s("radar_attrs.exclude_fields", "list", ["x", "y", "z", "delta_t", "device_role", "device_model", "index", "id",
                                              "scan_index", "timestamp"], "Excluded fields",
       "Radar fields never analysed (coordinates, ids, indices, non-physical columns).", items="str"),
    _s("radar_attrs.veg_static_share", "float", 0.8, "Vegetation: static share", "Provisional hypothesis: at least this share "
       "of the box's points has |v_r_og| < 0.5 m/s.", min=0.0, max=1.0),
    _s("radar_attrs.veg_doppler_min", "float", 0.1, "Vegetation: Doppler spread min", "Provisional hypothesis: standard "
       "deviation of v_r_og in the box, lower bound.", min=0.0, max=10.0, unit="m/s"),
    _s("radar_attrs.veg_doppler_max", "float", 1.0, "Vegetation: Doppler spread max", "Provisional hypothesis: upper bound "
       "of the Doppler spread.", min=0.0, max=20.0, unit="m/s"),
    _s("radar_attrs.veg_min_points", "int", 3, "Vegetation: points", "Provisional hypothesis: at least this many points.",
       min=1, max=1000),
    _s("radar_attrs.veg_count_cv", "float", 0.5, "Vegetation: flicker", "Provisional hypothesis: the point count of the "
       "track varies at least this much (coefficient of variation).", min=0.0, max=10.0),
    _s("radar_attrs.veg_snr_pct", "float", 25.0, "Vegetation: low SNR percentile", "Median SNR below this percentile of "
       "the true-positive boxes of the same class (relative, not a fixed dB value).", min=1.0, max=99.0),
    _s("radar_attrs.spray_max_points", "int", 2, "Spray: points", "Provisional hypothesis: at most this many radar points.",
       min=0, max=100),
    _s("radar_attrs.spray_snr_pct", "float", 20.0, "Spray: weak SNR percentile", "Median SNR below this percentile of the "
       "true-positive boxes.", min=1.0, max=99.0),
    _s("radar_attrs.spray_lead_gap_m", "float", 15.0, "Spray: gap behind the lead", "The box lies at most this far behind "
       "another detection in the same lane.", min=1.0, max=100.0, unit="m"),
    _s("radar_attrs.corridor_half_width_m", "float", 2.0, "Ego corridor half width", "Boxes with |y| below this count as "
       "in the ego corridor.", min=0.5, max=10.0, unit="m"),
    _s("radar_attrs.fov_half_deg", "float", 55.8, "Camera half field of view", "Boxes within this azimuth count as in the "
       "camera field of view (the run's fov_metric_ranges_deg wins when present).", min=5.0, max=180.0, unit="deg"),
]
