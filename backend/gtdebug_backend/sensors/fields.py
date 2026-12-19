"""Field catalogue: raw point fields as the Loomy loaders / PCDs name them, aliases, derived quantities.

Raw names follow the PCD headers of the test dataset (radar: ``x y z radial_velocity_over_ground rcs delta_t
device_role device_model radial_velocity signal_to_noise_ratio ...``; lidar: ``x y z intensity timestamp``) and
``RADAR_FEATURES_TO_LOAD`` / ``LIDAR_FEATURES_TO_LOAD`` (xtorch_common/datasets/alliance/definitions.py:60-68).
The catalogue only supplies units and descriptions when a manifest omits them; the manifest always wins.
"""
from __future__ import annotations

KNOWN_FIELDS: dict[str, dict] = {
    "x": {"unit": "m", "description": "position, vehicle frame (x forward)"},
    "y": {"unit": "m", "description": "position, vehicle frame (y left)"},
    "z": {"unit": "m", "description": "position, vehicle frame (z up)"},
    "radial_velocity_over_ground": {"unit": "m/s", "description": "ego-motion compensated Doppler v_r_og = v_obj . u "
                                    "(static world ~ 0); docs/sensors/radar.md section 3.6"},
    "radial_velocity": {"unit": "m/s", "description": "raw Doppler v_r = (v_obj - v_sensor) . u (not compensated)"},
    "rcs": {"unit": "dBsm", "description": "radar cross section estimate (from SNR and range); radar.md 3.1"},
    "signal_to_noise_ratio": {"unit": "dB", "description": "detection SNR (in the PCD, not loaded by the model); radar.md 3.2"},
    "delta_t": {"unit": "s", "description": "time of the point relative to the frame reference time (radar: scan time)"},
    "device_role": {"unit": "id", "description": "radar sensor id (used for filtering only, not a model feature)"},
    "device_model": {"unit": "id", "description": "radar generation (latency lookup only)"},
    "intensity": {"unit": "0..255", "description": "lidar calibrated reflectivity (Velodyne: 0-100 diffuse, 101-255 "
                  "retro-reflective, inference); lidar.md 1, 3.8"},
    "timestamp": {"unit": "ns", "description": "lidar per-point timestamp (PCD; not loaded by the Loomy loader)"},
    "azimuth_angle_quality": {"unit": "?", "description": "radar quality flag (semantics unknown, radar.md 3.14)"},
    "elevation_angle_quality": {"unit": "?", "description": "radar quality flag (semantics unknown, radar.md 3.14)"},
    "radial_distance_and_velocity_quality": {"unit": "?", "description": "radar quality flag (radar.md 3.14)"},
    "radial_velocity_range_min": {"unit": "m/s", "description": "probably the unambiguous Doppler interval (inference, 3.5)"},
    "radial_velocity_range_max": {"unit": "m/s", "description": "probably the unambiguous Doppler interval (inference, 3.5)"},
}

# short names usable in hints, filters and URLs -> canonical raw name
ALIASES: dict[str, str] = {
    "snr": "signal_to_noise_ratio",
    "v_r_og": "radial_velocity_over_ground",
    "vr_og": "radial_velocity_over_ground",
    "v_r": "radial_velocity",
    "vr": "radial_velocity",
    "sensor_id": "device_role",
}

# Derived per-point quantities computed by derived.py (columns of the cloud when derived=1).
DERIVED_FIELDS: dict[str, dict] = {
    "range_m": {"unit": "m", "kinds": ["radar", "lidar"],
                "description": "horizontal distance from the vehicle origin sqrt(x^2+y^2) (the model's r feature)"},
    "azimuth_deg": {"unit": "deg", "kinds": ["radar", "lidar"], "description": "atan2(y, x) from the vehicle origin"},
    "elevation_deg": {"unit": "deg", "kinds": ["radar", "lidar"],
                      "description": "elevation seen from the sensor mount (vehicle origin when the mount is unknown)"},
    "sensor_range_m": {"unit": "m", "kinds": ["radar", "lidar"], "description": "3D distance from the sensor mount"},
    "sensor_azimuth_deg": {"unit": "deg", "kinds": ["radar"],
                           "description": "azimuth relative to the radar boresight (needs mounts in manifest.model.sensors)"},
    "height_above_ground_m": {"unit": "m", "kinds": ["radar", "lidar"],
                              "description": "z minus the local ground height (lidar ground model, else flat z = 0)"},
    "abs_vr_og": {"unit": "m/s", "kinds": ["radar"], "description": "|radial_velocity_over_ground|"},
    "is_static": {"unit": "0/1", "kinds": ["radar"], "description": "|v_r_og| < 0.5 m/s"},
    "static_doppler_expected_mps": {"unit": "m/s", "kinds": ["radar"],
                                    "description": "raw Doppler a static point would have: -(v_ego + w x p_s) . u "
                                                   "(radar.md 3.6)"},
    "ego_doppler_mps": {"unit": "m/s", "kinds": ["radar"],
                        "description": "measured ego component v_r_og - v_r (needs the raw radial_velocity)"},
    "ego_comp_residual_mps": {"unit": "m/s", "kinds": ["radar"],
                              "description": "(v_r_og - v_r) - v_s . u: ego-compensation residual (I-03 audit); "
                                             "structure vs azimuth = mounting yaw / time offset"},
    "scan_age": {"unit": "scans", "kinds": ["radar"],
                 "description": "radar scan of the point, 0 = newest scan of its sensor (rank of delta_t among the sensor's distinct "
                                "delta_t, latency ignored); radar.md 3.10"},
    "model_used": {"unit": "0/1", "kinds": ["radar"],
                   "description": "1 = passes the model's radar scan / validity filter (grid crop and voxel caps are not replicated); "
                                  "radar.md 0"},
    "gt_id": {"unit": "id", "kinds": ["radar", "lidar"],
              "description": "GT box containing the point (-1 none); radar: motion-compensated gate"},
    "box_class": {"unit": "class", "kinds": ["radar", "lidar"], "description": "class index of that GT box (-1 none)"},
    "box_doppler_residual_mps": {"unit": "m/s", "kinds": ["radar"],
                                 "description": "v_r_og - v_box . u for points in a GT box (radar.md 3.11)"},
}

# Point-only context (computed for one point in the inspector; too costly per cloud)
POINT_CONTEXT_FIELDS: dict[str, str] = {
    "lidar_support_1m": "lidar points within 1 m (BEV) of a radar point",
    "radar_neighbours_2m": "other radar points within 2 m (BEV)",
    "behind_static_boundary": "1 if the point lies beyond the fitted static boundary (guard rail / wall line) on its side",
    "static_boundary_dist_m": "signed lateral distance beyond the static boundary (positive = behind it)",
    "multipath_double_candidate": "1 if a stronger point of the same radar exists at ~half the range and same azimuth",
    "same_range_neighbours": "lidar points within +-2 deg azimuth and +-0.3 m range (blooming detector, lidar.md 3.1)",
    "max_intensity_same_range": "highest intensity among those same-range neighbours (halo next to a reflector)",
    "isolated": "1 if no other lidar point within 0.5 m",
    "in_ego_footprint": "1 if inside the ego vehicle footprint (|x - 1| < 3 m, |y| < 1.2 m)",
    "delta_t_is_nan": "1 if delta_t is NaN (F-58, lidar.md 0.1)",
}


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def field_info(name: str, spec_fields: list[dict] | None = None) -> dict:
    """{name, unit, description} from the manifest field list, else the catalogue."""
    for f in spec_fields or ():
        if f.get("name") == name:
            return {"name": name, "unit": f.get("unit") or KNOWN_FIELDS.get(name, {}).get("unit", ""),
                    "description": f.get("description") or KNOWN_FIELDS.get(name, {}).get("description", "")}
    if name in DERIVED_FIELDS:
        d = DERIVED_FIELDS[name]
        return {"name": name, "unit": d["unit"], "description": d["description"], "derived": True}
    k = KNOWN_FIELDS.get(name, {})
    return {"name": name, "unit": k.get("unit", ""), "description": k.get("description", "")}


def catalogue() -> dict:
    return {"raw": [{"name": k, **v} for k, v in KNOWN_FIELDS.items()],
            "aliases": dict(ALIASES),
            "derived": [{"name": k, **v} for k, v in DERIVED_FIELDS.items()],
            "point_context": [{"name": k, "description": v} for k, v in POINT_CONTEXT_FIELDS.items()]}
