"""Metric FOV sectors (``manifest.model.fov_metric_ranges_deg``) and the camera-count aware FOV-border rule.

The reference evaluates detections per sector: ``sparse_detection.fov_metric_ranges_deg = {"fc1": [-55.8, 55.8],
"radar-only": [55.8, -55.8]}`` (1v5r: ``sparse_detection_temporal_1v5r/model.py:400-403``). A sector ``[from, to]`` is
swept counter-clockwise from ``from`` to ``to`` over the azimuth ``atan2(y, x)`` (x forward, y left, degrees), edges
inclusive, exactly as ``detection_metric._centers_in_fov`` does; ``[55.8, -55.8]`` is therefore the whole rear arc.

Pure stdlib; every function is total (bad input gives ``None`` / empty, never raises).
"""
from __future__ import annotations

import math
import re

OUTSIDE = "outside"                 # the label of a detection / GT box that is in no declared sector
RADAR_PREFIX = "radar"              # a sector whose name starts with this is a radar-only sector
DEFAULT_EDGE_MARGIN_DEG = 5.0       # fov_border (single camera): within this many degrees of a camera FOV edge


def normalize_ranges(raw: object) -> dict[str, tuple[float, float]]:
    """``{name: (from_deg, to_deg)}`` of the valid entries (finite, within [-180, 180], not the full circle)."""
    out: dict[str, tuple[float, float]] = {}
    if not isinstance(raw, dict):
        return out
    for name, v in raw.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            continue
        try:
            a, b = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a) > 180.0 or abs(b) > 180.0:
            continue
        if math.isclose((b - a) % 360.0, 0.0, abs_tol=1e-9):
            continue
        out[str(name)] = (a, b)
    return out


def azimuth_deg(x: float, y: float) -> float:
    return math.degrees(math.atan2(y, x))


def in_sector(az_deg: float, rng: tuple[float, float]) -> bool:
    """CCW sweep from ``rng[0]`` to ``rng[1]``, edges inclusive (the reference's two-step circular rule)."""
    start, end = rng
    return (az_deg - start) % 360.0 <= (end - start) % 360.0 + 1e-9


def sector_of(az_deg: float, ranges: dict[str, tuple[float, float]]) -> str:
    """The first declared sector containing the azimuth (manifest order), else ``OUTSIDE``."""
    for name, rng in ranges.items():
        if in_sector(az_deg, rng):
            return name
    return OUTSIDE


def is_radar_sector(name: str) -> bool:
    return name.lower().startswith(RADAR_PREFIX)


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def sector_matches_camera(sector: str, camera_id: str) -> bool:
    """True when the sector name is the camera id or a whole-token run of it: sector ``fc1`` belongs to the camera ids
    ``fc1``, ``camera_fc1_0`` and ``fc1_trifocal_cnn_wide`` (the reference sector name is the camera *name*, the capture
    ids are ``<sensor>_<index>`` and crop names); ``fc10`` or ``tv_front`` do not match. Case-insensitive."""
    s, c = _tokens(sector), _tokens(camera_id)
    if not s or len(s) > len(c):
        return False
    return any(c[i:i + len(s)] == s for i in range(len(c) - len(s) + 1))


def sector_cameras(ranges: dict[str, tuple[float, float]], camera_ids: list[str],
                   explicit: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """``{sector: [camera ids]}`` of the camera sectors (radar sectors excluded). The capture's explicit mapping
    (``manifest.model.fov_sector_cameras``) wins per sector when present; otherwise the name match above."""
    ids = [str(c) for c in camera_ids]
    out: dict[str, list[str]] = {}
    for name in ranges:
        if is_radar_sector(name):
            continue
        if explicit and name in explicit:
            known = {c.lower() for c in explicit[name]}
            out[name] = [c for c in ids if c.lower() in known]
        else:
            out[name] = [c for c in ids if sector_matches_camera(name, c)]
    return out


def camera_edges(ranges: dict[str, tuple[float, float]], camera_ids: list[str],
                 explicit: dict[str, list[str]] | None = None) -> list[float]:
    """FOV edge azimuths of the sectors that belong to a camera of the run (see ``sector_cameras``).

    Note: the +-55.8 deg edge is the reference's *metric* sector edge, not the physical FOV of the lens (the loader
    masks at +-60 deg, CF-R-9); the fov_border margin is measured from the metric edge."""
    edges: list[float] = []
    for name, cams in sector_cameras(ranges, camera_ids, explicit).items():
        if cams:
            edges += list(ranges[name])
    return edges


def radar_disagreement(cams_visible: int | None, radar_points: int | None) -> int | None:
    """Camera vs radar-points disagreement of a detection on a camera + radar run (no lidar): 1 when a camera sees the
    detection but no radar point lies in its box, 0 when both agree, None when unknown. Only camera-visible detections
    (``cams_visible`` > 0) are judged: outside every camera view (the radar-only sector) the radar is the only sensor, so
    radar points there are not a disagreement."""
    if cams_visible is None or radar_points is None or cams_visible <= 0:
        return None
    return int(radar_points <= 0)


def angular_distance_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def border_zone(n_valid: int | None, n_cameras: int, az_deg: float | None, edges: list[float], max_valid: int,
                margin_deg: float = DEFAULT_EDGE_MARGIN_DEG) -> str | None:
    """Why a detection counts as a camera FOV border case: ``None`` (it does not), ``"out_of_view"`` (no camera sees
    the sample point) or ``"fov_border"``.

    With several cameras the rule is the old one: valid in at most ``max_valid`` cameras. With ONE camera that rule
    would flag every detection (``max_valid`` = 1), so: 0 valid cameras = ``out_of_view``; 1 valid camera = a border
    only when the azimuth is within ``margin_deg`` of a camera FOV edge (edges come from the manifest sectors; with no
    edges known nothing is flagged).
    """
    if n_valid is None:
        return None
    if n_cameras >= 2 or n_cameras == 0:
        return ("out_of_view" if n_valid == 0 else "fov_border") if n_valid <= max_valid else None
    if n_valid == 0:
        return "out_of_view"
    if az_deg is None or not edges:
        return None
    if min(angular_distance_deg(az_deg, e) for e in edges) <= margin_deg:
        return "fov_border"
    return None
