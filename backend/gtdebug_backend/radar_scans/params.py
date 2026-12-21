"""Constants of the model's radar input filter and the per-run accumulation parameters. Stdlib only.

The constants mirror the reference dataset definitions, ``alliance/definitions.py`` (RADAR_ACCUMULATION_WINDOW_SECONDS,
RADAR_ACCUMULATION_FRAMES_PER_SENSOR, RADAR_LATENCY_SECONDS) and ``RadarPypillarsVoxelizer._create_valid_points_mask``
(maximum |v_r_og| 50 m/s, the generation fallback 7). tests/backend/test_radar_scans_kernel.py reads the reference source (read only)
and fails when one of the anchors moved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import point_filter as PF

# Bump on every change of the kernel semantics: it is part of the persistent key of the derived columns.
KERNEL_VERSION = "3"

DEFAULT_FRAMES = 6                       # RADAR_ACCUMULATION_FRAMES_PER_SENSOR
MAX_FRAMES = 64
WINDOW_S = (-0.6, 0.0)                   # RADAR_ACCUMULATION_WINDOW_SECONDS
MAX_ABS_VR_OG = 50.0                     # m/s, max_abs_radial_velocity of the voxelizer
FALLBACK_GEN = 7                         # no or several generations in the cloud: the reference treats it as generation 7 for now
LATENCY_S = ((0, 0.0), (5, -0.08), (7, -0.01))   # device_model -> latency; 0 = test / dummy data
SOURCE_DEFAULT = "assumed (model default)"
MANIFEST_KEY = "voxelizer_frames_per_sensor"
SOURCE_MANIFEST = f"manifest (source.radar_accumulation.{MANIFEST_KEY})"
# The columns of the model's radar point tensor, in the order of RadarPointFeatureIndex (the reference voxelizer definitions) and
# RADAR_FEATURES_TO_LOAD: the validity (NaN) check of the voxelizer sees exactly these. Other fields of the manifest (SNR, quality
# flags, generation-specific fields that are NaN on the other generation) are not model input.
MODEL_POINT_FIELDS = ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
FIELD_ALIASES = {"v_r_og": "radial_velocity_over_ground", "vr_og": "radial_velocity_over_ground", "sensor_id": "device_role"}


@dataclass(frozen=True)
class ScanParams:
    """Parameters of one run: ``frames_per_sensor`` (k) and where it came from; the rest are the model constants."""

    frames_per_sensor: int = DEFAULT_FRAMES
    k_source: str = SOURCE_DEFAULT
    note: str | None = None
    window_min: float = WINDOW_S[0]
    window_max: float = WINDOW_S[1]
    max_abs_vr: float = MAX_ABS_VR_OG
    latency_s: tuple[tuple[int, float], ...] = LATENCY_S
    point_filter: tuple[PF.Rule, ...] = ()   # the capture's experimental radar point filter (decision 0012), recorded rules

    def latency_lut(self) -> dict[int, float]:
        return dict(self.latency_s)

    def key(self) -> list[Any]:
        """Everything the columns depend on (persistent content key): k, window, latency table, |v_r_og| limit, kernel version."""
        return [KERNEL_VERSION, self.frames_per_sensor, self.window_min, self.window_max, self.max_abs_vr,
                [[g, v] for g, v in self.latency_s], PF.to_json(self.point_filter)]

    @property
    def k_label(self) -> str:
        return f"{self.frames_per_sensor} ({self.k_source})"


def params_for(manifest: Any) -> ScanParams:
    """``_params_for`` plus the recorded radar point filter (``manifest.source.radar_point_filter``, decision 0012)."""
    p = _params_for(manifest)
    rules, why = PF.rules_of(manifest)
    note = "; ".join(x for x in (p.note, why) if x) or None
    return ScanParams(p.frames_per_sensor, p.k_source, note, point_filter=tuple(rules)) if rules or why else p


def _params_for(manifest: Any) -> ScanParams:
    """k from ``manifest.source.radar_accumulation.voxelizer_frames_per_sensor`` (an integer 1..64), else the model default 6.

    k is the voxelizer's "newest k scans per sensor" (RADAR_ACCUMULATION_FRAMES_PER_SENSOR), not the number of scans the data loader
    accumulated into the point cloud (the cloud can hold more scans than the model uses).

    A missing entry gives the default silently; a malformed one (not an integer, bool, out of range) gives the default and a
    ``note`` saying so. Never raises.
    """
    src = manifest.get("source") if isinstance(manifest, dict) else None
    acc = src.get("radar_accumulation") if isinstance(src, dict) else None
    if acc is None:
        return ScanParams()
    if not isinstance(acc, dict):
        return ScanParams(note="manifest source.radar_accumulation is not an object: the model default is assumed")
    if acc.get(MANIFEST_KEY) is None:      # absent, or null (the model has no radar voxelizer / the record was unreadable)
        st = acc.get("status")
        return ScanParams(note=f"capture record: {st}; the model default is assumed" if isinstance(st, str) and st else None)
    v = acc[MANIFEST_KEY]
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MAX_FRAMES:
        return ScanParams(note=f"manifest source.radar_accumulation.{MANIFEST_KEY} = {v!r} is not an integer in "
                               f"[1, {MAX_FRAMES}]: the model default is assumed")
    return ScanParams(frames_per_sensor=v, k_source=SOURCE_MANIFEST)
