"""Static guard of the radar scan replica (backend/gtdebug_backend/radar_scans): reads the reference voxelizer source (read only,
skipped when no reference project is configured) and fails when an anchor of the replica moved.

Moved from tests/backend/test_radar_scans_kernel.py (it names the reference project's files, so it is not part of the product
export); the three tests are unchanged.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
for p in (WS / "backend", WS / "integrations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.dont_write_bytecode = True

from gtdebug_backend.radar_scans import params as P  # noqa: E402
from gtdebug_backend.resources.config import reference_root  # noqa: E402

# ------------------------------------------------------------------------------------------------ reference guard

_VOX = ("xtorch_usecases", "src", "xtorch_usecases", "multimodal", "components", "radar", "nn", "voxelizers",
        "radar_pypillars_voxelizer.py")
_DEFS = ("xtorch_common", "src", "xtorch_common", "datasets", "alliance", "definitions.py")


def _reference(*parts):
    root = reference_root()
    path = os.path.join(root, *parts) if root else None
    if not path or not os.path.isfile(path):
        pytest.skip("no reference project configured (config/reference_project.local.toml): static guard skipped")
    with open(path, encoding="utf-8") as fh:             # read only
        return fh.read()


def test_reference_voxelizer_still_has_the_anchors_of_the_replica():
    src = _reference(*_VOX)
    for anchor in ("self._accumulation_num_frames = RADAR_ACCUMULATION_FRAMES_PER_SENSOR", "k = min(self._accumulation_num_frames",
                   "delta_t <= latency", "<= max_abs_radial_velocity", "max_abs_radial_velocity = 50.0",
                   "sensor_generation = 7", "torch.isnan(points).any(dim=-1)", "delta_t_valid > -1.0", "torch.topk(sensor_delta_t_unique, k=k)",
                   "delta_t >= self._accumulation_window.min", "delta_t <= self._accumulation_window.max"):
        assert anchor in src, f"reference voxelizer changed: {anchor!r} not found; re-check radar_scans/kernel.py"


def test_reference_constants_match_params():
    src = _reference(*_DEFS)
    frames = re.search(r"RADAR_ACCUMULATION_FRAMES_PER_SENSOR: Final\[int\] = (\d+)", src)
    window = re.search(r"RADAR_ACCUMULATION_WINDOW_SECONDS: ValueRange = ValueRange\(min=(-?[\d.]+), max=(-?[\d.]+)\)", src)
    assert frames is not None and window is not None, "reference constants moved"
    assert frames.group(1) == str(P.DEFAULT_FRAMES)
    assert window.groups() == (str(P.WINDOW_S[0]), str(P.WINDOW_S[1]))
    lut = dict(re.findall(r"Bosch_Gen(\d): (-?[\d.]+)", src))
    assert {int(g): float(v) for g, v in lut.items()} == {g: v for g, v in P.LATENCY_S if g}


_VOX_DEFS = ("xtorch", "src", "xtorch", "nn", "encoders", "voxelizers", "definitions.py")


def test_reference_point_tensor_layout_matches_model_point_fields():
    """The validity check covers exactly the point tensor of the model: its index order and the loaded fields are pinned."""
    cls = re.search(r"class RadarPointFeatureIndex\(.*?(?=\n\n\n|\Z)", _reference(*_VOX_DEFS), re.S)
    assert cls is not None, "RadarPointFeatureIndex moved"
    idx = dict(re.findall(r"^    ([A-Z_0-9]+) = (\d+)(?:\s|$)", cls.group(0), re.M))
    assert [idx[n] for n in ("RADIAL_VELOCITY_OVER_GROUND", "RCS", "DELTA_T", "SENSOR_ID", "SENSOR_GENERATION",
                              "NUMBER_OF_FEATURES")] == ["3", "4", "5", "6", "7", "8"], "RadarPointFeatureIndex changed"
    assert re.search(r"X = Position3DIndex\.X\n\s+Y = Position3DIndex\.Y\n\s+Z = Position3DIndex\.Z", cls.group(0))
    block = re.search(r"RADAR_FEATURES_TO_LOAD: Final\[tuple\[str, \.\.\.\]\] = \((.*?)\n\)", _reference(*_DEFS), re.S)
    assert block is not None, "RADAR_FEATURES_TO_LOAD moved"
    loaded = tuple(re.findall(r'"(\w+)"', block.group(1)))
    assert loaded == P.MODEL_POINT_FIELDS[3:], loaded
    assert P.MODEL_POINT_FIELDS[:3] == ("x", "y", "z") and len(P.MODEL_POINT_FIELDS) == int(idx["NUMBER_OF_FEATURES"])
