"""The schema is data in the code; it must match the interface document when that document is present."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sensor_state import facts

INTERFACE = "MODULE_INTERFACE.md"
TABLES = ["recording", "frame", "object", "track", "object_motion", "object_radar", "object_lidar", "object_camera",
          "object_history"]


def _find_interface() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        hit = parent / "feature_development" / "sensor_state_evaluation_platform" / INTERFACE
        if hit.is_file():
            return hit
    return None


def _interface_tables(text: str) -> dict[str, list[tuple[str, str]]]:
    section = text.split("## 4. Fact tables", 1)[1].split("\n## 5.", 1)[0]
    out: dict[str, list[tuple[str, str]]] = {}
    for block in re.split(r"^### ", section, flags=re.M)[1:]:
        name, *lines = block.splitlines()
        rows = [ln for ln in lines if ln.startswith("|")][2:]
        out[name.strip()] = [(c[0].strip(), c[1].strip()) for c in (r.strip("|").split("|") for r in rows)]
    return out


def test_all_nine_tables_exist():
    assert sorted(facts.discover()) == sorted(TABLES)


def test_every_column_is_described():
    for spec in facts.discover().values():
        for c in spec.columns:
            assert c.type in {"text", "int", "real", "bool"}, (spec.name, c.name)
            assert c.meaning and c.unknown_rule and c.source, (spec.name, c.name)
            assert c.trust in {"A", "B", "C"}
            assert c.unit is not None
        assert spec.columns[0].name in {"recording_key", "frame_key", "object_key", "track_key"}


def test_matches_interface_document():
    path = _find_interface()
    if path is None:
        pytest.skip(f"{INTERFACE} not found (module used outside the repository)")
    doc = _interface_tables(path.read_text(encoding="utf-8"))
    specs = facts.discover()
    assert sorted(doc) == sorted(TABLES)
    for name, cols in doc.items():
        mine = [(c.name, c.type) for c in specs[name].columns]
        assert mine == cols, f"table {name} differs from {INTERFACE}"


def test_no_column_looks_like_personal_data():
    words = {"lat", "lon", "latitude", "longitude", "vin", "street", "city", "gps"}
    for spec in facts.discover().values():
        for c in spec.columns:
            assert not (set(c.name.split("_")) & words), c.name


def test_not_computed_columns_are_marked():
    specs = facts.discover()
    assert [c.name for c in specs["object_motion"].columns if not c.computed] == [
        "direction", "path_offset_m", "heading_to_path_deg", "lane_rel", "entered_ego_lane", "entered_ego_lane_s"]
    assert all(not c.computed for c in specs["object_camera"].columns[2:])
    assert all(not c.computed for c in specs["object_history"].columns[2:])
