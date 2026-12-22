"""`object_history` against values calculated by hand (card S1.2)."""

from __future__ import annotations

import pytest
from helpers import history_frame as frame
from helpers import joined, reader_of

import sensor_state
from sensor_state.readers.synthetic import SceneRecording, box


def history(tmp_path, frames, **kw):
    rec = SceneRecording(key="c" * 64, frames=frames)
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), **kw)
    assert res.exit_code == 0, res.problems
    return joined(tmp_path / "s", "object_history")


def test_evidence_lost_and_back(tmp_path):
    pattern = [("none", "none"), ("hit", "none"), ("none", "hit"), ("none", "none"), ("none", "none"),
               ("hit", "hit"), ("hit", "none"), ("none", "none")]
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))], r, li) for i, (r, li) in enumerate(pattern)])
    assert [r["seen_by"] for r in rows] == ["none", "radar", "lidar", "none", "none", "radar+lidar", "radar", "none"]
    assert [r["seen_again"] for r in rows] == [False] * 5 + [True, True, False]
    assert [r["seen_again_s"] for r in rows] == [None] * 5 + [0.0, 0.5, None]
    assert [r["track_age_s"] for r in rows] == pytest.approx([0.5 * i for i in range(8)])
    assert [r["track_gap_s"] for r in rows] == [None] + [pytest.approx(0.5)] * 7  # first label: does not apply
    assert {r["history_status"] for r in rows} == {"ok"}


def test_evidence_that_never_left_is_not_seen_again(tmp_path):
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))], "hit", "none") for i in range(3)])
    assert [r["seen_again"] for r in rows] == [False] * 3 and [r["seen_again_s"] for r in rows] == [None] * 3


def test_track_with_a_label_gap(tmp_path):
    labelled = {0, 1, 2, 4, 5}  # no label at frame 3: the gap before frame 4 is 1.0 s
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))] if i in labelled else [], "hit", "hit") for i in range(6)])
    assert [r["track_gap_s"] for r in rows] == [None, 0.5, 0.5, 1.0, 0.5]
    assert [r["track_age_s"] for r in rows] == [0.0, 0.5, 1.0, 2.0, 2.5]


def test_one_sensor_missing_makes_seen_by_unknown_and_is_skipped(tmp_path):
    spec = [("hit", "none"), ("hit", None), ("hit", "none")]  # the lidar sample of the middle frame is missing
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))], r, li) for i, (r, li) in enumerate(spec)])
    mid = rows[1]
    assert mid["seen_by"] is None and mid["seen_again"] is None and mid["history_status"] == "no_sensor"
    assert mid["track_age_s"] == pytest.approx(0.5)  # the track values do not need the sensors
    assert [rows[0]["seen_by"], rows[2]["seen_by"]] == ["radar", "radar"]
    assert rows[2]["seen_again"] is False  # the unknown frame is no gap


def test_object_without_track_has_evidence_but_no_history(tmp_path):
    rows = history(tmp_path, [frame(0, [box(None, (20.0, 0.0, 0.75))], "hit", "hit")])
    r = rows[0]
    assert r["seen_by"] == "radar+lidar" and r["history_status"] == "no_track"
    assert r["track_age_s"] is None and r["track_gap_s"] is None and r["seen_again"] is None


def test_history_pulls_in_its_inputs_and_follows_them(tmp_path):
    rec = SceneRecording(key="c" * 64, frames=[frame(0, [box(1, (20.0, 0.0, 0.75))], "hit", "hit")])
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), overrides=['build.facts=["object_history"]'])
    assert res.exit_code == 0
    assert {"object_radar", "object_lidar", "object_motion"} <= set(res.result["recomputed"])
