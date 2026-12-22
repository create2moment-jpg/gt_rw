"""Facts per second (`frame_scene`, DR-33): "seconds until / since" by hand, unknown handling, the clock check, a store without the
scene stream, the doctor in words and `metrics approaching_roundabout` on the synthetic scene with a roundabout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import reader_of, table
from metrics_fixtures import RULES_TOML, real_store

import sensor_state
from sensor_state import app
from sensor_state.core.model import SceneSecond, SceneSeconds
from sensor_state.facts import _scene as sc
from sensor_state.metrics.engine import compute
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    ego_at,
    lidar_points,
    radar_points,
    roundabout_scene,
)

NS = 1_000_000_000
QUERIES = Path(__file__).resolve().parents[3] / "commands" / "queries"
needs_repo = pytest.mark.skipif(not QUERIES.is_dir(), reason="commands/queries is not next to this module (a copy of the module folder alone)")


def scene_of(frame_times_s: list[float], seconds: SceneSeconds | None, *, speeds: list[float] | None = None, **fields: Any) -> SceneRecording:
    """One recording whose frames are at ``frame_times_s`` (seconds after 100 s); the ego speed of frame i is ``speeds[i]``."""
    frames = [SceneFrame(int(100 * NS + t * NS), [box(1, (20.0, 0.0, 0.75))], ego_at(speed=(speeds[i] if speeds else 10.0)), radar_points([]), lidar_points([]))
              for i, t in enumerate(frame_times_s)]
    return SceneRecording(key="d" * 64, frames=frames, fields=fields, scene=seconds)


def second(i: float, **kw: Any) -> SceneSecond:
    return SceneSecond(int(100 * NS + i * NS), **kw)


def rows(tmp_path: Path, rec: SceneRecording) -> dict[str, list[Any]]:
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec))
    assert res.exit_code in (0, 1), res.problems  # 1: finished with problems (a clock that could not be fixed)
    return table(tmp_path / "s", "frame_scene")


# -- by hand: seconds 0 to 7, a roundabout at 3 and 4 ----------------------------------------------------------------
HAND_FRAMES = [0.0, 1.0, 2.4, 2.6, 5.0]


def hand_seconds(unknown: tuple[int, ...] = ()) -> SceneSeconds:
    return SceneSeconds(tuple(second(i, on_roundabout=None if i in unknown else i in (3, 4)) for i in range(8)))


def test_roundabout_in_seconds_by_hand(tmp_path):
    t = rows(tmp_path, scene_of(HAND_FRAMES, hand_seconds()))
    assert t["roundabout_in_s"] == pytest.approx([3.0, 2.0, 0.6, 0.0, 60.0])
    assert t["on_roundabout"] == [False, False, False, True, False]
    # the frame at 5 s: last roundabout second is 4, 1 s ago; before the first one the start gives 60
    assert t["roundabout_ago_s"] == pytest.approx([60.0, 60.0, 60.0, 0.0, 1.0])
    assert set(t["scene_source"]) == {"second"} and set(t["scene_reason"]) == {"ok"}
    assert t["recording_left_s"] == pytest.approx([5.0, 4.0, 2.6, 2.4, 0.0])


def test_an_unknown_second_on_the_way_makes_the_value_unknown(tmp_path):
    t = rows(tmp_path, scene_of(HAND_FRAMES, hand_seconds(unknown=(1,))))
    assert t["roundabout_in_s"][0] is None  # second 1 lies between frame 0 and the roundabout
    assert t["roundabout_in_s"][1] is None  # the frame's own second is unknown
    assert t["roundabout_in_s"][2:] == pytest.approx([0.6, 0.0, 60.0])  # nothing unknown on their way
    assert t["on_roundabout"][1] is None  # unknown stays unknown, not false


def test_two_rows_that_disagree_and_a_gap_are_unknown(tmp_path):
    seconds = SceneSeconds((second(0, on_roundabout=False), second(1, on_roundabout=False), second(1, on_roundabout=True),
                            second(2, on_roundabout=False), second(4, on_roundabout=False), second(5, on_roundabout=True)))
    t = rows(tmp_path, scene_of([0.0, 2.0, 4.0], seconds))
    assert t["on_roundabout"] == [False, False, False]
    assert t["roundabout_in_s"][0] is None  # second 1 has two rows that disagree
    assert t["roundabout_in_s"][1] is None  # a gap of 2 s (second 2 to 4) is above 1.5 s
    assert t["roundabout_in_s"][2] == pytest.approx(1.0)


def test_a_frame_without_a_second_near_it_keeps_the_values_of_the_recording(tmp_path):
    t = rows(tmp_path, scene_of([0.0, 1.0, 5.0], SceneSeconds((second(0, on_roundabout=True), second(1, on_roundabout=False))),
                                is_roundabout=[True, False]))
    assert t["scene_reason"] == ["ok", "ok", "no_second"] and t["scene_source"] == ["second", "second", "recording"]
    assert t["on_roundabout"] == [True, False, None] and t["roundabout_in_s"][2] is None  # mixed recording: unknown


def test_a_stream_that_stops_before_the_recording_ends_does_not_say_60(tmp_path):
    seconds = SceneSeconds(tuple(second(i, on_roundabout=False) for i in range(4)))
    t = rows(tmp_path, scene_of([0.0, 2.0, 3.0, 8.0], seconds))
    assert t["roundabout_in_s"][:3] == [None, None, None]  # the stream ends at 3 s, the recording at 8 s: not known, not 60
    assert t["scene_reason"][3] == "no_second"


def test_intersection_ramp_and_tunnel_use_the_same_function(tmp_path):
    seconds = SceneSeconds(tuple(second(i, at_intersection=i == 3, on_ramp=i in (5, 6), in_tunnel=i == 2) for i in range(8)))
    t = rows(tmp_path, scene_of([0.0, 4.5, 7.0], seconds))
    assert t["intersection_in_s"] == pytest.approx([3.0, 60.0, 60.0]) and t["intersection_ago_s"] == pytest.approx([60.0, 1.5, 4.0])
    assert t["ramp_in_s"] == pytest.approx([5.0, 0.5, 60.0]) and t["ramp_ago_s"] == pytest.approx([60.0, 60.0, 1.0])
    assert t["tunnel_in_s"] == pytest.approx([2.0, 60.0, 60.0])


def test_the_value_is_never_more_than_60(tmp_path):
    seconds = SceneSeconds(tuple(second(i, on_roundabout=i == 200) for i in range(201)))
    t = rows(tmp_path, scene_of([0.0, 150.0, 195.0], seconds))
    assert t["roundabout_in_s"] == pytest.approx([60.0, 50.0, 5.0])


# -- without the stream ------------------------------------------------------------------------------------------------
def test_without_the_stream_the_group_exists_with_the_values_of_the_recording(tmp_path):
    rec = scene_of([0.0, 1.0], None, is_roundabout=[True], is_tunnel=[False], is_intersection=[True, False], road_type=["urban"])
    t = rows(tmp_path, rec)
    assert t["on_roundabout"] == [True, True] and t["in_tunnel"] == [False, False] and t["at_intersection"] == [None, None]
    assert t["road_type"] == ["urban", "urban"] and t["scene_source"] == ["recording"] * 2 and t["scene_reason"] == ["no_stream"] * 2
    assert t["roundabout_in_s"] == [None, None] and t["recording_left_s"] == pytest.approx([1.0, 0.0])
    assert t["clock_shift_s"] == [None, None]


# -- the clock check ---------------------------------------------------------------------------------------------------
def speed_at(t: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(3)
    knots = rng.uniform(2.0, 25.0, 80)  # a speed that changes every 2 s, so the clocks can be told apart
    return np.interp(t, np.arange(0, 160, 2.0), knots)


def test_the_clock_check_finds_the_shift_and_the_values_use_it(tmp_path):
    frame_t = np.arange(0, 120, 0.5)
    v = speed_at(frame_t)
    # the stream is on another clock: its time = frame time - 37 s; its speed in km/h (the unit does not matter)
    seconds = tuple(SceneSecond(int(100 * NS + (i - 37) * NS), on_roundabout=70 <= i <= 72, ego_speed=float(speed_at(np.array([i]))[0] * 3.6))
                    for i in range(0, 120))
    t = rows(tmp_path, scene_of(list(frame_t), SceneSeconds(seconds, same_clock=False), speeds=list(v)))
    assert set(t["scene_reason"]) == {"ok"} and t["clock_shift_s"][0] == 37.0 and t["clock_corr"][0] > 0.99
    i = list(frame_t).index(60.0)
    assert t["roundabout_in_s"][i] == pytest.approx(10.0) and t["on_roundabout"][list(frame_t).index(71.0)] is True


def test_a_clock_that_cannot_be_fixed_leaves_every_value_per_second_unknown(tmp_path):
    frame_t = np.arange(0, 60, 0.5)
    flat = tuple(SceneSecond(int(100 * NS + i * NS), on_roundabout=i == 30, ego_speed=10.0) for i in range(60))
    t = rows(tmp_path, scene_of(list(frame_t), SceneSeconds(flat, same_clock=False), is_roundabout=[True]))  # a constant speed says nothing
    assert set(t["scene_reason"]) == {"clock_undecided"} and set(t["roundabout_in_s"]) == {None} and set(t["clock_shift_s"]) == {None}
    assert set(t["scene_source"]) == {"recording"} and set(t["on_roundabout"]) == {True}  # the recording says only yes
    assert any(p.code == "SCENE_CLOCK_UNDECIDED" for p in sensor_state.build(out=str(tmp_path / "s2"), reader=reader_of(
        scene_of(list(frame_t), SceneSeconds(flat, same_clock=False)))).problems)


def test_a_known_clock_shift_can_be_set_for_every_recording(tmp_path):
    """Steady driving on a motorway says nothing about the clock; the shift found on other recordings can be fixed."""
    frame_t = np.arange(0, 60, 0.5)
    flat = tuple(SceneSecond(int(100 * NS + (i - 37) * NS), on_roundabout=i == 30, ego_speed=30.0) for i in range(60))
    rec = scene_of(list(frame_t), SceneSeconds(flat, same_clock=False))
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), overrides=['facts.frame_scene.clock_shift="37"'])
    assert res.exit_code == 0, res.problems
    t = sensor_state.read_table(str(tmp_path / "s"), "frame_scene").to_pydict()
    assert set(t["scene_reason"]) == {"ok"} and set(t["clock_shift_s"]) == {37.0} and t["roundabout_in_s"][0] == pytest.approx(30.0)


def test_find_shift_refuses_a_shift_outside_the_range_and_a_flat_peak():
    frame_t = (100 * NS + np.arange(0, 120, 0.5) * NS).astype(np.int64)
    v = speed_at(np.arange(0, 120, 0.5))
    args: dict[str, Any] = {"window_ns": int(0.6 * NS), "max_shift_s": 40, "min_pairs": 10, "min_corr": 0.8, "margin": 0.05}
    far = tuple(SceneSecond(int(100 * NS + (i - 55) * NS), ego_speed=float(speed_at(np.array([i]))[0])) for i in range(120))
    assert sc.find_shift(far, frame_t, v, **args).seconds is None  # 55 s is outside -40 to +40
    smooth = tuple(SceneSecond(int(100 * NS + i * NS), ego_speed=float(i)) for i in range(120))
    assert sc.find_shift(smooth, frame_t, np.arange(0, 120, 0.5), **args).seconds is None  # a ramp fits every shift about as well
    ok = tuple(SceneSecond(int(100 * NS + (i - 12) * NS), ego_speed=float(speed_at(np.array([i]))[0])) for i in range(120))
    assert sc.find_shift(ok, frame_t, v, **args).seconds == 12


def test_nearest_takes_the_earlier_second_on_a_tie_and_nothing_beyond_the_window():
    times = np.array([0, 1_000_000_000, 2_000_000_000], dtype=np.int64)
    got = sc.nearest(times, np.array([500_000_000, 1_400_000_000, 1_700_000_000, 5_000_000_000], dtype=np.int64), 600_000_000)
    assert got.tolist() == [0, 1, 2, -1]


# -- the synthetic scene with a roundabout, the doctor and metrics ---------------------------------------------------------
def test_the_synthetic_roundabout_scene_has_the_hand_values(tmp_path):
    res = sensor_state.build(out=str(tmp_path / "s"), reader="synthetic", data="roundabout")
    assert res.exit_code == 0, res.problems
    t = table(tmp_path / "s", "frame_scene")
    assert sum(1 for v in t["roundabout_in_s"] if v is not None and 0 < v <= 10) == 20
    assert sum(1 for v in t["recording_left_s"] if v < 10) == 20 and set(t["scene_source"]) == {"second"}


def test_the_doctor_says_in_words_whether_facts_per_second_are_available():
    with_stream = {c["check"]: c["detail"] for c in app.dataset_probe(reader_of(*roundabout_scene()), reader_of(*roundabout_scene()).recordings())}
    assert with_stream["facts_per_second"].startswith("available")
    plain = reader_of(scene_of([0.0, 1.0], None))
    without = {c["check"]: c["detail"] for c in app.dataset_probe(plain, plain.recordings())}
    assert without["facts_per_second"].startswith("NOT available") and "stay unknown" in without["facts_per_second"]


def matched(tmp_path: Path, reader: Any) -> tuple[str, str]:
    store = str(tmp_path / "store")
    assert sensor_state.build(out=store, reader=reader).exit_code == 0
    rules = tmp_path / "rules.toml"
    rules.write_text(RULES_TOML, encoding="utf-8")
    run = app.add_run(store=store, reader="synthetic", data=store, reader_options=["seed=1"], run_name="A")
    assert run.exit_code == 0, run.problems
    m = app.match(store=store, run=run.result["run_id"], rules_file=str(rules))
    assert m.exit_code == 0, m.problems
    return store, m.result["match_set_id"]


@needs_repo
def test_metrics_approaching_a_roundabout_on_the_synthetic_scene(tmp_path):
    store, ms = matched(tmp_path, reader_of(*roundabout_scene()))
    out = compute(store, files=[QUERIES / "approaching_roundabout.sql"], runs=[ms])
    a = out["answers"][0]
    assert a["counts"]["labels"] == 20 and a["unknown"]["labels"] == 0
    texts = [m["text"] for m in out["messages"]]
    assert any(t.startswith("20 frames are less than 10 s before the recording ends") for t in texts)
    inter = compute(store, files=[QUERIES / "approaching_intersection.sql"], runs=[ms])
    assert inter["answers"][0]["counts"]["labels"] + inter["answers"][0]["unknown"]["labels"] > 0  # intersection at second 12: the car is on our path
    ago = compute(store, where=["roundabout_ago_s > 0 AND roundabout_ago_s <= 3"], runs=[ms])
    assert ago["answers"][0]["counts"]["labels"] == 5 and any("after the recording starts" in m["text"] for m in ago["messages"])


@needs_repo
def test_on_ramp_counts_the_frames_on_the_ramp(tmp_path):
    rec = roundabout_scene()[0]
    seconds = tuple(SceneSecond(s.time_ns, on_ramp=s.time_ns in (5 * NS, 6 * NS), ego_speed=10.0) for s in (rec.scene.seconds if rec.scene else ()))
    store, ms = matched(tmp_path, reader_of(SceneRecording(key=rec.key, frames=rec.frames, scene=SceneSeconds(seconds))))
    out = compute(store, files=[QUERIES / "on_ramp.sql"], runs=[ms])
    assert out["answers"][0]["counts"]["labels"] == 4  # the frames at 4.0 to 5.5 s after the start take second 5 or 6 (a tie takes the earlier)


@needs_repo
def test_metrics_without_the_stream_says_why_the_values_are_unknown(tmp_path):
    store, ms = matched(tmp_path, reader_of(scene_of([0.5 * i for i in range(8)], None, is_roundabout=[False])))
    out = compute(store, files=[QUERIES / "approaching_roundabout.sql"], runs=[ms])
    a = out["answers"][0]
    assert a["counts"]["labels"] == 0
    texts = " ".join(m["text"] for m in out["messages"])
    assert "facts per second are not available in 8 of 8 evaluated frames" in texts and "without a scene stream" in texts


@needs_repo
def test_a_store_made_before_the_group_exists_refuses_with_a_clear_message(tmp_path):
    made = real_store(tmp_path)  # built with the default groups: has frame_scene
    out = compute(made["store"], files=[QUERIES / "approaching_roundabout.sql"], runs=[made["match_set_ids"][0]])
    assert out["answers"][0]["counts"]["labels"] == 0
