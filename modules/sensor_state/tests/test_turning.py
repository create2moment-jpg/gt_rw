"""``turning``: a time error that was built into the boxes is found again, and everything that is not one is not called so."""

from __future__ import annotations

import math
from collections.abc import Callable

import duckdb
import numpy as np
import pytest
from contract_check import check, schema
from metrics_fixtures import NS, B, F, I, S, _table

from sensor_state import app
from sensor_state.metrics import turning as T
from sensor_state.metrics.rows import Run, make_run

FRAMES = 16


def drives(lag_s: float | Callable[[int, int], float] = 0.0, *, recs: int = 24, amplitude: float = 25.0, heading_lag_s: float | None = None, push_m: float = 0.0, offset_deg: float = 0.0,
           moving: bool = False, flip: bool = False, kinds: tuple[str, ...] = ("manual",), cars: int = 5, seed: int = 1, inside: float = 0.5,
           forward_m: float = 0.0, queue: bool = False) -> Run:
    """Recordings in which our car turns left and right past vehicles. The boxes are those of ``lag_s`` seconds before the labels: turned around our car by
    turn rate * lag, and moved by our own speed (5 to 12 m/s) * lag. ``lag_s``: one, or by recording and frame. ``inside``: share of the vehicles on the side we
    turn to; ``forward_m``: boxes always too far forward; ``queue``: the vehicles drive off in the last frames. ``push_m``: boxes too far away along the line of sight; ``moving``: the vehicles drive; ``flip``: front and back mixed up in some boxes."""
    rng = np.random.default_rng(seed)
    rec_rows, frame_rows, rf_rows, obj_rows, pred_rows, match_rows = [], [], [], [], [], []
    for r in range(recs):
        rec, kind = f"r{r}", kinds[r % len(kinds)]
        rec_rows.append({"recording_key": rec, "start_ns": 0, "duration_s": FRAMES / 2, "n_frames": FRAMES, "label_kind": kind, "meta_json": "{}"})
        for f in range(FRAMES):
            fk, turn = f"{rec}-f{f}", amplitude * math.sin(2 * math.pi * f / FRAMES + r)
            lag, ours = lag_s(r, f) if callable(lag_s) else lag_s, 5.0 + 7.0 * (f % 5) / 4
            frame_rows.append({"frame_key": fk, "recording_key": rec, "frame_index": f, "frame_time_ns": NS * f // 2, "ego_yaw_rate_deg_s": turn, "ego_speed_m_s": 5.0 + 7.0 * (f % 5) / 4})
            rf_rows.append({"recording_key": rec, "prediction_time_ns": NS * f // 2, "frame_key": fk, "link_offset_ms": 0.0, "link_status": "ok", "n_predictions": cars})
            for c in range(cars):
                key, dist, at = f"{fk}-{c}", rng.uniform(8, 45), rng.uniform(0, math.pi)
                at *= (1 if turn > 0 else -1) * (1 if rng.uniform() < inside else -1)          # left is positive
                x, y = dist * math.cos(at), dist * math.sin(at)
                turned = math.radians(turn * lag + offset_deg)
                far = dist + push_m
                bx, by = far * math.cos(at + turned) + ours * lag + forward_m + rng.normal(0, 0.05), far * math.sin(at + turned) + rng.normal(0, 0.05)
                head = turn * (lag if heading_lag_s is None else heading_lag_s) + offset_deg + rng.normal(0, 0.3) + (180.0 if flip and c == 0 else 0.0)
                obj_rows.append({"object_key": key, "frame_key": fk, "recording_key": rec, "track_key": f"{rec}-t{c}", "kind": "object", "class": "PassengerCar", "x_m": x, "y_m": y,
                                 "distance_m": dist, "speed_m_s": 8.0 if moving or (queue and f > FRAMES - 4) else 0.1,
                                 "ego_yaw_rate_deg_s": turn, "ego_speed_m_s": ours, "ego_yaw_deg": 0.0, "ego_x_m": -x + (20.0 if queue and f > FRAMES - 4 else 0.0), "ego_y_m": -y, "label_kind": kind, "frame_index": f, "frame_time_ns": NS * f // 2,
                                 "meta_json": "{}"})
                pred_rows.append({"prediction_key": f"{key}-b", "recording_key": rec, "prediction_time_ns": NS * f // 2, "pred_index": c, "score": 0.9, "pred_class": "PassengerCar",
                                  "pred_source_class": "x", "pred_x_m": bx, "pred_y_m": by, "pred_z_m": 0.0, "pred_length_m": 4.5, "pred_width_m": 1.9, "pred_height_m": 1.5,
                                  "pred_yaw_deg": 0.0, "pred_vx_m_s": 0.0, "pred_vy_m_s": 0.0, "pred_track_id": None, "pred_distance_m": math.hypot(bx, by)})
                off = math.hypot(bx - x, by - y)
                for rule, limit in (("strict", 2.0), ("far4m", 4.0)):
                    row = {"rule_id": rule, "recording_key": rec, "frame_key": fk, "object_key": key, "prediction_key": None, "result": "miss", "score": None, "x_error_m": None,
                           "y_error_m": None, "yaw_error_deg": None}
                    if off <= limit:
                        row |= {"prediction_key": f"{key}-b", "result": "hit", "score": 0.9, "x_error_m": bx - x, "y_error_m": by - y, "yaw_error_deg": (head + 180) % 360 - 180}
                    match_rows.append(row)
    con = duckdb.connect()
    _table(con, "recording", {"recording_key": S, "start_ns": I, "duration_s": F, "n_frames": I, "label_kind": S, "meta_json": S}, rec_rows)
    _table(con, "frame", {"frame_key": S, "recording_key": S, "frame_index": I, "frame_time_ns": I, "ego_yaw_rate_deg_s": F, "ego_speed_m_s": F, "labelled": B}, [{**f, "labelled": True} for f in frame_rows])
    _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, "x_m": F, "y_m": F, "distance_m": F, "speed_m_s": F,
                            "ego_yaw_rate_deg_s": F, "ego_speed_m_s": F, "ego_yaw_deg": F, "ego_x_m": F, "ego_y_m": F, "label_kind": S, "frame_index": I, "frame_time_ns": I, "meta_json": S}, obj_rows)
    _table(con, "prediction", {"prediction_key": S, "recording_key": S, "prediction_time_ns": I, "pred_index": I, "score": F, "pred_class": S, "pred_source_class": S, "pred_x_m": F,
                               "pred_y_m": F, "pred_z_m": F, "pred_length_m": F, "pred_width_m": F, "pred_height_m": F, "pred_yaw_deg": F, "pred_vx_m_s": F, "pred_vy_m_s": F,
                               "pred_track_id": I, "pred_distance_m": F}, pred_rows)
    _table(con, "run_frame", {"recording_key": S, "prediction_time_ns": I, "frame_key": S, "link_offset_ms": F, "link_status": S, "n_predictions": I}, rf_rows)
    _table(con, "match", {"rule_id": S, "recording_key": S, "frame_key": S, "object_key": S, "prediction_key": S, "result": S, "score": F, "x_error_m": F, "y_error_m": F,
                          "yaw_error_deg": F}, match_rows)
    rules = {k: {"id": k, "distance_m": d, "same_class": True, "score_min": 0.3, "by_class": {}, "strategy": "x"} for k, d in (("strict", 2.0), ("far4m", 4.0))}
    return make_run(con, index=0, store="x", match_set_id="ms", run_id="run", run_name="A", dataset_version="ds", match={"rules": rules, "run_id": "run", "problems": []},
                    run={"limits": {"score_min": 0.05}, "run_name": "A"}, lock_folder=None)


def near(value: float | None, want: float, by: float = 4.0) -> bool:
    return value is not None and abs(value - want) <= by


@pytest.mark.parametrize("lag_ms", [60.0, -40.0])
def test_a_time_error_is_found_with_its_size_and_sign(lag_ms):
    got = T.compute("x", opened=drives(lag_ms / 1000))
    assert got["verdict"] == "time_error" and near(got["time"]["ms"], lag_ms) and near(got["heading"]["ms"], lag_ms)
    assert got["time"]["interval"][0] <= got["time"]["ms"] <= got["time"]["interval"][1]
    assert not check(got, schema("turning"))
    last = got["bins"][-1]                                          # and it is a line: the error grows with the turn rate
    assert near(last["error_deg"], last["turn_deg_s"] * lag_ms / 1000, 0.1) and abs(last["error_m"]) > abs(got["bins"][1]["error_m"])
    assert ("before" if lag_ms > 0 else "after") in T.render(got)


def test_no_time_error_also_with_other_errors():
    for run in (drives(), drives(push_m=0.8), drives(offset_deg=1.0)):  # too far away, and a sensor that is mounted turned: both are there when we drive straight too
        got = T.compute("x", opened=run)
        assert got["verdict"] == "none" and near(got["time"]["ms"], 0) and all(abs(b["error_deg"]) < 0.1 for b in got["bins"] if b["frames"] > 20)


def test_the_heading_is_a_reading_of_its_own_and_survives_boxes_the_wrong_way_round():
    got = T.compute("x", opened=drives(0.05, heading_lag_s=0.0, flip=True))
    assert near(got["time"]["ms"], 50) and near(got["heading"]["ms"], 0) and got["verdict"] == "position_only" and "heading does not" in T.render(got)


def test_what_is_lost_by_the_turn_is_told():
    got = T.compute("x", opened=drives(0.12, amplitude=40.0))           # 4.8 degrees: farther than 2 m beside the label from 24 m on
    assert got["bins"][0]["found"] == 1.0 and got["bins"][-1]["found"] < 0.8


@pytest.mark.parametrize("kw", [{"recs": 10}, {"amplitude": 3.0}, {"moving": True}, {"queue": True}])
def test_too_little_to_say_something(kw):
    got = T.compute("x", opened=drives(0.06, **kw))
    assert got["verdict"] == "too_few" and got["time"]["ms"] is None and "cannot be said" in T.render(got)
    assert not check(got, schema("turning"))


def test_manual_and_automatic_labels_are_not_mixed():
    run = drives(0.05, kinds=("manual", "auto"), recs=48)
    got = {k: T.compute("x", opened=run, label_kind=k) for k in ("manual", "auto")}
    assert all(g["label_kind"] == k and g["time"]["recordings"] == 24 for k, g in got.items())
    assert T.compute("x", opened=run)["time"]["recordings"] == 24
    with pytest.raises(Exception, match="no other labels"):
        T.compute("x", opened=run, label_kind="other")


def test_single_wild_frames_do_not_decide():
    rng = np.random.default_rng(3)
    rec = np.repeat([f"r{i}" for i in range(30)], 20)
    turn = rng.uniform(-20, 20, rec.size)
    error = 0.05 * turn + rng.normal(0, 0.05, rec.size)
    error[::25] = 8.0
    assert near(T.fit(turn, error, rec)[0]["ms"], 50, 3)
    one, _ = T.fit(np.full(rec.size, 8.0), error, rec)                     # no spread in the turn rate: no line
    assert one["ms"] is None and T.verdict(one) == "too_few"


def test_the_verdict_says_none_only_when_a_harmful_error_is_ruled_out():
    at = lambda ms, low, high: T.verdict({"ms": ms, "interval": [low, high]})  # noqa: E731
    assert [at(30, 10, 50), at(4, 1, 7), at(5, -5, 15), at(22, -4, 49), at(9, 1, 49)] == ["time_error", "none", "none", "unclear", "unclear"]
    both = lambda ms: T.verdict({"ms": 50.0, "interval": [49.9, 50.1]}, {"ms": ms, "interval": [ms - 0.1, ms + 0.1]})  # noqa: E731
    assert [both(49.0), both(40.0), both(0.0)] == ["time_error", "time_error", "position_only"]


@pytest.mark.parametrize("inside", [0.15, 0.3, 0.7, 0.85])
def test_vehicles_on_one_side_of_the_curve_do_not_change_the_time(inside):
    """We drive while we turn, and the boxes may sit too far forward: both look like turning when the vehicles stand on one side."""
    got = T.compute("x", opened=drives(0.05, inside=inside, forward_m=0.3, recs=40))
    assert got["verdict"] == "time_error" and near(got["time"]["ms"], 50) and got["time"]["interval"][0] <= 50.5 and got["time"]["interval"][1] >= 49.5
    got = T.compute("x", opened=drives(0.0, inside=inside, forward_m=0.3, recs=40))
    assert got["verdict"] == "none" and near(got["time"]["ms"], 0) and got["by_recording"]["off"] == 0


def test_an_error_in_some_recordings_only_is_not_called_none():
    got = T.compute("x", opened=drives(lambda r, _f: 0.05 if r % 5 == 0 else 0.0, recs=40))
    assert got["verdict"] == "some_recordings" and (got["by_recording"]["measured"], got["by_recording"]["off"], got["by_recording"]["late"]) == (40, 8, 8)
    assert {r["recording_key"] for r in got["by_recording"]["worst"]} == {f"r{i}" for i in range(0, 40, 5)} and not check(got, schema("turning"))
    got = T.compute("x", opened=drives(lambda r, _f: 0.05 if r % 2 else -0.05, recs=40))        # late and early cancel each other
    assert got["verdict"] == "some_recordings" and got["by_recording"]["late"] == 20 and "on their own" in T.render(got)


def test_an_error_that_changes_from_frame_to_frame_shows_in_the_spread():
    got = T.compute("x", opened=drives(lambda _r, f: 0.05 if f % 2 else -0.05, recs=40))
    assert got["bins"][-1]["spread_m"] > 0.3 and got["bins"][-1]["spread_m"] > 2 * got["bins"][0]["spread_m"]  # some of it is there without turning: we drive
    assert T.compute("x", opened=drives(recs=40))["bins"][-1]["spread_m"] < 0.1


def test_the_command_on_a_store(tmp_path):
    out = str(tmp_path / "s")
    assert app.build(reader="synthetic", data="basic", out=out).exit_code == 0
    assert app.add_run(store=out, data=out, reader="synthetic", run_name="night").exit_code == 0
    assert app.match(store=out, workers=1).exit_code in (0, 1)
    res = app.turning(store=out, run="night")
    assert res.exit_code == 0, res.problems
    assert res.result["run_name"] == "night" and res.result["verdict"] == "too_few" and not check(res.result, schema("turning"))
    assert app.turning(store=out, run="nobody").exit_code == 2
