"""The judging table (aeb/classify.py, judge.py): scenes that a verdict from single events got wrong, and properties over random scenes.

Hand calculation used throughout: ego 15 m/s, car standing at 60 m, 4.0 m long. The function reacts from about 2 s on (gap about 29 m) and the
car is gone at 3.6 s. "10 Hz" unless a test says otherwise."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import aeb_helpers as H
import helpers
import pytest
import test_aeb_judge as J
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import judge as JD
from gtdebug_backend.aeb import render as RD
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb.classify import RefEvent
from gtdebug_backend.aeb.model import AebObject, FrameInput
from gtdebug_backend.aeb.simulator import run_sequence

DEF, NONE = J.DEF, J.NONE
RATES = pytest.mark.parametrize("dt,n", [(1 / 15, 61), (0.5, 9)], ids=["15Hz", "2Hz"])       # both 4.0 s long


def _car(t: float, **kw: Any) -> list[dict]:
    return [J._car_label(J._standing(t), **kw)] if t < 3.6 else [J._far_label(t)]


def _box(t: float, tid: int = 7) -> list[dict]:
    return [J._car_box(J._standing(t), tid)] if t < 3.6 else []


def _report(tmp_path: Any, lab: Callable, det: Callable, **kw: Any) -> dict:
    setting = kw.pop("setting", None)
    return RP.run_report(J._run(tmp_path, lab, det, **kw), DEF, run_setting=setting)


def _row(rep: dict) -> dict:
    return rep["sequences"][0]


def _classes(rep: dict) -> list[str]:
    return [e["classify"]["class"] for e in _row(rep)["events"]]


# ------------------------------------------------------------------------------------------------ what the model side can hide
@RATES
def test_an_untracked_car_ahead_is_no_pass_because_of_a_tracked_car_aside(tmp_path, dt, n):
    det = lambda t: [helpers.det(1, 1, 0, 0.9, 40.0, 20.0, track_id=3), *_box(t, -1)]                    # noqa: E731
    q = _row(_report(tmp_path / "a", J._nothing, det, dt=dt, n=n, setting=NONE))
    assert q["verdict"]["verdict"] == "NOT_TESTABLE" and "track ids" in q["verdict"]["detail"]
    q = _row(_report(tmp_path / "b", _car, det, dt=dt, n=n))
    assert q["missed_references"] == [] and len(q["not_judged_references"]) == 1 and q["judged_s"] == 0.0
    if dt < 0.5:                                          # 2 Hz: the last critical frame is the end of the evidence, "too short" comes first
        assert "track ids" in q["not_judged_references"][0]["reason"]


def test_ego_motion_lost_every_third_frame_is_no_pass_with_a_car_ahead(tmp_path):
    ego = lambda k: {} if k % 3 == 2 else J._ego(15.0)                                                    # noqa: E731
    q = _row(_report(tmp_path / "a", J._nothing, _box, ego=ego, setting=NONE))
    assert q["events"] == [] and q["verdict"]["verdict"] == "NOT_TESTABLE" and "ego motion" in q["verdict"]["detail"] and q["tested_s"] == 0.0
    # without any object nothing can hide in a gap of 0.2 s (= the persistence): 13 lost frames (2, 5, ... 38) count as tested, and it is said
    q = _row(_report(tmp_path / "b", J._nothing, J._nothing, ego=ego, setting=NONE))
    assert (q["verdict"]["verdict"], q["tested_s"], q["bridged_frames"]) == ("PASS", 4.0, 13) and any("13 frame(s) without ego motion" in w for w in q["warnings"])


@RATES
def test_a_detection_without_velocity_is_not_a_standing_object(tmp_path, dt, n):
    def det(t: float) -> list[dict]:
        return [{k: v for k, v in d.items() if k != "velocity"} for d in _box(t)]
    q = _row(_report(tmp_path / "a", J._nothing, det, dt=dt, n=n, setting=NONE))
    assert q["events"] == [] and q["verdict"]["verdict"] == "NOT_TESTABLE" and "no speed" in q["verdict"]["detail"] and "Fix:" in q["verdict"]["detail"]
    q = _row(_report(tmp_path / "b", _car, det, dt=dt, n=n))
    assert q["missed_references"] == [] and len(q["not_judged_references"]) == 1


def test_an_id_lost_before_the_danger_also_hides_an_activation(tmp_path):
    # the car is only predicted until 2.2 s: critical in 2 frames (2.1 and 2.2 s); its id is missing at 2.0 s, so the persistence of 0.2 s starts again at 2.1 s
    det = lambda t: _box(t, -1 if 1.95 < t < 2.05 else 7) if t < 2.25 else []                              # noqa: E731
    q = _row(_report(tmp_path, J._nothing, det, setting=NONE))
    assert q["events"] == [] and q["verdict"]["verdict"] == "NOT_TESTABLE"


def test_the_velocity_flag_of_a_detection_is_only_set_when_it_is_missing():
    from gtdebug_backend.namespaces.det3d import prepare_frame
    fr = {"gt": [], "detections": [{"id": 0}, {"id": 1, "velocity": [0.0, 0.0]}]}
    prepare_frame(fr)
    assert fr["detections"] == [{"id": 0, "track_id": -1, "velocity": [0.0, 0.0], "velocity_missing": True}, {"id": 1, "track_id": -1, "velocity": [0.0, 0.0]}]


# ------------------------------------------------------------------------------------------------ place
@RATES
def test_two_critical_cars_the_model_sees_only_the_rear_one(tmp_path, dt, n):
    lab = lambda t: [J._car_label(J._standing(t)), helpers.gt(1, 0, J._standing(t) + 5.0, 0.0, track_id=6)] if t < 3.6 else [J._far_label(t)]     # noqa: E731
    q = _row(rep := _report(tmp_path, lab, lambda t: [J._car_box(J._standing(t) + 5.0)] if t < 3.6 else [], dt=dt, n=n))
    # both cars are a reason to brake, and the car brakes: right (5 m later than for the nearer one = 5 / 15 = 0.33 s), nothing missed
    assert _classes(rep) == ["true"] and q["missed_references"] == []


def test_a_new_track_id_keeps_the_object(tmp_path):
    # the id changes more than 1 s (the match window) after the activation starts (2.1 s for the car, 1.7 s for the ghost)
    assert _classes(rep := _report(tmp_path / "a", _car, lambda t: _box(t, 7 if t < 3.15 else 8))) == ["true"] and _row(rep)["missed_references"] == []
    # a ghost 6 m nearer than the car; the car itself is not predicted: a false activation and a miss, also with the new id
    rep = _report(tmp_path / "b", _car, lambda t: [J._car_box(J._standing(t) - 6.0, 7 if t < 2.75 else 8)] if t < 3.1 else [])
    assert set(_classes(rep)) == {"false"} and len(_row(rep)["missed_references"]) == 1


def test_a_long_truck_is_the_same_object(tmp_path):
    # label: 16 m long, centre at x + 8; box: only its rear 8 m, centre at x + 4. Centres 4 m apart (> 2.5 m), but the box centre is in the label.
    lab = lambda t: [helpers.gt(0, 1, J._standing(t) + 8.0, 0.0, track_id=5, size=(16.0, 2.5, 3.5))] if t < 3.6 else [J._far_label(t)]     # noqa: E731
    det = lambda t: [helpers.det(0, 0, 1, 0.9, J._standing(t) + 4.0, 0.0, track_id=7, size=(8.0, 2.5, 3.5))] if t < 3.6 else []             # noqa: E731
    assert _classes(_report(tmp_path, lab, det)) == ["true"]


def test_an_expected_activation_on_a_ghost_is_no_pass(tmp_path):
    want = EX.parse_setting("activation:2-3.5")
    ghost = lambda t: [J._car_box(J._standing(t) - 6.0)] if t < 3.1 else []                                 # noqa: E731
    rep = _report(tmp_path / "a", _car, ghost, setting=want)
    assert _classes(rep) == ["false"] and _row(rep)["verdict"]["verdict"] == "MISSED" and len(_row(rep)["missed_references"]) == 1
    assert _row(_report(tmp_path / "b", _car, _box, setting=want))["verdict"]["verdict"] == "PASS"
    rep = _report(tmp_path / "c", lambda t: [J._no_speed(J._standing(t))] if t < 3.6 else [J._far_label(t)], _box, setting=want)
    assert _classes(rep) == ["not_judged"] and _row(rep)["verdict"]["verdict"] == "NOT_TESTABLE"
    assert _row(_report(tmp_path / "d", J._nothing, _box, setting=want))["verdict"]["verdict"] == "PASS"      # no labels: only the time, and marked so
    assert _row(_report(tmp_path / "e", J._nothing, _box, setting=want))["events"][0]["classify"]["basis"] == "time"


# ------------------------------------------------------------------------------------------------ what the labels leave open
def test_a_critical_label_without_speed_leaves_missed_unknown(tmp_path):
    lab = lambda t: [J._far_label(t)] + ([J._no_speed(J._standing(t))] if t < 3.6 else [])                  # noqa: E731
    rep = _report(tmp_path, lab, J._nothing)
    assert _row(rep)["judged_s"] == 0.0 and rep["summary"]["missed"]["judged_sequences"] == 0 and RD.missed_cell(_row(rep)) == "not known (judged 0.0 of 4.0 s)"


@pytest.mark.parametrize("keep", [lambda k: k % 7 == 0, lambda k: k % 3 != 2], ids=["2Hz_labels", "every_third_dropped"])
def test_labels_sparser_than_the_run(tmp_path, keep):
    # 15 Hz run, 4.0 s. The labels exist only in some frames; the others are unknown, not empty.
    lab = lambda t: _car(t) if keep(round(t * 15)) else []                                                    # noqa: E731
    assert _classes(rep := _report(tmp_path / "a", lab, _box, dt=1 / 15, n=61)) == ["true"] and _row(rep)["missed_references"] == []
    rep = _report(tmp_path / "b", lab, J._nothing, dt=1 / 15, n=61)
    q = _row(rep)
    assert q["missed_references"] == [] and len(q["not_judged_references"]) == 1 and q["judged_s"] < 4.0
    assert any("have no label" in w and "Fix:" in w for w in q["warnings"])
    ghost = _report(tmp_path / "c", lab, lambda t: [helpers.det(0, 0, 0, 0.9, J._standing(t) - 12.0, 0.0, track_id=7)] if t < 2.7 else [], dt=1 / 15, n=61)
    assert set(_classes(ghost)) == {"false"}              # the gaps do not hide a ghost: no label object is near it


def test_an_activation_in_frames_without_labels_is_not_judged(tmp_path):
    rep = _report(tmp_path, lambda t: [J._far_label(t)] if t < 1.0 else [], _box)
    assert _classes(rep) == ["not_judged"] and _row(rep)["events"][0]["classify"]["reason"] == "no_label_frame"


def test_a_clip_that_ends_right_after_the_label_activation_is_no_miss(tmp_path):
    full = _row(_report(tmp_path / "a", _car, J._nothing))["missed_references"][0]
    # the allowed delay is 0.3 s: a clip that ends 0.2 s after the label activation cannot say "missed", one that ends 0.3 s after it can
    short = _row(_report(tmp_path / "b", _car, J._nothing, n=full["index"] + 3))
    assert short["missed_references"] == [] and "too short" in short["not_judged_references"][0]["reason"]
    assert len(_row(_report(tmp_path / "c", _car, J._nothing, n=full["index"] + 4))["missed_references"]) == 1


def test_a_harmless_label_before_a_long_gap_does_not_refute(tmp_path):
    # 2 Hz. The model says "stands" at 25 m and activates; the labels say "drives with the ego" until 1.0 s, then there are none for 2.5 s
    lab = lambda t: [{**J._car_label(25.0), "velocity": [15.0, 0.0]}] if t < 1.1 or t > 3.6 else []           # noqa: E731
    rep = _report(tmp_path, lab, lambda t: [J._car_box(25.0)], dt=0.5, n=9)
    assert set(_classes(rep)) == {"not_judged"}


def test_a_ghost_followed_by_an_object_without_labels_is_not_judged(tmp_path):
    # one activation, two objects: a ghost until 1.7 s where labels say "nothing here", then the real car (from 2.1 s on) in frames without labels
    det = lambda t: _box(t) + ([helpers.det(1, 1, 0, 0.9, J._standing(t) - 30.0, 0.0, track_id=9)] if t < 1.8 else [])             # noqa: E731
    rep = _report(tmp_path, lambda t: [J._far_label(t)] if t < 1.85 else [], det)
    assert _classes(rep) == ["not_judged"]


# ------------------------------------------------------------------------------------------------ counting
def test_an_activation_long_before_the_window_is_one_thing_everywhere():
    # active 1.0 to 6.0 s, expected 5.0 to 6.0 s: it starts 4 s too early. Verdict and check use the same rule (the start).
    frs = [H.FrameInput("s", k, k * 0.1, H.ego(), ()) for k in range(80)]
    model = JD.model_side(frs, run_sequence(DEF, "s", frs).decisions, DEF)
    e = replace(run_sequence(DEF, "s", H.approaching(40, 40.0)).events[0], t_start_s=1.0, t_end_s=6.0)
    checks, _ = JD.check_events([e], model, None, [RefEvent("expectation", 5.0, 6.0)], "activation")
    v = EX.verdict(EX.Expectation("activation", 5.0, 6.0), [e], DEF.classify, "", {i: c["class"] for i, c in checks.items()})
    assert checks[e.event_id]["class"] == "false" and v["verdict"] == "MISSED"


def test_false_activations_and_exposure_come_from_the_same_sequences(tmp_path):
    neg = _row(_report(tmp_path / "a", J._nothing, J._nothing, setting=NONE))                    # 4.0 s known-negative, no activation
    pos = _row(_report(tmp_path / "b", J._nothing, _box, setting=EX.parse_setting("activation:0-0.5")))       # 1 activation outside its window
    s = RP.summarize([neg, pos])
    assert s["known_negative"]["false_activations"] == 0 and s["known_negative"]["per_hour"]["rate"] == 0.0 and s["unexpected_activations"] == 1


def test_one_missed_event_is_counted_once_with_its_sources(tmp_path):
    sig = {n: {"value": 1, "active": True} for n in ("brake_request", "aeb_active", "fcw_active")}
    run = J._run(tmp_path, _car, J._nothing, ego=lambda k: {**J._ego(15.0), **({"vehicle_signals": sig} if 22 <= k <= 34 else {})})
    rep = RP.run_report(run, DEF)
    m = _row(rep)["missed_references"]
    assert len(m) == 1 and rep["summary"]["missed"]["total"] == 1 and m[0]["kind"] == "gt" and len(m[0]["sources"]) == 4
    assert "bus aeb_active" in RP.render_markdown(rep)


def test_a_second_activation_on_the_same_label_is_not_late(tmp_path):
    # on time first; the box is lost for 0.8 s (longer than the hold of 0.5 s) and comes back with a new activation
    rep = _report(tmp_path, _car, lambda t: _box(t) if not 2.25 < t < 3.05 else [])
    es = [e["classify"] for e in _row(rep)["events"]]
    assert [e["class"] for e in es] == ["true", "true"] and [e["late"] for e in es] == [False, False] and es[1]["offset_s"] > 0.3


def test_an_old_report_does_not_say_zero_missed(tmp_path):
    old = J._old_rule(_report(tmp_path, _car, _box))
    assert RD.missed_cell(_row(old)) == "not known"


# ------------------------------------------------------------------------------------------------ single lost frames, coverage
def _drop(k0: int) -> Callable[[int], dict]:
    return lambda k: {} if k == k0 else J._ego(15.0)


def test_one_lost_ego_frame_at_15_hz_changes_nothing(tmp_path):
    # frame 10 of 61 (0.67 s) is lost: its neighbours are 2 / 15 = 0.13 s apart (< 0.2 s), the car is 50 m away (more than 2.6 s): nothing can hide there
    q = _row(rep := _report(tmp_path / "a", _car, _box, dt=1 / 15, n=61, ego=_drop(10)))
    full = _row(_report(tmp_path / "b", _car, _box, dt=1 / 15, n=61))
    assert _classes(rep) == ["true"] and q["events"][0]["t_start_s"] == full["events"][0]["t_start_s"]
    assert (q["tested_s"], q["judged_s"], q["bridged_frames"], q["missed_references"]) == (4.0, full["judged_s"], 1, [])
    assert full["judged_s"] == 3.533                       # the label ends there while the car is still ahead
    q = _row(rep := _report(tmp_path / "c", J._nothing, J._nothing, dt=1 / 15, n=61, ego=_drop(10), setting=NONE))
    assert (q["verdict"]["verdict"], q["tested_s"]) == ("PASS", 4.0) and rep["summary"]["untested_s"] == 0.0


def test_a_lost_frame_beside_a_critical_one_is_not_testable(tmp_path):
    # the box exists in frames 31 to 34 (2.07 to 2.27 s), critical in all: after 0.2 s = 3 frames it activates in frame 34. Without frame 33 it cannot
    det = lambda t: _box(t) if 2.05 < t < 2.3 else []                                                         # noqa: E731
    q = _row(_report(tmp_path / "a", J._nothing, det, dt=1 / 15, n=61, setting=NONE))
    assert [e["start_index"] for e in q["events"]] == [34] and q["verdict"]["verdict"] == "FALSE_ACTIVATION"
    q = _row(_report(tmp_path / "b", J._nothing, det, dt=1 / 15, n=61, ego=_drop(33), setting=NONE))
    assert q["events"] == [] and q["verdict"]["verdict"] == "NOT_TESTABLE" and q["tested_s"] == 0.0


def test_an_activation_inside_a_short_gap_is_not_a_pass_for_the_whole_sequence(tmp_path):
    # the box is critical in one frame only, 31 (2.07 s), then it is gone. With ego motion it activates there; without it the frame before is not critical,
    # but the car would become critical within the gap: the 2 / 15 s around frame 31 are not tested, 4.0 - 0.13 = 3.87 s are
    det = lambda t: _box(t) if t < 2.1 else []                                                                # noqa: E731
    assert _row(_report(tmp_path / "a", J._nothing, det, dt=1 / 15, n=61, setting=NONE))["verdict"]["verdict"] == "FALSE_ACTIVATION"
    q = _row(rep := _report(tmp_path / "b", J._nothing, det, dt=1 / 15, n=61, ego=_drop(31), setting=NONE))
    assert (q["verdict"]["verdict"], q["bridged_frames"]) == ("PASS", 0) and q["tested_s"] == pytest.approx(3.867, abs=1e-3)
    assert "**PASS**, tested 3.8 of 4.0 s" in RP.render_markdown(rep) and rep["summary"]["known_negative"]["untested_s"] == pytest.approx(0.133, abs=1e-3)


def test_one_lost_ego_frame_at_2_hz_costs_its_time_only(tmp_path):
    # 9 frames, 4.0 s; frame 2 (1.0 s) lost: its neighbours are 1.0 s apart, longer than 0.2 s. Tested: 0 to 0.5 s and 1.5 to 4.0 s = 3.0 s, 45 m at 15 m/s
    q = _row(rep := _report(tmp_path / "a", J._nothing, J._nothing, dt=0.5, n=9, ego=_drop(2), setting=NONE))
    assert (q["verdict"]["verdict"], q["tested_s"], q["tested_m"], q["not_tested_frames"]) == ("PASS", 3.0, 45.0, {"no_ego": 1})
    md, page = RP.render_markdown(rep), RP.render_html(rep)
    assert "**PASS**, tested 3.0 of 4.0 s" in md and "- not tested: 1.0 s" in md and "tested 3.0 of 4.0 s" in page
    # with labels in every frame the warning names the ego motion, not the labels
    q = _row(_report(tmp_path / "l", lambda t: [J._far_label(t)], J._nothing, dt=0.5, n=9, ego=_drop(2)))
    assert q["judged_s"] == 3.0 and not any("have no label" in w for w in q["warnings"]) and any("ego motion missing in 1 of 9" in w for w in q["warnings"])
    # an activation expected exactly there cannot be judged; one expected at 3.0 to 3.5 s (window 2.0 to 4.5 s) can
    for window, want in (("0.5-1.5", "NOT_TESTABLE"), ("3-3.5", "MISSED")):
        q = _row(_report(tmp_path / want, J._nothing, J._nothing, dt=0.5, n=9, ego=_drop(2), setting=EX.parse_setting(f"activation:{window}")))
        assert q["verdict"]["verdict"] == want


def test_an_expected_activation_without_a_time_can_lie_in_the_untested_part(tmp_path):
    want = EX.parse_setting("activation")
    q = _row(_report(tmp_path / "a", J._nothing, J._nothing, dt=0.5, n=9, ego=_drop(2), setting=want))
    assert q["verdict"]["verdict"] == "NOT_TESTABLE" and q["missed_references"] == [] and len(q["not_judged_references"]) == 1
    assert _row(_report(tmp_path / "b", J._nothing, J._nothing, dt=0.5, n=9, setting=want))["verdict"]["verdict"] == "MISSED"


def test_labels_at_2_hz_in_a_15_hz_run_show_that_nothing_is_judged(tmp_path):
    # labels in frames 0, 7, ... 56: 0.47 s apart, longer than 0.2 s, so no unbroken 0.2 s with labels: a miss could not be seen anywhere
    rep = _report(tmp_path, lambda t: [J._far_label(t)] if round(t * 15) % 7 == 0 else [], J._nothing, dt=1 / 15, n=61)
    q = _row(rep)
    assert (q["judged_s"], q["tested_s"]) == (0.0, 4.0) and "not known (judged 0.0 of 4.0 s)" in RP.render_markdown(rep)
    assert any("52 of 61 frames have no label" in w for w in q["warnings"])


def test_labels_that_end_early_are_judged_until_there(tmp_path):
    # 10 Hz, labels in frames 0 to 20 (2.0 s): 2.0 of 4.0 s judged
    rep = _report(tmp_path, lambda t: [J._far_label(t)] if t < 2.05 else [], J._nothing)
    assert _row(rep)["judged_s"] == 2.0 and "0 in the judged 2.0 of 4.0 s" in RP.render_markdown(rep)


def test_labels_that_start_after_the_first_frames_are_found(tmp_path):
    # labels in frames 6, 13, 20, ... only; the box stands 8 m behind the car (> 2.5 m, not the same object): a ghost, not the expected activation
    run = J._run(tmp_path, lambda t: _car(t) if round(t * 15) % 7 == 6 else [], lambda t: [J._car_box(J._standing(t) + 8.0)] if t < 3.6 else [], dt=1 / 15, n=61)
    want = EX.parse_setting("activation:2-3.5")
    auto, on = (RP.run_report(run, DEF, run_setting=want, gt=g) for g in ("auto", "on"))
    assert auto["run"]["has_gt"] is True and auto["sequences"] == on["sequences"]
    assert _classes(auto) == ["false"] and _row(auto)["verdict"]["verdict"] == "MISSED"


@pytest.mark.parametrize("y,until,judged", [(0.0, 9.0, 0.0), (0.0, 1.05, 2.9), (20.0, 9.0, 4.0)], ids=["ahead", "ahead_until_1s", "aside"])
def test_an_ignore_box_ahead_leaves_missed_unknown(tmp_path, y, until, judged):
    # ignore box 30 m ahead: at 41.7 + 15 m/s it would be here in about 0.5 s (< 1.6 s). In frames 0 to 10 only: judged from 1.1 to 4.0 s
    rep = _report(tmp_path, lambda t: [J._far_label(t)] + ([helpers.gt(1, 0, 30.0, y, ignore=True)] if t < until else []), J._nothing)
    q = _row(rep)
    assert q["judged_s"] == pytest.approx(judged) and any("an ignore region ahead" in w for w in q["warnings"]) == (judged < 4.0)


def test_a_label_that_ends_before_the_danger_is_not_judged_there(tmp_path):
    # last label at 1.9 s; moved on it is critical from 2.1 s and followed until 1.9 + 1.0 = 2.9 s. Judged: 0 to 2.0 s and 3.0 to 4.0 s = 3.0 s
    rep = _report(tmp_path, lambda t: [J._far_label(t)] + ([J._car_label(J._standing(t))] if t < 1.95 else []), J._nothing)
    assert _row(rep)["judged_s"] == pytest.approx(3.0) and "0 in the judged 3.0 of 4.0 s" in RP.render_markdown(rep)


def test_hints_for_new_ids_early_activations_and_a_window_after_the_end(tmp_path):
    n = iter(range(100, 999))
    q = _row(_report(tmp_path / "a", J._nothing, lambda t: _box(t, next(n)), setting=NONE))
    assert q["events"] == [] and any("almost every track id is new" in w for w in q["warnings"])
    # the activation starts at 2.1 s, the window at 3.0 s: 0.9 s early
    q = _row(rep := _report(tmp_path / "b", J._nothing, _box, setting=EX.parse_setting("activation:3-3.5")))
    assert q["events"][0]["classify"]["offset_s"] == pytest.approx(-0.9) and "-0.90 s early" in RP.render_markdown(rep)
    q = _row(_report(tmp_path / "c", J._nothing, J._nothing, setting=EX.parse_setting("activation:9-10")))
    assert q["verdict"]["verdict"] == "NOT_TESTABLE" and "after the end of the recording (4.0 s)" in q["verdict"]["detail"]


@pytest.mark.parametrize("signals,word", [(("brake_request",), "braked"), (("fcw_active",), "warned")])
def test_a_bus_signal_against_the_labels_shows_both(tmp_path, signals, word):
    # the label drives with the ego (no reason to brake), the box stands; the bus signal is active all the time
    sig = {"vehicle_signals": {n: {"value": 1, "active": True} for n in signals}}
    rep = RP.run_report(J._run(tmp_path, lambda t: [{**J._car_label(25.0), "velocity": [15.0, 0.0]}], lambda t: [J._car_box(25.0)],
                               ego=lambda k: {**J._ego(15.0), **sig}), DEF)
    e = _row(rep)["events"][0]
    assert (e["triage"], e["classify"]["class"]) == ("real_critical", "false")
    assert f"the bus {word}, the labels show no reason" in RP.render_markdown(rep)


# ------------------------------------------------------------------------------------------------ properties over random scenes
@dataclass
class _Labels:
    frames: list[FrameInput]
    ignored: dict[int, tuple[AebObject, ...]]


@dataclass
class _Result:
    events: int
    classes: list[str]
    missed: int
    unclear: int
    labels: JD.LabelSide | None
    verdicts: dict[str, str]
    tested_s: float
    model: JD.ModelSide


def _judge(pred: list[FrameInput], gt: list[FrameInput]) -> _Result:
    res = run_sequence(DEF, "s", pred)
    model = JD.model_side(pred, res.decisions, DEF)
    labels = JD.label_side(_Labels(gt, {}), RP.gt_params(DEF))
    checks, _ = JD.check_events(res.events, model, labels, [], "unknown")
    lost, unclear = JD.expected(res.events, checks, model, labels, [])
    verdicts = {}
    for kind in ("none", "activation"):
        c, _ = JD.check_events(res.events, model, labels, [RefEvent("expectation", 0.0, 99.0)] if kind == "activation" else [], kind)
        verdicts[kind] = EX.verdict(EX.Expectation(kind), res.events, DEF.classify, model.why_not(*((0.0, 99.0) if kind == "activation" else ())), {i: x["class"] for i, x in c.items()})["verdict"]
    assert set(checks) == {e.event_id for e in res.events}
    return _Result(len(res.events), [c["class"] for c in checks.values()], len(lost), len(unclear), labels, verdicts, model.seconds(), model)


def _scene(rng: random.Random, dt: float) -> tuple[list[FrameInput], list[FrameInput]]:
    """(predictions, labels) of 5 s: 1 to 3 labelled objects; the model misses some, places some wrong, sees some late, and adds ghosts."""
    speed = rng.uniform(8, 20)
    things = [(rng.uniform(20, 70), rng.choice([0.0, 0.0, 1.0, 5.0, -8.0]), rng.uniform(0, speed) * rng.choice([0, 0, 1]), rng.choice(["car", "car", "truck", "cyclist"]))
              for _ in range(rng.randint(1, 3))]
    ghosts = [(rng.uniform(20, 60), 0.0, 0.0, "car") for _ in range(rng.randint(0, 1))]
    how = [(rng.random() < 0.7, rng.choice([0.0, 0.0, 0.5, 6.0]), rng.uniform(0, 2)) for _ in things]
    pred, gt = [], []
    for k in range(round(5 / dt) + 1):
        t = k * dt

        def at(i: int, x0: float, y: float, v: float, cls: str, dx: float = 0.0, t: float = t, k: int = k) -> list[AebObject]:
            x = x0 + (v - speed) * t
            return [H.obj(i, x + dx, y, v, 0.0, cls, age=k, age_s=t)] if x > -5 else []
        g = [o for i, (x0, y, v, c) in enumerate(things) for o in at(i, x0, y, v, c)]
        p = [o for i, ((x0, y, v, c), (seen, dx, t0)) in enumerate(zip(things, how, strict=True)) if seen and t >= t0 for o in at(i, x0, y, v, c, dx)]
        p += [o for i, (x0, y, v, c) in enumerate(ghosts) for o in at(20 + i, x0, y, v, c)]
        gt.append(FrameInput("s", k, t, H.ego(speed), tuple(g)))
        pred.append(FrameInput("s", k, t, H.ego(speed), tuple(p)))
    return pred, gt


def _without(frs: list[FrameInput], what: str, rng: random.Random, share: float) -> list[FrameInput]:
    hit = [rng.random() < share for _ in frs]
    lost_ego = replace(H.ego(0.0), source="none")

    def one(f: FrameInput) -> FrameInput:
        if what == "ego":
            return replace(f, ego=lost_ego)
        if what == "boxes":
            return replace(f, objects=())
        kw: dict[str, Any] = {"track_id": -1} if what == "track_id" else {"velocity_known": False}
        return replace(f, objects=tuple(replace(o, **kw) for o in f.objects))
    return [one(f) if h else f for f, h in zip(frs, hit, strict=True)]


SCENES = pytest.mark.parametrize("dt", [1 / 15, 0.5], ids=["15Hz", "2Hz"])


@SCENES
def test_every_activation_and_every_critical_stretch_has_exactly_one_result(dt):
    rng, seen = random.Random(1), {"true": 0, "false": 0, "missed": 0}
    for _ in range(60):
        pred, gt = _scene(rng, dt)
        r = _judge(pred, gt)
        assert len(r.classes) == r.events and set(r.classes) <= {"true", "false", "not_judged"}
        assert r.labels is None or r.missed + r.unclear <= len(r.labels.episodes)
        keys = [(ep.track_id, k) for ep in (r.labels.episodes if r.labels else []) for k in ep.rows]
        assert len(keys) == len(set(keys))                                             # no critical frame belongs to two stretches
        crit = {(s.obj.track_id, k) for k, row in enumerate(r.labels.table if r.labels else []) for s in row if s.state == "critical"}
        assert crit <= set(keys)
        for c in r.classes:
            seen[c] = seen.get(c, 0) + 1
        seen["missed"] += r.missed
    assert min(seen["true"], seen["false"], seen["missed"]) >= 5, seen                 # the scenes do test something


@SCENES
def test_a_perfect_copy_has_no_false_and_no_missed(dt):
    rng, n = random.Random(2), 0
    for _ in range(60):
        _pred, gt = _scene(rng, dt)
        r = _judge(gt, gt)
        assert "false" not in r.classes and "not_judged" not in r.classes and r.missed == 0
        n += r.events
    assert n >= 20


@SCENES
def test_an_empty_prediction_misses_every_stretch_the_function_reacts_to(dt):
    rng, n = random.Random(3), 0
    for _ in range(60):
        _pred, gt = _scene(rng, dt)
        r = _judge([replace(f, objects=()) for f in gt], gt)
        assert r.labels is not None and r.missed + r.unclear == len(r.labels.episodes)
        # independent count: per label, alone in the scene, the function activates for at least 0.3 s, or the danger ends before the clip does
        want = 0
        for tid in {o.track_id for f in gt for o in f.objects}:
            alone = run_sequence(RP.gt_params(DEF), "s", [replace(f, objects=tuple(o for o in f.objects if o.track_id == tid)) for f in gt])
            on = [d for d in alone.decisions if d.raw_stage in ("partial", "full")]
            if on:
                gone = next((k for k, f in enumerate(gt) if f.t_s > on[-1].t_s and any(o.track_id == tid for o in f.objects)), None)
                want += gone is not None or on[-1].t_s - on[0].t_s >= 0.3 - 1e-6
        assert r.missed == want
        n += want
    assert n >= 20


@SCENES
@pytest.mark.parametrize("side,what", [("pred", "track_id"), ("pred", "speed"), ("both", "ego"), ("gt", "speed"), ("gt", "track_id"), ("gt", "boxes")])
def test_less_information_never_makes_a_verdict_better(dt, side, what):
    rng, bad = random.Random(4), 0
    for _ in range(40):
        pred, gt = _scene(rng, dt)
        full = _judge(pred, gt)
        seed, share = rng.random(), rng.choice([0.1, 0.4, 1.0]) if (side, what) != ("gt", "boxes") else rng.choice([0.1, 0.4, 0.8])
        p2 = _without(pred, what, random.Random(seed), share) if side in ("pred", "both") else pred
        g2 = _without(gt, what, random.Random(seed), share) if side in ("gt", "both") else gt
        less = _judge(p2, g2)
        for kind in ("none", "activation"):
            if kind == "activation" and less.labels is None:                              # no label left at all: only the time can decide (documented)
                continue
            if full.verdicts[kind] in ("FALSE_ACTIVATION", "MISSED"):
                bad += 1
                if less.verdicts[kind] in ("PASS", "PASS_WITH_EXTRA"):                      # never a silent PASS: only for a tested part that is smaller
                    assert kind == "none" and side != "gt" and less.tested_s < full.tested_s - 0.05, (full.verdicts, less.verdicts, less.tested_s)
        if side == "gt":                                                              # the same activations, judged with less
            assert all(b == "not_judged" or b == a for a, b in zip(full.classes, less.classes, strict=True)
                       if a != "not_judged"), (full.classes, less.classes)
            assert not any(a == "not_judged" and b == "true" for a, b in zip(full.classes, less.classes, strict=True))
        if full.missed and less.labels is not None:                                   # a miss never turns into "nothing missed"
            assert less.missed or less.unclear or not all(less.labels.judged())
    assert bad >= 5


@pytest.mark.parametrize("what", ["ego", "boxes"])
def test_one_lost_frame_changes_nothing_unless_something_critical_is_beside_it(what):
    """15 Hz, one frame without ego motion (both sides) or without labels. Quiet = nothing is critical from the frame before it until the
    persistence (0.2 s = 3 frames) after it, on either side."""
    rng, quiet_n, beside_n = random.Random(5), 0, 0
    for _ in range(60):
        pred, gt = _scene(rng, 1 / 15)
        full, k = _judge(pred, gt), rng.randrange(1, len(gt) - 1)
        lost = replace(H.ego(0.0), source="none")
        one = [replace(f, ego=lost) if what == "ego" else replace(f, objects=()) for f in gt]
        g2 = [*gt[:k], one[k], *gt[k + 1:]]
        p2 = [*pred[:k], replace(pred[k], ego=lost), *pred[k + 1:]] if what == "ego" else pred
        less = _judge(p2, g2)
        assert full.labels is not None and less.labels is not None

        def critical(j: int, model: JD.ModelSide = full.model, labels: JD.LabelSide = full.labels) -> tuple[bool, bool]:
            fd = model.decisions[j]
            return (any(JD.state_of(d, model.frames[j], fd, DEF)[0] == "critical" for d in fd.objects), any(s.state == "critical" for s in labels.table[j]))
        near = [critical(j) for j in range(k - 1, min(k + 5, len(gt)))]
        if not any(a or b for a, b in near):
            quiet_n += 1
            assert (less.classes, less.missed, less.unclear, less.verdicts) == (full.classes, full.missed, full.unclear, full.verdicts)
        if what == "ego" and (near[0][0] or near[2][0]):
            beside_n += 1
            assert less.model.cause[k] == "no_ego" and less.model.hides[k]
        if what == "boxes" and (near[0][1] or near[2][1]):
            beside_n += 1
            assert not less.labels.judged()[k]
    assert min(quiet_n, beside_n) >= 5, (quiet_n, beside_n)
