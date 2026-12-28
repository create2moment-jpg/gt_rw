"""What the AEB report may claim (aeb/judge.py, classify.py): the same moment for both objects, unknown stays unknown, nothing tested is
no pass, missed activations are shown. Made-up scenes with hand-calculated numbers: frames every 0.1 s, a car straight ahead.

The report tests use only ``run_report`` and the renderers, so the same file run on the old rule shows what each fix changed."""
from __future__ import annotations

import copy
import csv
import io
from collections.abc import Callable
from typing import Any

import aeb_helpers as H
import helpers
import pytest
from gtdebug_backend.aeb import batch_report as BR
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb import review as RV
from gtdebug_backend.aeb import review_store as RS
from gtdebug_backend.aeb import screen as SC
from gtdebug_backend.aeb import simulator as S
from gtdebug_backend.store import Run

DEF = PM.load_profile("default")
NONE = EX.parse_setting("none")
Boxes = Callable[[float], list[dict]]


def _ego(v: float) -> dict:
    return {"ego_motion": {"velocity": [v, 0.0], "yaw_rate": 0.0, "source": "test"}}


def _run(tmp_path: Any, gts: Boxes, dets: Boxes, n: int = 41, ego: Callable[[int], dict] = lambda k: _ego(15.0), dt: float = 0.1) -> Run:
    b = helpers.BundleBuilder(str(tmp_path), "made_up", nl=8, nm=0)
    for k in range(n):
        b.add_frame("s", k, gts(k * dt), dets(k * dt), extra={"timestamp_ns": round(k * dt * 1e9), **ego(k)})
    b.write()
    return Run(b.dir, "made_up")


def _standing(t: float) -> float:
    """x of a car standing 60 m ahead, seen from an ego driving 15 m/s."""
    return 60.0 - 15.0 * t


def _car_label(x: float, **kw: Any) -> dict:
    return helpers.gt(0, 0, x, 0.0, track_id=5, **kw)


def _car_box(x: float, track_id: int = 7) -> dict:
    return helpers.det(0, 0, 0, 0.9, x, 0.0, track_id=track_id)


def _far_label(t: float) -> dict:
    """A label far away to the side: the sequence has labels, but none at the car's place."""
    return helpers.gt(9, 0, 30.0, 30.0, track_id=99)


def _nothing(t: float) -> list[dict]:
    return []


def _only(rep: dict) -> tuple[dict, dict]:
    q = rep["sequences"][0]
    assert len(q["events"]) == 1, [e["event_id"] for e in q["events"]]
    return q, q["events"][0]


# ------------------------------------------------------------------------------------------------ 1. the same moment
def test_report_late_model_is_true_not_false_and_missed(tmp_path):
    # the model finds the standing car at 2.2 s; it needs 0.2 s to confirm: activation at 2.4 s. The label side is about 0.3 s earlier.
    rep = RP.run_report(_run(tmp_path, lambda t: [_car_label(_standing(t))] if t < 3.6 else [],
                             lambda t: [_car_box(_standing(t))] if 2.15 < t < 3.6 else []), DEF)
    q, e = _only(rep)
    assert e["t_start_s"] == pytest.approx(2.4)
    assert e["classify"]["class"] == "true" and e["triage"] == "real_critical" and q["missed_references"] == []
    assert 0.2 < e["classify"]["offset_s"] <= 0.5 and e["classify"]["basis"] == "same_time" and e["classify"]["distance_m"] == 0.0
    assert rep["summary"]["checks"]["true"] == 1 and rep["summary"]["missed"]["total"] == 0


# ------------------------------------------------------------------------------------------------ 2. unknown speed
def _no_speed(x: float) -> dict:
    g = _car_label(x)
    del g["velocity"]
    return g


def test_an_object_of_unknown_speed_is_never_a_target():
    from dataclasses import replace
    frs = H.approaching(40, 40.0)
    blind = [replace(f, objects=tuple(replace(o, velocity_known=False) for o in f.objects)) for f in frs]
    assert S.run_sequence(DEF, "s", frs).events and not S.run_sequence(DEF, "s", blind).events
    assert "unknown_speed" in S.run_sequence(DEF, "s", blind).decisions[5].objects[0].reasons


def test_a_label_without_speed_does_not_confirm_a_false_activation(tmp_path):
    # ego 20 m/s behind a car at 18 m/s, 30 m ahead: no reason to brake (it closes 2 m/s). The model says "standing" and activates.
    # The label has no speed. Taken as standing it "confirmed" the wrong activation.
    x = lambda t: 30.0 - 2.0 * t                                    # noqa: E731
    rep = RP.run_report(_run(tmp_path, lambda t: [_no_speed(x(t))], lambda t: [_car_box(x(t))], ego=lambda k: _ego(20.0)), DEF)
    q, e = _only(rep)
    assert e["triage"] == "not_judged" and e["classify"]["class"] == "not_judged" and e["classify"]["reason"] == "no_speed"
    assert q["missed_references"] == [] and q["judged_s"] == 0.0
    assert q["label_speed_unknown"] == {"objects": 1, "boxes": 41} and rep["summary"]["label_speed_unknown"] == {"objects": 1, "boxes": 41}
    assert any("41 label boxes (1 tracked objects) have no speed" in w for w in q["warnings"])
    assert "missed activations: not known" in RP.render_markdown(rep)


def test_a_label_without_speed_is_no_missed_activation(tmp_path):
    rep = RP.run_report(_run(tmp_path, lambda t: [_no_speed(_standing(t))] if t < 3.6 else [], _nothing), DEF)
    q = rep["sequences"][0]
    assert q["missed_references"] == [] and q["judged_s"] == 0.0


# ------------------------------------------------------------------------------------------------ 3. nothing tested is no pass
@pytest.mark.parametrize("case,words", [("no_track", "no track ids"), ("no_ego", "no ego motion"), ("standing", "2.8 to 41.7 m/s"),
                                        ("reversing", "2.8 to 41.7 m/s"), ("speed_only", "no ego motion")])
@pytest.mark.parametrize("expect", ["none", "unknown", "activation"])
def test_nothing_tested_is_not_testable(tmp_path, case, words, expect):
    ego = {"no_ego": {}, "standing": _ego(0.0), "reversing": _ego(-5.0), "speed_only": {"ego_motion": {"speed": 15.0}}}.get(case, _ego(15.0))
    tid = -1 if case == "no_track" else 7
    rep = RP.run_report(_run(tmp_path, _nothing, lambda t: [_car_box(_standing(t), tid)] if t < 3.6 else [], ego=lambda k: ego), DEF,
                        run_setting=EX.parse_setting(expect))
    q, s = rep["sequences"][0], rep["summary"]
    assert q["verdict"]["verdict"] == "NOT_TESTABLE" and words in q["verdict"]["detail"] and "Fix:" in q["verdict"]["detail"]
    assert q["tested_s"] == 0.0 and s["not_testable"] == 1 and s["missed"]["total"] == 0
    if expect == "none":                                                                # no exposure, so no rate that looks good
        assert s["known_negative"]["hours"] == 0.0 and s["known_negative"]["per_hour"]["rate"] is None
    md = RP.render_markdown(rep)
    assert "## Not testable" in md and "**PASS**" not in md


def test_only_the_tested_part_counts_as_exposure(tmp_path):
    # 41 frames = 4.0 s. The ego motion is missing in frames 0 to 19: tested from frame 20 to 40 = 2.0 s = 30 m at 15 m/s.
    rep = RP.run_report(_run(tmp_path, _nothing, _nothing, ego=lambda k: {} if k < 20 else _ego(15.0)), DEF, run_setting=NONE)
    q, kn = rep["sequences"][0], rep["summary"]["known_negative"]
    assert (q["verdict"]["verdict"], q["duration_s"], q["tested_s"], q["tested_m"]) == ("PASS", 4.0, 2.0, 30.0)
    assert q["not_tested_frames"] == {"no_ego": 20}
    assert kn["hours"] == round(2.0 / 3600, 4) and kn["km"] == 0.03


def test_an_untracked_object_that_would_activate_blocks_the_pass_there(tmp_path):
    # a tracked car far to the side, and an untracked one straight ahead: only the missing id keeps the second from an activation
    side = lambda t: helpers.det(1, 1, 0, 0.9, 40.0, 20.0, track_id=3)                   # noqa: E731
    rep = RP.run_report(_run(tmp_path, _nothing, lambda t: [side(t)] + ([_car_box(_standing(t), -1)] if t < 3.6 else [])), DEF, run_setting=NONE)
    # it is critical from 2.1 s until it is gone at 3.6 s: with an id it would activate in these 15 frames, before them it would not
    q = rep["sequences"][0]
    assert q["verdict"]["verdict"] == "NOT_TESTABLE" and "track ids" in q["verdict"]["detail"]
    assert q["not_tested_frames"] == {"no_track": 15} and q["tested_s"] == 0.0 and rep["summary"]["known_negative"]["hours"] == 0.0


def test_labels_missed_by_untestable_predictions_are_not_judged(tmp_path):
    rep = RP.run_report(_run(tmp_path, lambda t: [_car_label(_standing(t))] if t < 3.6 else [],
                             lambda t: [_car_box(_standing(t), -1)] if t < 3.6 else []), DEF)
    q = rep["sequences"][0]
    assert q["missed_references"] == [] and len(q["not_judged_references"]) == 1 and "track ids" in q["not_judged_references"][0]["reason"]


# ------------------------------------------------------------------------------------------------ 4. missed activations are visible
def test_a_missed_activation_is_in_every_output(tmp_path):
    rep = RP.run_report(_run(tmp_path, lambda t: [_car_label(_standing(t))] if t < 3.6 else [_far_label(t)], _nothing), DEF, run_signature={"a": 1})
    q = rep["sequences"][0]
    assert len(q["missed_references"]) == 1 and (q["judged_s"], q["tested_s"]) == (3.5, 4.0)     # after its last label (3.5 s) the car would still be ahead: not judged
    m = q["missed_references"][0]
    # the label side brakes at about 2 s, when the car is about 30 m away
    assert m["kind"] == "gt" and m["track_id"] == 5 and m["index"] == round(m["t0_s"] * 10) and m["range_m"] == pytest.approx(_standing(m["t0_s"]), abs=0.05)
    assert rep["summary"]["missed"] == {"total": 1, "by_kind": {"gt": 1}, "judged_sequences": 1, "judged_s": 3.5, "duration_s": 4.0, "not_judged": 0}
    md = RP.render_markdown(rep)
    assert "- missed activations: 1 in the judged 3.5 of 4.0 s (gt 1)" in md and "## Missed activations" in md and "track 5 at" in md
    row = next(csv.DictReader(io.StringIO(RP.render_sequences_csv(rep).decode())))
    assert row["missed"] == "1" and "<th>missed</th>" in RP.render_html(rep)
    doc = SC.screen_document([rep])
    assert doc["summary"]["missed"]["total"] == 1 and doc["per_run"][0]["missed"]["total"] == 1
    assert "- missed activations: 1 in the judged 3.5 of 4.0 s (gt 1)" in SC.render_markdown(doc)


# ------------------------------------------------------------------------------------------------ 5. ignore regions and labels
@pytest.mark.parametrize("box", [{"x": 0.0, "size": (4.0, 2.0, 1.5)}, {"x": 6.0, "size": (20.0, 8.0, 3.0)}])
def test_an_object_in_an_ignore_region_is_no_prediction_error(tmp_path, box):
    # once the ignore box is the car itself; once a 20 m long region whose centre is 6 m behind it (the car is inside)
    lab = lambda t: [_far_label(t), helpers.gt(0, 0, _standing(t) + box["x"], 0.0, ignore=True, size=box["size"])]          # noqa: E731
    rep = RP.run_report(_run(tmp_path, lab, lambda t: [_car_box(_standing(t))] if t < 3.6 else []), DEF)
    _q, e = _only(rep)
    assert e["triage"] == "ignore_region" and e["classify"]["class"] == "not_judged" and e["classify"]["reason"] == "ignore_region"
    assert any(r["rule"] == "label_cannot_judge" and "ignore region" in r["detail"] for r in e["rules"])


def test_an_object_without_any_label_is_still_a_prediction_error(tmp_path):
    rep = RP.run_report(_run(tmp_path, lambda t: [_far_label(t)], lambda t: [_car_box(_standing(t))] if t < 3.6 else []), DEF)
    _q, e = _only(rep)
    assert e["triage"] == "prediction_error" and (e["classify"]["class"], e["classify"]["reason"]) == ("false", "no_label")


def test_a_label_that_refutes_decides_only_without_an_ignore_region_at_the_same_place(tmp_path):
    # the label drives as fast as the ego: no reason to brake; the model says it stands. An ignore box 2 m further away is the same place too.
    def lab(t: float) -> list[dict]:
        return [{**_car_label(25.0), "velocity": [15.0, 0.0]}]
    _q, e = _only(RP.run_report(_run(tmp_path / "a", lab, lambda t: [_car_box(25.0)]), DEF))
    assert e["triage"] == "prediction_error" and e["classify"]["reason"] == "label_no_activation"
    both = _run(tmp_path / "b", lambda t: [*lab(t), helpers.gt(1, 0, 27.0, 0.0, ignore=True)], lambda t: [_car_box(25.0)])
    assert _only(RP.run_report(both, DEF))[1]["triage"] == "ignore_region"


def test_an_activation_without_labels_and_expectation_is_not_called_false(tmp_path):
    run = _run(tmp_path, _nothing, lambda t: [_car_box(_standing(t))] if t < 3.6 else [])
    assert _only(RP.run_report(run, DEF))[1]["classify"]["reason"] == "no_reference"
    known = _only(RP.run_report(run, DEF, run_setting=NONE))
    assert known[1]["classify"]["class"] == "false" and known[0]["verdict"]["verdict"] == "FALSE_ACTIVATION"


# ------------------------------------------------------------------------------------------------ 6. direction of travel, yaw rate
def test_reversing_drives_a_positive_distance_and_never_activates(tmp_path):
    rep = RP.run_report(_run(tmp_path, _nothing, lambda t: [_car_box(20.0)], ego=lambda k: _ego(-5.0)), DEF, run_setting=NONE)
    q = rep["sequences"][0]
    assert q["events"] == [] and q["distance_m"] == 20.0 and q["tested_m"] == 0.0            # 4.0 s at 5 m/s, none of it forward


def test_a_speed_without_direction_is_not_used_and_said(tmp_path):
    rep = RP.run_report(_run(tmp_path, _nothing, _nothing, ego=lambda k: {"ego_motion": {"speed": 15.0}}), DEF)
    assert any("forward or reverse is not known" in w for w in rep["sequences"][0]["warnings"])


def test_a_lost_yaw_rate_is_said(tmp_path):
    rep = RP.run_report(_run(tmp_path, _nothing, _nothing, ego=lambda k: {"ego_motion": {"velocity": [15.0, 0.0]}} if k < 10 else _ego(15.0)), DEF)
    assert any("yaw rate missing in 10 of 41 frames" in w for w in rep["sequences"][0]["warnings"])


# ------------------------------------------------------------------------------------------------ versions, review store
def _old_rule(rep: dict) -> dict:
    """The same report as the old rule wrote it: none of the new fields."""
    r = copy.deepcopy(rep)
    r["schema"] = "gtdebug.aeb.report/1"
    for k in ("untested_s", "tested_hours", "not_testable", "missed", "checks", "label_speed_unknown"):
        del r["summary"][k]
    for q in r["sequences"]:
        for k in ("tested_s", "tested_m", "not_tested_frames", "not_judged_references", "judged_s", "bridged_frames", "label_speed_unknown"):
            del q[k]
        q["missed_references"] = [{k: m[k] for k in ("kind", "t0_s", "t1_s", "label")} for m in q["missed_references"]]
        for e in q["events"]:
            e["classify"] = {k: e["classify"][k] for k in ("class", "ref_kind", "offset_s", "late")}
    return r


def test_an_old_report_stays_readable_and_is_marked(tmp_path):
    new = RP.run_report(_run(tmp_path, lambda t: [_car_label(_standing(t))] if t < 3.6 else [],
                             lambda t: [_car_box(_standing(t))] if t < 1.0 or 2.15 < t < 3.6 else []), DEF, run_signature={"a": 1})
    old = _old_rule(new)
    assert new["schema"] == "gtdebug.aeb.report/2" and RP.report_key(new)
    for text in (RP.render_markdown(old), RP.render_html(old), SC.render_markdown(SC.screen_document([old, new]))):
        assert "Judged by the old rule" in text and "Fix: run the report again" in text
    assert RP.render_events_csv(old) and RP.render_sequences_csv(old)
    assert "Judged by the old rule" not in RP.render_markdown(new)


def test_a_recording_that_could_not_be_tested_gives_no_exposure_to_the_night(tmp_path):
    run = _run(tmp_path, _nothing, lambda t: [_car_box(_standing(t), -1)] if t < 3.6 else [])
    rep = RP.run_report(run, DEF, run_setting=NONE)
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        RV.ingest_run(run, DEF, rep, st, str(tmp_path / "clips"), batch="b", night="n", recording="rec", clips=False)
        doc = BR.batch_document(st, "b")
    assert doc["known_negative_exposure"]["hours"] == 0.0 and doc["known_negative_exposure"]["per_hour"]["rate"] is None
    assert doc["recordings"]["not_tested"] == 1 and "could not be tested" in BR.render_html(doc)
