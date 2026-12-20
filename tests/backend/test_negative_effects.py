"""Negative-effect report (MI-T-06): recall rows with paired bootstrap intervals, the control rule on GT tracks, first-detection delay,
false positives, the verdict (never a false pass, no fail on noise), speed of labels without velocity, refusals of incomparable runs,
determinism, and the HTTP routes with the feature switch."""
from __future__ import annotations

import http.client
import json
import math
import os
import threading
import time
from typing import Any

import helpers
import negative_effects_helpers as H
import pytest
from gtdebug_backend import analysis, ext
from gtdebug_backend.jobs.kinds import run_signature
from gtdebug_backend.negative_effects import job as JOB
from gtdebug_backend.negative_effects import report as RP
from gtdebug_backend.negative_effects import stats as ST
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings import registry as R
from gtdebug_backend.store import BadRequest, Store

WS = helpers.WS
SETTINGS = JOB.settings_values()


@pytest.fixture(scope="module")
def store() -> Store:
    return Store(H.ne_runs())


@pytest.fixture()
def reg(tmp_path):
    """A private settings registry (its own user file): a test may change settings without touching the user's."""
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    yield R.registry()
    R.set_registry(prev)


def _spec(store: Store, a: str, b: str, control: list[str] | None = None, s: dict | None = None):
    ra, rb = store.get(a), store.get(b)
    info = JOB.comparability(ra, rb)
    spec = JOB.NegativeEffectsSpec(ra, rb, {"dist_thr": 2.0, "score_thr": 0.3}, control or [], (run_signature(ra), run_signature(rb)), info,
                                   {**SETTINGS, **(s or {})})
    return spec, info, ra, rb


def _scan(store: Store, a: str, b: str, control: list[str] | None = None, s: dict | None = None) -> dict:
    """The report computed directly (no job layer): comparability, one scan per common sequence, merge."""
    spec, info, ra, rb = _spec(store, a, b, control, s)
    units = [JOB.scan_one(ra, rb, q, spec.cfg) for q in info["sequences"]]
    return RP.merge_units(spec.info, spec.s, units, control or [])


def _cell(doc: dict, cls: str, rng: str | None = None, motion: str | None = None, sector: str | None = None) -> list[dict]:
    return [r for r in doc["recall"]["rows"] if r["level"] == "cell" and r["class"] == cls and (rng is None or r["range"] == rng)
            and (motion is None or r["motion"] == motion) and (sector is None or r["sector"] == sector)]


def _row(doc: dict, level: str, name: str) -> dict:
    return next(r for r in doc["recall"]["rows"] if r["level"] == level and r["class"] == name)


# ------------------------------------------------------------------------------------------------ recall table


def test_identical_runs_pass_with_zero_deltas(store):
    doc = _scan(store, "ne_a", "ne_same", ["s1", "s2"])
    assert doc["verdict"]["status"] == "pass", doc["verdict"]
    assert doc["verdict"]["reasons"][0].startswith("pass on ") and "not judged (largest drop " in doc["verdict"]["reasons"][0]
    assert all(r["delta"] == 0 for r in doc["recall"]["rows"])
    assert not [r for r in doc["recall"]["rows"] if r["status"] in ("worse", "better", "review")]
    assert doc["changes"]["n_new_misses"] == 0 and doc["changes"]["n_new_hits"] == 0 and doc["changes"]["control"]["new_misses"] == 0
    assert doc["fp"]["rows"][-1]["delta"] == 0
    comp = doc["comparability"]
    assert comp["frames_common"] == 6 * H.N_FRAMES and comp["frames_dropped"] == {"a_only": 0, "b_only": 0} and comp["dropped_share"] == 0


def test_injected_pedestrian_regression_is_flagged_in_exactly_that_cell_and_fails_through_it_and_its_roll_ups(store):
    doc = _scan(store, "ne_a", "ne_reg", ["s1"])
    flagged = [r for r in doc["recall"]["rows"] if r["level"] == "cell" and r["status"] in ("worse", "review")]
    assert [(r["class"], r["range"], r["motion"], r["status"]) for r in flagged] == [("pedestrian", "30-50", "moving", "worse")]
    assert flagged[0]["ci_adj"][1] < -SETTINGS["margin"] and flagged[0]["ci_adj"][0] <= flagged[0]["ci"][0]     # the adjusted interval is wider
    r = flagged[0]
    assert r["recall_a"] == 1.0 and r["recall_b"] == pytest.approx(8 / 40) and r["delta"] == pytest.approx(-32 / 40)
    assert r["n"] == 6 * H.N_FRAMES and r["ci"][1] < -SETTINGS["margin"] and r["n_miss"] == 6 * 32
    for other in (_cell(doc, "pedestrian", "0-30"), _cell(doc, "pedestrian", "50-80"), _cell(doc, "car")):
        assert other and all(c["delta"] == 0 and c["status"] == "ok" for c in other)
    assert _row(doc, "class", "pedestrian")["status"] == "worse" and _row(doc, "group", "moving pedestrian")["status"] == "worse"
    assert doc["verdict"]["status"] == "fail" and doc["verdict"]["worse_rows"] >= 2
    assert doc["fp"]["rows"][-1]["flag"] == "more FP"


def test_small_cells_are_too_few_not_judged(store):
    doc = _scan(store, "ne_a", "ne_reg")
    cyc = _cell(doc, "cyclist")
    assert len(cyc) == 1 and cyc[0]["n"] == 12 and cyc[0]["status"] == "too_few" and cyc[0]["ci"] is None
    doc = _scan(store, "ne_a", "ne_reg", s={"min_n": 100000})
    assert {r["status"] for r in doc["recall"]["rows"]} == {"too_few"}
    assert doc["verdict"]["status"] == "inconclusive" and "too small to be judged" in " ".join(doc["verdict"]["reasons"])   # a big drop is never a pass
    ok = _scan(store, "ne_a", "ne_same", s={"min_n": 100000})
    assert ok["verdict"]["status"] == "inconclusive" and "no recall row has enough" in ok["verdict"]["reasons"][0]


def test_a_row_gets_an_interval_only_with_enough_sequences():
    def unit(name: str, cells: dict) -> dict:
        return {"seq": name, "cells": cells}
    wide, narrow = "0|0|static|all", "1|0|static|all"
    units = [unit(f"s{i}", {wide: [100, 100, 100, 0], **({narrow: [100, 100, 50, 50]} if i < 2 else {})}) for i in range(6)]
    rows, have_ci = RP._recall_rows(units, ["car", "truck"], SETTINGS, [0.0, 50.0])
    by = {(r["level"], r["class"]): r for r in rows}
    assert have_ci and by[("cell", "car")]["status"] == "ok" and by[("cell", "car")]["ci"] is not None
    assert by[("cell", "truck")]["n_sequences"] == 2 and by[("cell", "truck")]["status"] == "too_few" and by[("cell", "truck")]["ci"] is None
    assert by[("cell", "truck")]["delta"] == pytest.approx(-0.5)


def test_cells_carry_motion_range_and_sector(store):
    doc = _scan(store, "ne_a", "ne_same")
    assert {r["motion"] for r in _cell(doc, "pedestrian")} == {"moving", "static"}
    assert {r["sector"] for r in _cell(doc, "pedestrian")} == {"fc1"}
    assert {r["range"] for r in _cell(doc, "car")} == {"0-30", "30-50", "80-120"}
    quad = _scan(store, "ne_a", "ne_same", s={"sector_mode": "quadrant"})
    assert {r["sector"] for r in _cell(quad, "pedestrian")} == {"front"}
    none = _scan(store, "ne_a", "ne_nosec", s={"sector_mode": "none"})
    assert {r["sector"] for r in _cell(none, "pedestrian")} == {"all"}
    no_decl = _scan(store, "ne_a", "ne_nosec")           # manifest mode, A declares sectors, B none: A's definition applies
    assert {r["sector"] for r in _cell(no_decl, "pedestrian")} == {"fc1"}


def test_settings_change_the_bins_and_the_moving_threshold(store):
    doc = _scan(store, "ne_a", "ne_same", s={"range_bins": [0.0, 100.0]})
    assert {r["range"] for r in _cell(doc, "pedestrian")} == {"0-100"}
    doc = _scan(store, "ne_a", "ne_same", s={"moving_speed_mps": 5.0})
    assert {r["motion"] for r in _cell(doc, "pedestrian")} == {"static"} and "moving" in {r["motion"] for r in _cell(doc, "car")}
    first = _scan(store, "ne_a", "ne_same", s={"range_bins": [10.0, 40.0]})
    assert {r["range"] for r in _cell(first, "pedestrian")} == {"10-40", "40+"}
    assert first["params"]["range_bins"] == [0.0, 10.0, 40.0]                              # the first bin always starts at 0


def test_the_bootstrap_is_deterministic_paired_and_blockwise(monkeypatch):
    counts = [[[10, 8, 5], [10, 8, 7], [10, 9, 4], [10, 9, 9], [10, 7, 6], [10, 9, 9]], [[10, 9, 9]] * 6]
    one = ST.paired_intervals(counts, 6, 500, 7, 0.95)
    assert one == ST.paired_intervals(counts, 6, 500, 7, 0.95)
    assert one != ST.paired_intervals(counts, 6, 500, 8, 0.95)
    assert one[1] == (0.0, 0.0) and one[0] is not None and one[0][1] < 0
    many = ST.paired_intervals(counts * 40, 6, 500, 7, 0.95)                              # 80 rows
    assert many[:2] == one and many[2:4] == one
    monkeypatch.setattr(ST, "BLOCK_CELLS", 1000)                                           # blocks of two rows: same numbers
    assert ST.paired_intervals(counts * 40, 6, 500, 7, 0.95) == many


def test_the_same_runs_give_the_same_intervals(store):
    one, two = _scan(store, "ne_a", "ne_reg"), _scan(store, "ne_a", "ne_reg")
    assert one["recall"] == two["recall"]
    other = _scan(store, "ne_a", "ne_reg", s={"bootstrap_seed": 1})
    assert [r["delta"] for r in other["recall"]["rows"]] == [r["delta"] for r in one["recall"]["rows"]]


def test_noise_between_two_runs_without_a_planted_regression_does_not_fail(store):
    doc = _scan(store, "ne_noisy_a", "ne_noisy_b", ["s1", "s2"])
    assert any(r["delta"] != 0 for r in doc["recall"]["rows"]), "the two runs must differ"
    assert doc["changes"]["n_new_misses"] > 0 and doc["changes"]["n_new_hits"] > 0
    assert not [r for r in doc["recall"]["rows"] if r["status"] == "worse"], doc["verdict"]
    assert doc["verdict"]["status"] == "pass", doc["verdict"]
    assert doc["changes"]["control"]["new_misses"] == 0       # random single-frame misses are no lost / late track


# ------------------------------------------------------------------------------------------------ new misses, control set


def test_the_control_rule_counts_tracks_not_object_frames(store):
    doc = _scan(store, "ne_a", "ne_ctrl", ["s1"])           # B loses the car in two frames of s1 only
    ch = doc["changes"]
    assert ch["n_new_misses"] == 2 and ch["control"]["frame_misses"] == 2 and ch["control"]["new_misses"] == 0
    assert [(m["seq"], m["frame"], m["class"], m["track"]) for m in ch["new_misses"]] == [("s1", 5, "car", 4), ("s1", 6, "car", 4)]
    assert all(m["control"] and m["range"] > 0 for m in ch["new_misses"])
    assert doc["verdict"]["status"] == "pass"


def test_a_lost_control_track_fails(store):
    doc = _scan(store, "ne_a", "ne_ctrl2", ["s1"])
    c = doc["changes"]["control"]
    assert c["new_misses"] == 1 and c["tracks"][0]["kind"] == "lost" and (c["tracks"][0]["seq"], c["tracks"][0]["track"]) == ("s1", 4)
    assert c["tracks"][0]["a_frames"] == 40 and c["tracks"][0]["b_frames"] == 0
    assert doc["verdict"]["status"] == "fail" and "control-set GT track" in doc["verdict"]["reasons"][0]
    outside = _scan(store, "ne_a", "ne_ctrl2", ["s2", "s3"])
    assert outside["changes"]["n_new_misses"] == 40 and outside["changes"]["control"]["new_misses"] == 0
    assert outside["verdict"]["status"] == "pass"


def test_a_control_track_detected_too_late_fails(store):
    doc = _scan(store, "ne_a", "ne_late8", ["s1"])
    t = doc["changes"]["control"]["tracks"]
    assert [(x["kind"], x["delay_frames"]) for x in t] == [("late", 8)] and doc["verdict"]["status"] == "fail"
    five = _scan(store, "ne_a", "ne_late", ["s1"])           # 5 frames later is not more than 5
    assert five["changes"]["control"]["new_misses"] == 0
    assert _scan(store, "ne_a", "ne_late8", ["s1"], s={"later_frames": 8})["changes"]["control"]["new_misses"] == 0


def test_the_control_rule_ignores_short_tracks_and_objects_beyond_the_range_cap(store):
    far = _scan(store, "ne_a", "ne_far", ["s1"])             # a car lost at 90 m
    assert far["changes"]["n_new_misses"] == 40 and far["changes"]["control"]["new_misses"] == 0
    wide = _scan(store, "ne_a", "ne_far", ["s1"], s={"control_max_range_m": 120.0})
    assert wide["changes"]["control"]["new_misses"] == 1 and wide["verdict"]["status"] == "fail"
    cyc = _scan(store, "ne_a", "ne_cyc", ["s1"])             # the cyclist is seen in two frames of s1, fewer than control_min_frames
    assert cyc["changes"]["control"]["new_misses"] == 0
    assert _scan(store, "ne_a", "ne_cyc", ["s1"], s={"control_min_frames": 2})["changes"]["control"]["new_misses"] == 1


def test_a_partly_covered_control_set_is_not_a_pass(store):
    doc = _scan(store, "ne_a", "ne_same", ["s1", "nope", "nada"])
    assert doc["verdict"]["status"] == "inconclusive" and doc["changes"]["control"]["missing"] == ["nada", "nope"]
    assert "nada, nope" in " ".join(doc["verdict"]["reasons"])
    assert _scan(store, "ne_a", "ne_ctrl2", ["s1", "nope"])["verdict"]["status"] == "fail"      # a real failure still fails
    none_given = _scan(store, "ne_a", "ne_ctrl2")
    assert none_given["verdict"]["status"] == "pass" and "not checked" in none_given["verdict"]["reasons"][-1]


def test_unjudged_rows_cannot_hide_a_drop(store):
    doc = _scan(store, "ne_a", "ne_cyc", ["s1"])
    assert doc["verdict"]["status"] == "inconclusive"
    reason = " ".join(doc["verdict"]["reasons"])
    assert "too small to be judged" in reason and "cyclist" in reason
    row = _cell(doc, "cyclist")[0]
    assert row["status"] == "too_few" and row["delta"] == -1.0 and row["n_miss"] == 12
    small = _scan(store, "ne_a", "ne_cyc", ["s1"], s={"margin": 1.5})      # a margin above any drop: nothing to hide
    assert small["verdict"]["status"] == "pass"


def test_new_hits_are_the_reverse(store):
    doc = _scan(store, "ne_ctrl", "ne_a")
    assert doc["changes"]["n_new_hits"] == 2 and doc["changes"]["n_new_misses"] == 0
    assert [h["frame"] for h in doc["changes"]["new_hits"]] == [5, 6]


def test_the_lists_are_capped_but_the_counts_are_complete(store):
    doc = _scan(store, "ne_a", "ne_reg", s={"max_list": 10})
    ch = doc["changes"]
    assert ch["n_new_misses"] == 6 * 32 and len(ch["new_misses"]) == 10


# ------------------------------------------------------------------------------------------------ errors never end in a pass


def _failing(monkeypatch, bad: set[str]) -> None:
    real = JOB.SC.scan_sequence

    def fake(ra, rb, seq, cfg):
        if seq in bad:
            raise RuntimeError(f"cannot read {seq}")
        return real(ra, rb, seq, cfg)

    monkeypatch.setattr(JOB.SC, "scan_sequence", fake)


def test_a_sequence_that_fails_to_scan_makes_the_verdict_inconclusive(store, monkeypatch):
    _failing(monkeypatch, {"s3"})
    doc = _scan(store, "ne_a", "ne_same", ["s1"])
    assert doc["verdict"]["status"] == "inconclusive" and "s3" in doc["verdict"]["reasons"][0] and "Recompute" in doc["verdict"]["reasons"][0]
    assert [e["seq"] for e in doc["comparability"]["errors"]] == ["s3"] and "cannot read s3" in doc["comparability"]["errors"][0]["error"]
    assert doc["comparability"]["sequences"] == ["s1", "s2", "s4", "s5", "s6"]


def test_a_control_sequence_that_fails_to_scan_fails_the_verdict(store, monkeypatch):
    _failing(monkeypatch, {"s3"})
    doc = _scan(store, "ne_a", "ne_same", ["s1", "s3"])
    assert doc["verdict"]["status"] == "fail" and "control sequence(s) could not be scanned: s3" in doc["verdict"]["reasons"][0]
    assert doc["changes"]["control"]["errored"] == ["s3"] and doc["changes"]["control"]["missing"] == []


def test_a_result_with_errors_is_not_persisted(store, monkeypatch):
    spec, _info, _ra, _rb = _spec(store, "ne_a", "ne_same", ["s1"])
    clean = _scan(store, "ne_a", "ne_same", ["s1"])
    assert spec.persist_result(clean) is True
    _failing(monkeypatch, {"s3"})
    assert spec.persist_result(_scan(store, "ne_a", "ne_same", ["s1"])) is False
    assert spec.persist_chunk({"seq": "s3", "error": "x"}) is False


# ------------------------------------------------------------------------------------------------ first detection


def test_first_detection_delay_of_a_constructed_track(store):
    doc = _scan(store, "ne_a", "ne_late")
    fd = doc["first_detection"]
    t = next(t for t in fd["later"] if t["seq"] == "s1" and t["track"] == 2)
    assert t["a"]["delay_frames"] == 0 and t["b"]["delay_frames"] == 5 and t["delta_frames"] == 5
    assert t["a"]["delay_s"] == 0.0 and t["b"]["delay_s"] == pytest.approx(0.5) and t["delta_s"] == pytest.approx(0.5)
    assert t["b"]["range"] == pytest.approx(math.hypot(20.5, 2.0), abs=0.01) and t["delta_range"] == pytest.approx(0.5, abs=0.01)
    assert t["group"] == "moving pedestrian" and t["later"]
    assert [x["track"] for x in fd["later"]] == [2] * 6 and fd["n_later"] == 6
    grp = next(g for g in fd["summary"] if g["scope"] == "group" and g["name"] == "moving pedestrian")
    assert grp["tracks"] == 12 and grp["later"] == 6          # tracks 1 and 2 of six sequences are moving pedestrians
    assert grp["median_delta_frames"] == 2.5 and grp["median_delay_b"] == 2.5 and grp["median_delta_s"] == pytest.approx(0.25)
    veh = next(g for g in fd["summary"] if g["scope"] == "group" and g["name"] == "stopped in-lane vehicle")
    assert veh["tracks"] == 6 and veh["later"] == 0           # track 5: a car that stands in the ego lane
    cls = {g["name"]: g for g in fd["summary"] if g["scope"] == "class"}
    assert cls["pedestrian"]["lost"] == 0 and cls["pedestrian"]["detected_b"] == cls["pedestrian"]["tracks"]


def test_a_track_that_b_never_detects_is_listed_as_later_and_lost(store):
    doc = _scan(store, "ne_a", "ne_lost")
    fd = doc["first_detection"]
    assert fd["n_later"] == 6 and {(t["track"], t["b"]) for t in fd["later"]} == {(3, None)}
    assert all(t["a"]["delay_frames"] == 0 and t["delta_frames"] is None and t["later"] for t in fd["later"])
    ped = next(g for g in fd["summary"] if g["scope"] == "class" and g["name"] == "pedestrian")
    assert ped["lost"] == 6 and ped["detected_a"] == 18 and ped["detected_b"] == 12 and ped["later"] == 6
    assert _row(doc, "class", "pedestrian")["delta"] == pytest.approx(-1 / 3, abs=1e-3) and doc["verdict"]["status"] == "fail"
    assert fd["has_tracks"] and _scan(store, "ne_a", "ne_reg")["first_detection"]["n_later"] == 0


# ------------------------------------------------------------------------------------------------ speed of labels without velocity


def test_labels_without_velocity_get_a_speed_from_track_positions_and_timestamps(store):
    doc = _scan(store, "ne_v_a", "ne_v_b")
    assert doc["velocity"]["stored"] == 0 and doc["velocity"]["derived"] > 0 and doc["velocity"]["unknown"] == 12    # the 2-frame cyclist tracks are shorter than half a second
    assert "derived from track positions" in " ".join(doc["notes"])
    assert {r["motion"] for r in _cell(doc, "pedestrian", "0-30")} == {"moving"} and {r["motion"] for r in _cell(doc, "pedestrian", "50-80")} == {"static"}
    assert _row(doc, "group", "moving pedestrian")["n"] == 2 * 6 * H.N_FRAMES
    assert _row(doc, "group", "stopped in-lane vehicle")["n"] == 6 * H.N_FRAMES


def test_the_derived_speed_removes_the_ego_motion(store):
    doc = _scan(store, "ne_ve_a", "ne_ve_b")                 # the ego drives 2 m/s; the static pedestrian must stay static
    assert doc["velocity"]["unknown"] == 12
    ped = {r["motion"] for r in _cell(doc, "pedestrian")}
    assert ped == {"moving", "static"}
    assert all(r["motion"] == "static" for r in _cell(doc, "truck"))
    assert _row(doc, "group", "moving pedestrian")["n"] == 2 * 6 * H.N_FRAMES
    assert _row(doc, "group", "stopped in-lane vehicle")["n"] == 6 * H.N_FRAMES


def test_without_a_pose_the_speed_is_unknown_not_guessed(store):
    doc = _scan(store, "ne_vn_a", "ne_vn_b")
    assert doc["velocity"]["unknown"] > 0 and doc["velocity"]["derived"] == 0
    assert {r["motion"] for r in doc["recall"]["rows"] if r["level"] == "cell"} == {"unknown"}
    assert not [r for r in doc["recall"]["rows"] if r["level"] == "group"]


# ------------------------------------------------------------------------------------------------ false positives


def test_false_positives_per_class_delta(store):
    doc = _scan(store, "ne_a", "ne_reg")
    rows = {r["class"]: r for r in doc["fp"]["rows"]}
    assert rows["car"]["fp_a"] == 6 * 4 and rows["car"]["fp_b"] == 6 * 12 and rows["car"]["delta"] == 6 * 8
    assert rows["car"]["flag"] == "more FP" and rows["all"]["delta"] == rows["car"]["delta"]
    assert rows["car"]["per_frame_a"] == pytest.approx(24 / (6 * 40), abs=1e-4)
    same = {r["class"]: r for r in _scan(store, "ne_a", "ne_same")["fp"]["rows"]}
    assert same["car"]["delta"] == 0 and same["car"]["flag"] == ""


# ------------------------------------------------------------------------------------------------ comparability


def test_incomparable_runs_are_refused(store):
    ra = store.get("ne_a")
    with pytest.raises(BadRequest, match="share no sequence"):
        JOB.comparability(ra, store.get("ne_other"))
    with pytest.raises(BadRequest, match="different ground truth"):
        JOB.comparability(ra, store.get("ne_gt"))
    with pytest.raises(BadRequest, match="same run"):
        JOB.comparability(ra, ra)


def test_the_full_scan_refuses_a_gt_that_differs_after_the_first_frame(store):
    ra, rb = store.get("ne_a"), store.get("ne_same")
    cfg = JOB.unit_config(ra, {"dist_thr": 2.0, "score_thr": 0.3}, SETTINGS)
    bad = JOB.scan_one(ra, store.get("ne_gt"), "s1", cfg)
    assert bad["gt_mismatch"]["why"] == "GT box 0 differs in position"
    doc = RP.merge_units({"run_a": "ne_a", "run_b": "ne_gt", "classes": ra.classes, "params": {}, "dropped_seq_frames": {"a_only": 0, "b_only": 0},
                          "dropped_sequences": {"a_only": [], "b_only": []}}, SETTINGS, [bad, JOB.scan_one(ra, rb, "s2", cfg)], [])
    assert "different ground truth" in doc["refused"]


def test_dropped_frames_and_sequences_are_reported(store):
    doc = _scan(store, "ne_a", "ne_two", s={"min_sequences": 2})
    comp = doc["comparability"]
    assert comp["sequences"] == ["s1", "s2"] and comp["frames_common"] == 2 * H.N_FRAMES
    assert comp["sequences_dropped"] == {"a_only": ["s3", "s4", "s5", "s6"], "b_only": []}
    assert comp["frames_dropped"] == {"a_only": 4 * H.N_FRAMES, "b_only": 0} and comp["dropped_share"] == pytest.approx(0.6667, abs=1e-3)
    assert doc["verdict"]["status"] == "inconclusive" and "67 % of the frames are not in both runs" in " ".join(doc["verdict"]["reasons"])
    assert _scan(store, "ne_a", "ne_two", s={"min_sequences": 2, "max_dropped_share": 0.9})["verdict"]["status"] == "pass"


def test_too_few_sequences_give_no_interval_and_no_pass(store):
    doc = _scan(store, "ne_a", "ne_two")
    assert not doc["recall"]["intervals"] and all(r["ci"] is None for r in doc["recall"]["rows"])
    assert doc["verdict"]["status"] == "inconclusive" and "fewer than" in " ".join(doc["verdict"]["reasons"])
    assert {r["status"] for r in doc["recall"]["rows"]} <= {"no_interval", "too_few"}


def test_the_two_runs_must_use_one_threshold(store, reg):
    from gtdebug_backend.ext import negative_effects as X
    ra, rb = store.get("ne_a"), store.get("ne_reg")
    assert X._opts(ra, rb, {}) == {"dist_thr": 2.0, "score_thr": 0.3}
    reg.set_values({"eval.score_thr": 0.6}, run="ne_reg")
    with pytest.raises(BadRequest, match=r"different per-run settings eval\.score_thr"):
        X._opts(ra, rb, {})
    assert X._opts(ra, rb, {"score_thr": "0.45"})["score_thr"] == 0.45          # an explicit value applies to both runs
    assert analysis.params_from_query({}, run="ne_reg").score_thr == 0.6


# ------------------------------------------------------------------------------------------------ routes, switch, cache


class _Server:
    def __init__(self, runs: str, tmp_path) -> None:
        self.srv = make_server(App(runs, str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data or b"null")

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _post_report(s: _Server, body: dict) -> tuple[int, Any]:
    st, doc = s.call("POST", "/api/x/negative_effects/report", {**body, "wait": 60})
    for _ in range(600):
        if st != 202:
            break
        time.sleep(0.2)
        st, doc = s.call("POST", "/api/x/negative_effects/report", {**body, "wait": 5})
    return st, doc


def test_the_routes_run_the_job_and_refuse_incomparable_runs(store, tmp_path):
    s = _Server(H.ne_runs(), tmp_path)
    try:
        st, doc = s.call("GET", "/api/x/negative_effects")
        assert st == 200 and doc["enabled"] is True and "report (POST)" in doc["routes"]
        st, chk = s.call("GET", "/api/x/negative_effects/check?a=ne_a&b=ne_reg&score_thr=0.4&dist_thr=2")
        assert st == 200 and chk["frames_common"] == 6 * H.N_FRAMES and chk["sequences"] == H.SEQS and chk["defaults"]["score_thr"] == 0.4
        st, err = s.call("GET", "/api/x/negative_effects/check?a=ne_a&b=ne_other")
        assert st == 400 and "share no sequence" in err["error"]["message"]
        st, err = s.call("POST", "/api/x/negative_effects/report", {"a": "ne_a"})
        assert st == 400
        st, err = s.call("POST", "/api/x/negative_effects/report", {"a": "ne_a", "b": "ne_reg", "control": ["x" * 200]})
        assert st == 400 and "characters" in err["error"]["message"]
        st, doc = _post_report(s, {"a": "ne_a", "b": "ne_ctrl2", "control": ["s1"]})
        assert st == 200 and doc["verdict"]["status"] == "fail" and doc["changes"]["control"]["new_misses"] == 1
        assert doc["params"]["score_thr"] == 0.3 and doc["params"]["dist_thr"] == 2.0
        st, again = _post_report(s, {"a": "ne_a", "b": "ne_ctrl2", "control": ["s1"]})
        assert st == 200 and again == doc                                         # served from the result cache
        st, other = _post_report(s, {"a": "ne_a", "b": "ne_ctrl2", "control": ["s2"]})
        assert st == 200 and other["verdict"]["status"] == "pass"                 # the control set is part of the key
        st, thr = _post_report(s, {"a": "ne_a", "b": "ne_ctrl2", "control": ["s2"], "score_thr": 0.95})
        assert st == 200 and thr["params"]["score_thr"] == 0.95                   # so are the thresholds
        st, err = _post_report(s, {"a": "ne_a", "b": "ne_gt"})
        assert st == 400 and "different ground truth" in err["error"]["message"]
        assert s.call("GET", "/api/x/player/fields")[0] == 200
    finally:
        s.close()


def test_switched_off_by_the_setting_the_routes_are_absent_and_nothing_else_changes(reg, tmp_path):
    reg.set_values({"negative_effects.enabled": False})
    s = _Server(H.ne_runs(), tmp_path)
    try:
        st, doc = s.call("GET", "/api/x/negative_effects")
        assert st == 200 and doc["enabled"] is False and doc["routes"] == []
        st, err = s.call("GET", "/api/x/negative_effects/check?a=ne_a&b=ne_reg")
        assert st == 404 and "negative_effects.enabled" in err["error"]["message"]
        st, err = s.call("POST", "/api/x/negative_effects/report", {"a": "ne_a", "b": "ne_reg"})
        assert st == 404
        assert s.call("GET", "/api/x/player/fields")[0] == 200
        reg.set_values({"negative_effects.enabled": True})
        assert s.call("GET", "/api/x/negative_effects/check?a=ne_a&b=ne_reg")[0] == 200
    finally:
        s.close()


def test_the_extension_is_registered_and_declares_its_settings():
    assert "negative_effects" in ext.EXTENSIONS and ext.get("negative_effects") is not None
    from gtdebug_backend.negative_effects.settings import SETTINGS as DECLARED
    resolved = R.registry().resolve(None)
    assert {d["key"] for d in DECLARED} <= set(resolved)
    assert resolved["negative_effects.enabled"]["value"] is True and resolved["negative_effects.margin"]["value"] == 0.02


# ------------------------------------------------------------------------------------------------ re-review: R1 .. R6


def test_a_control_track_that_b_detects_once_is_degraded(store):
    doc = _scan(store, "ne_a", "ne_deg", ["s1"])
    c = doc["changes"]["control"]
    assert [(x["kind"], x["a_frames"], x["b_frames"]) for x in c["tracks"]] == [("degraded", 40, 1)] and c["tracks"][0]["delay_frames"] is None
    assert doc["verdict"]["status"] == "fail" and "1 degraded" in doc["verdict"]["reasons"][0]
    assert _scan(store, "ne_a", "ne_deg", ["s1"], s={"control_keep_share": 0.0, "later_frames": 40})["changes"]["control"]["new_misses"] == 0
    assert _scan(store, "ne_a", "ne_ctrl", ["s1"])["changes"]["control"]["new_misses"] == 0       # 38 of 40 frames kept


def test_a_small_unjudged_cell_blocks_only_on_a_real_loss(store):
    rows = [{"level": "cell", "cls": 0, "class": "car", "range": "0-30", "motion": "static", "sector": "all", "status": "too_few", "delta": -0.2,
             "recall_a": 1.0, "recall_b": 0.8, "n": 10, "tp_a": 10, "tp_b": 8, "n_miss": 2},
            {"level": "overall", "cls": -1, "class": "all", "range": "all", "motion": "all", "sector": "all", "status": "ok", "delta": 0.0,
             "recall_a": 1.0, "recall_b": 1.0, "n": 100, "tp_a": 100, "tp_b": 100, "n_miss": 0}]
    ctl = {"given": False, "errored": [], "missing": [], "tracks": [], "new_misses": 0, "sequences_found": 0, "n_tracks": 0}

    def run(r0: dict, lost: set[int] | None = None) -> str:
        return RP.verdict([r0, rows[1]], True, 6, ctl, SETTINGS, [], 0.0, lost)["status"]
    assert run(rows[0]) == "pass"                                                  # two missed object-frames in a small cell: noise
    assert run({**rows[0], "tp_b": 5, "delta": -0.5, "n_miss": 5}) == "inconclusive"   # three or more net misses: a real loss
    assert run(rows[0], {0}) == "inconclusive"                                      # a lost track of that class
    assert run({**rows[0], "level": "class"}) == "inconclusive"                      # a roll-up that is not judged keeps the strict rule


def test_a_severe_drop_in_one_cell_fails_even_when_its_class_row_dilutes_it(store):
    doc = _scan(store, "ne_a", "ne_reg")
    assert _row(doc, "group", "moving pedestrian")["status"] == "worse"
    units_only_cell = [JOB.scan_one(store.get("ne_a"), store.get("ne_reg"), q, _spec(store, "ne_a", "ne_reg")[0].cfg) for q in H.SEQS]
    rows, _ = RP._recall_rows(units_only_cell, store.get("ne_a").classes, SETTINGS, [0.0, 30.0, 50.0, 80.0, 120.0])
    cell = next(r for r in rows if r["level"] == "cell" and r["status"] == "worse")
    assert cell["ci_adj"][1] < -SETTINGS["margin"]
    # the cell alone drives the verdict: a verdict built from the cells with the roll-ups set to "ok" still fails
    ok_rollups = [{**r, "status": "ok"} if r["level"] != "cell" else r for r in rows]
    ctl = {"given": False, "errored": [], "missing": [], "tracks": [], "new_misses": 0, "sequences_found": 0, "n_tracks": 0}
    assert RP.verdict(ok_rollups, True, 6, ctl, SETTINGS, [], 0.0)["status"] == "fail"


def test_a_noisy_cell_alone_stays_under_review_not_failed():
    # n_miss large enough for the plain interval to be below the margin but not the Bonferroni-adjusted one: review
    def unit(name: str, tp_b: int) -> dict:
        return {"seq": name, "cells": {"0|0|static|all": [100, 100, tp_b, 100 - tp_b], **{f"{c}|0|static|all": [100, 100, 100, 0] for c in range(1, 41)}}}
    units = [unit(f"s{i}", 94 + (i % 2) * 3) for i in range(8)]
    rows, _ = RP._recall_rows(units, [f"c{i}" for i in range(41)], SETTINGS, [0.0])
    first = next(r for r in rows if r["level"] == "cell" and r["cls"] == 0)
    assert first["ci"][1] < 0 and first["status"] in ("review", "worse")
    assert first["ci_adj"][0] <= first["ci"][0] and first["ci_adj"][1] >= first["ci"][1]


def test_jittery_labels_do_not_make_static_objects_move(store, monkeypatch):
    from gtdebug_backend.negative_effects import scan as SC
    ts = [i * 100_000_000 for i in range(40)]
    rows = [(i, i, i, 0, 1, 0.0, 0.0, 30.0 + (0.15 if i % 2 else -0.15), 5.0, ts[i], None, True, True) for i in range(40)]
    out: list[float | None] = [None] * 40
    SC.derive_speeds(rows, list(range(40)), out)
    assert all(v is not None and v < 0.5 for v in out), "alternating +-0.15 m jitter: speed ~0, not 3 m/s"
    walk = [(i, i, i, 0, 1, 0.0, 0.0, 30.0 + 1.3 * 0.1 * i, 5.0, ts[i], None, True, True) for i in range(40)]
    out = [None] * 40
    SC.derive_speeds(walk, list(range(40)), out)
    assert all(v is not None and abs(v - 1.3) < 1e-6 for v in out)
    short = rows[:3]
    out = [None] * 3
    SC.derive_speeds(short, [0, 1, 2], out)
    assert out == [None] * 3                                                     # shorter than half a second: unknown


def test_identity_poses_count_as_no_pose(store):
    doc = _scan(store, "ne_vi_a", "ne_vi_b")
    assert doc["velocity"]["derived"] == 0 and doc["velocity"]["unknown"] > 0
    assert {r["motion"] for r in doc["recall"]["rows"] if r["level"] == "cell"} == {"unknown"}
    real = _scan(store, "ne_v_a", "ne_v_b")
    assert real["velocity"]["derived"] > 0 and real["velocity"]["unknown"] == 12


def test_a_refused_report_built_from_scan_errors_is_not_persisted(store, monkeypatch):
    spec, _info, _ra, _rb = _spec(store, "ne_a", "ne_same", ["s1"])
    _failing(monkeypatch, set(H.SEQS))
    doc = _scan(store, "ne_a", "ne_same", ["s1"])
    assert "no sequence could be compared" in doc["refused"] and doc["comparability"]["errors"]
    assert spec.persist_result(doc) is False
    assert spec.persist_result({"refused": "x"}) is True
