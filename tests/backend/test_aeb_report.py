"""AEB surrogate, run level (aeb/runinput, expectations, triage, classify, report) on the synthetic known-negative scenarios
(tools/synth/aeb_scenarios.py), the tiny 1v5r GT fixture (no-GT mode and GT side) and the lidar GT fixture; plus the CLI."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys

import aeb_helpers as H
import aeb_scenarios as AS
import helpers
import pytest
from fixture_cache import fixture_runs
from gtdebug_backend.aeb import classify as CL
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import judge as JD
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb import runinput as RI
from gtdebug_backend.aeb import triage as TR
from gtdebug_backend.aeb.model import AebObject, Event
from gtdebug_backend.aeb.simulator import run_sequence
from gtdebug_backend.jobs.kinds import run_signature
from gtdebug_backend.store import Run, Store

WS = helpers.WS
DEF = PM.load_profile("default")


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture(scope="module")
def scen_dir() -> str:
    return fixture_runs({}, extra=H.build_scenarios, tag="aeb_scenarios_v1")


def _report(scen_dir: str, name: str, profile: str = "default", **kw) -> dict:
    run = Store(scen_dir).get(f"aeb_{name}")
    e = AS.SCENARIOS[name]["expect"]
    setting = EX.Expectation(e["kind"], e.get("t0_s"), e.get("t1_s"), source="run")
    return RP.run_report(run, PM.load_profile(profile), run_setting=setting, **kw)


# ------------------------------------------------------------------------------------------------ scenarios
@pytest.mark.parametrize("name,verdict", [
    ("known_negative_clean", "PASS"), ("known_negative_spray_ghost", "FALSE_ACTIVATION"),
    ("known_negative_vegetation_ped", "FALSE_ACTIVATION"), ("known_negative_yaw_flip", "FALSE_ACTIVATION"),
    ("hard_brake_no_object", "PASS"), ("cut_in", "PASS"), ("stationary_lead", "PASS"), ("crossing_ped", "PASS"),
    ("crossing_ped_zero_v", "MISSED")])
def test_scenario_verdicts(scen_dir, name, verdict):
    rep = _report(scen_dir, name)
    seq = rep["sequences"][0]
    assert seq["verdict"]["verdict"] == verdict, seq["verdict"]
    assert rep["label"] == "surrogate AEB (gtdebug), not the production AEB"
    assert rep["run"]["has_gt"] is False and seq["ego_sources"] == {"ego_motion": len(seq["ego_sources"]) and seq["n_frames"]}
    assert seq["has_radar"] is True and not seq["warnings"]


@pytest.mark.parametrize("name", [n for n, s in AS.SCENARIOS.items() if s["triage"]])
def test_known_negative_events_are_traced(scen_dir, name):
    spec = AS.SCENARIOS[name]
    ev = _report(scen_dir, name)["sequences"][0]["events"]
    assert len(ev) == 1
    card = ev[0]["card"]
    assert ev[0]["triage"] == spec["triage"]
    assert card["mi_hint"]["id"] == spec["hint"] and card["mi_hint"]["label"] == "hypothesis"
    assert card["minimal_suppressor"]["gate"] == spec["gate"]
    assert any(g["name"] == spec["gate"] and g["passed"] is False for g in card["gates"])
    assert card["target"]["track_id"] == 1 and card["origin"]["slot_type"] == "learned"
    assert card["origin"]["sector"] == "fc1"
    assert card["links"]["detections"].startswith(f"#/detections?run=aeb_{name}&seq=seq_0001&frame=")


def test_counterfactuals_separate_the_causes(scen_dir):
    def cf(n):
        return _report(scen_dir, n)["sequences"][0]["events"][0]["card"]["counterfactuals"]
    assert cf("known_negative_vegetation_ped")["v_zero"]["removed"] and not cf("known_negative_vegetation_ped")["yaw_heading"]["removed"]
    assert cf("known_negative_yaw_flip")["yaw_heading"]["removed"] and not cf("known_negative_yaw_flip")["v_zero"]["removed"]
    spray = cf("known_negative_spray_ghost")
    assert not any(v["removed"] for v in spray.values())             # a static ghost: persists with v = 0


def test_spray_ghost_radar_support_values(scen_dir):
    card = _report(scen_dir, "known_negative_spray_ghost")["sequences"][0]["events"][0]["card"]
    assert card["sensor_support"] == {"radar_available": True, "radar_points": 0, "rcs_mean": None, "doppler_residual_m_s": None}
    g = next(g for g in card["gates"] if g["name"] == "radar_support")
    assert (g["value"], g["threshold"], g["passed"]) == (0.0, 2.0, False)


def test_vegetation_velocity_is_invented_not_seen(scen_dir):
    card = _report(scen_dir, "known_negative_vegetation_ped")["sequences"][0]["events"][0]["card"]
    m = next(g for g in card["gates"] if g["name"] == "motion")
    assert m["passed"] is False and "position change" in m["reason"]
    assert card["target"]["class"] == "pedestrian" and card["mi_hint"]["id"] == "MI-03"


def test_yaw_flip_is_listed(scen_dir):
    card = _report(scen_dir, "known_negative_yaw_flip")["sequences"][0]["events"][0]["card"]
    assert card["yaw_flips"] and card["yaw_flips"][0]["delta_deg"] == pytest.approx(43.0, abs=0.5)


def test_hard_braking_is_listed_separately(scen_dir):
    seq = _report(scen_dir, "hard_brake_no_object")["sequences"][0]
    assert len(seq["hard_braking"]) == 1 and seq["hard_braking_without_activation"] == seq["hard_braking"]
    assert seq["hard_braking"][0]["min_ax_m_s2"] <= -4.0 and not seq["events"]
    assert "Hard braking without simulated activation" in RP.render_markdown(_report(scen_dir, "hard_brake_no_object"))


def test_positive_scenarios_are_not_prediction_errors(scen_dir):
    for n in ("cut_in", "stationary_lead", "crossing_ped"):
        ev = _report(scen_dir, n)["sequences"][0]["events"][0]
        assert ev["triage"] == "surrogate_sensitive", (n, ev["rules"])      # plausible object, no bus / GT to confirm


def test_zero_velocity_pedestrian_is_late_and_traced_to_the_lost_velocity(scen_dir):
    seq = _report(scen_dir, "crossing_ped_zero_v")["sequences"][0]
    assert seq["verdict"]["unexpected"] and seq["events"][0]["triage"] == "prediction_error"
    assert any(g["name"] == "motion" and g["passed"] is False for g in seq["events"][0]["card"]["gates"])


def test_enforced_gates_remove_the_false_activations(scen_dir):
    for n in ("known_negative_spray_ghost", "known_negative_vegetation_ped"):
        seq = _report(scen_dir, n, "gated")["sequences"][0]
        assert seq["verdict"]["verdict"] == "PASS" or seq["events"][0]["t_start_s"] > 0.5 + \
            _report(scen_dir, n)["sequences"][0]["events"][0]["t_start_s"], n


# ------------------------------------------------------------------------------------------------ run safety, determinism
def test_report_never_writes_into_the_bundle_and_is_deterministic(scen_dir, tmp_path):
    run = Store(scen_dir).get("aeb_known_negative_spray_ghost")
    sig = run_signature(run)
    files = sorted(os.path.join(dp, f) for dp, _d, fs in os.walk(run.path) for f in fs)
    a = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"), run_signature=sig)
    b = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"), run_signature=sig)
    assert json.dumps(a) == json.dumps(b)
    paths = RP.write_report(a, str(tmp_path), run.path)
    assert sorted(os.path.join(dp, f) for dp, _d, fs in os.walk(run.path) for f in fs) == files
    assert run_signature(run) == sig
    assert os.path.relpath(paths["report.md"], tmp_path).split(os.sep)[0] == "aeb_known_negative_spray_ghost"
    with pytest.raises(ValueError, match="run bundle"):
        RP.write_report(a, os.path.join(run.path, "out"), run.path)
    before = _read(paths["report.json"])
    RP.write_report(b, str(tmp_path), run.path)
    assert _read(paths["report.json"]) == before


def test_cache_key_changes_with_profile_expectation_and_gt(scen_dir):
    run = Store(scen_dir).get("aeb_cut_in")
    sig = run_signature(run)
    keys = {RP.report_key(RP.run_report(run, p, run_setting=EX.parse_setting(e), run_signature=sig, gt=g))
            for p in (DEF, PM.load_profile("gated")) for e in ("none", "unknown") for g in ("auto", "off")}
    assert len(keys) == 7 or len(keys) == 8        # gt auto == off on a no-GT run (same key) only through gt_mode: distinct
    a = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"), run_signature=sig)
    b = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"), run_signature=dict(sig, x=1))
    assert RP.report_key(a) != RP.report_key(b)


# ------------------------------------------------------------------------------------------------ renderers
def test_markdown_leads_with_the_verdict_table_and_the_label(scen_dir):
    md = RP.render_markdown(_report(scen_dir, "known_negative_spray_ghost"))
    assert md.index("Verdict per sequence") < md.index("## Summary") < md.index("## Activations")
    assert "surrogate AEB (gtdebug), not the production AEB" in md.splitlines()[2]
    assert "**FALSE_ACTIVATION (1)**" in md and "prediction_error" in md and "radar_support" in md and "MI-02" in md


def test_csv_guards_formulas_and_html_escapes():
    assert RP._csv_cell("=1+1") == "'=1+1" and RP._csv_cell("-3") == "'-3" and RP._csv_cell(-3) == -3
    rep: dict = {"run": {"id": "<script>alert(1)</script>"}, "label": "x", "profile": {"name": "p", "key8": "k", "description": "d"},
           "sequences": [{"seq": "<b>s</b>", "expectation": {"kind": "none", "source": "x", "t0_s": None, "t1_s": None},
                          "verdict": {"verdict": "PASS", "n_events": 0, "offset_s": None}, "events": [], "max_stage": "none",
                          "duration_s": 1, "distance_m": 1, "warnings": [], "hard_braking_without_activation": []}],
           "summary": {"sequences": 1, "hours": 0, "km": 0, "events": 0, "activated_sequences": 0, "verdicts": {},
                       "known_negative": {"sequences": 0, "hours": 0, "km": 0, "false_activations": 0,
                                          "per_hour": {"rate": None}, "per_km": {"rate": None}},
                       "hard_braking_without_activation": 0, "by_category": {}, "by_class": {}, "by_birth_slot": {},
                       "by_sector": {}, "by_range": {}, "by_minimal_suppressor": {}, "by_mi_hint": {}},
           "run_": 0, "limitations": []}
    rep["run"]["has_gt"] = False
    h = RP.render_html(rep)
    assert "<script>" not in h and "&lt;script&gt;" in h and "&lt;b&gt;s&lt;/b&gt;" in h


def test_events_csv_columns_and_guard(scen_dir):
    rep = _report(scen_dir, "known_negative_vegetation_ped")
    rows = list(csv.reader(io.StringIO(RP.render_events_csv(rep).decode())))
    assert rows[0] == RP.EVENT_COLUMNS and len(rows) == 2
    r = dict(zip(rows[0], rows[1], strict=True))
    assert r["triage"] == "prediction_error" and r["counterfactual_removes"] == "v_zero" and r["class"] == "pedestrian"
    assert r["minimal_suppressor"] == "motion" and r["mi_hint"] == "MI-03"
    assert len(list(csv.reader(io.StringIO(RP.render_sequences_csv(rep).decode())))) == 2


@pytest.mark.parametrize("n", [0, 1, 300, 800, 1000, 10000])
def test_rate_interval_is_sane_for_large_counts(n):
    """exp(-mu) underflowed above mu ~ 745: lo = hi = 745.13 for n = 800 / 1000."""
    r = RP.rate_interval(n, 1.0)
    assert r["lo"] is not None and r["hi"] is not None
    assert r["lo"] <= n <= r["hi"] and (n == 0 or r["lo"] < n < r["hi"])
    if n >= 20:
        half = 1.96 * math.sqrt(n)                                  # normal approximation: close for large n
        assert abs(r["lo"] - (n - half)) < 0.1 * half + 1.0 and abs(r["hi"] - (n + half)) < 0.1 * half + 2.0


def test_rate_interval_is_monotone_in_n_and_scales_with_exposure():
    prev = (-1.0, -1.0)
    for n in (0, 1, 2, 10, 100, 300, 800, 1000, 10000):
        r = RP.rate_interval(n, 1.0)
        lo, hi = r["lo"], r["hi"]
        assert lo is not None and hi is not None and lo >= prev[0] and hi > prev[1]
        prev = (lo, hi)
    a, b = RP.rate_interval(1000, 1.0), RP.rate_interval(1000, 4.0)
    a_lo, a_hi, b_lo, b_hi = a["lo"], a["hi"], b["lo"], b["hi"]
    assert a_lo is not None and a_hi is not None and b_lo is not None and b_hi is not None
    assert abs(a_hi / 4 - b_hi) < 1e-3 and abs(a_lo / 4 - b_lo) < 1e-3


def test_rate_interval_known_values():
    z = RP.rate_interval(0, 10.0)
    assert z == {"rate": 0.0, "lo": 0.0, "hi": 0.3}                         # rule of three
    one = RP.rate_interval(1, 1.0)
    assert one["rate"] == 1.0 and one["lo"] == pytest.approx(0.0253, abs=1e-3) and one["hi"] == pytest.approx(5.5716, abs=1e-3)
    ten = RP.rate_interval(10, 2.0)
    assert ten["lo"] == pytest.approx(4.795 / 2, abs=1e-2) and ten["hi"] == pytest.approx(18.39 / 2, abs=1e-2)
    assert RP.rate_interval(3, 0.0)["rate"] is None


# ------------------------------------------------------------------------------------------------ expectations
def test_expectation_precedence_and_sources(tmp_path):
    camp = tmp_path / "camp"
    camp.mkdir()
    (camp / "a.toml").write_text('[[rule]]\ncampaign = "labelling_drive"\nexpect = "none"\nmatch = ["scene_file:*label*", "seq:s_lab"]\n',
                                 encoding="utf-8")
    rules = EX.load_campaign_rules(str(camp))
    side = tmp_path / "side.csv"
    side.write_text("sequence,expect,t0_s,t1_s,note\ns_side,activation,3,4.5,planned\n", encoding="utf-8")
    sc = EX.load_sidecar(str(side))
    ctx = {"run": "r", "seq": "s_lab", "seq_name": None, "scene_id": None, "scene_file": "/x/y/my_label_drive.scene", "drive": None}
    assert EX.resolve({**ctx, "seq": "other", "scene_file": None}, None, rules, sc).source == "default"
    c = EX.resolve(ctx, None, rules, sc)
    assert (c.kind, c.campaign, c.source) == ("none", "labelling_drive", "campaign:a.toml#1")
    run = EX.parse_setting("unknown")
    assert EX.resolve(ctx, run, rules, sc).source == "run"
    s = EX.resolve({**ctx, "seq": "s_side"}, run, rules, sc)
    assert (s.kind, s.t0_s, s.t1_s, s.note, s.source) == ("activation", 3.0, 4.5, "planned", "sidecar:side.csv")
    assert EX.parse_setting("activation:1.5-2") == EX.Expectation("activation", 1.5, 2.0, source="run")
    assert EX.parse_setting("") is None and EX.parse_setting(None) is None


@pytest.mark.parametrize("bad", ["maybe", "activation:3", "activation:5-2", "none:1-2"])
def test_bad_run_setting_is_refused(bad):
    with pytest.raises(EX.ExpectationError):
        EX.parse_setting(bad)


def test_bad_sidecar_and_rules_are_refused(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("sequence,expect\nx,bogus\n", encoding="utf-8")
    with pytest.raises(EX.ExpectationError, match="line 2"):
        EX.load_sidecar(str(p))
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(EX.ExpectationError, match="header"):
        EX.load_sidecar(str(p))
    d = tmp_path / "c"
    d.mkdir()
    (d / "x.toml").write_text('[[rule]]\nexpect = "none"\nmatch = ["nofield:*"]\n', encoding="utf-8")
    with pytest.raises(EX.ExpectationError, match="unknown field"):
        EX.load_campaign_rules(str(d))
    assert EX.load_campaign_rules(str(tmp_path / "missing")) == []


def _ev(t0, t1, i=0):
    return Event(f"s:{i}", "s", i, i + 3, t0, t1, "full", 1, 1, 0.5, i)


@pytest.mark.parametrize("exp,events,verdict,offset", [
    (EX.Expectation("none"), [], "PASS", None),
    (EX.Expectation("none"), [_ev(1, 2)], "FALSE_ACTIVATION", None),
    (EX.Expectation("activation", 2.0, 3.0), [_ev(2.4, 3)], "PASS", 0.4),
    (EX.Expectation("activation", 2.0, 3.0), [_ev(2.4, 3), _ev(9, 10, 9)], "PASS_WITH_EXTRA", 0.4),
    (EX.Expectation("activation", 2.0, 3.0), [_ev(4.5, 5)], "MISSED", None),
    (EX.Expectation("activation", 2.0, 3.0), [], "MISSED", None),
    (EX.Expectation("activation"), [_ev(50, 51)], "PASS", None),
    (EX.Expectation("unknown"), [_ev(1, 2)], "ACTIVATED", None),
    (EX.Expectation("unknown"), [], "NOT_ACTIVATED", None)])
def test_verdict_table(exp, events, verdict, offset):
    v = EX.verdict(exp, events, DEF.classify)
    assert v["verdict"] == verdict and v["offset_s"] == offset


def test_campaign_rule_marks_a_scenario_known_negative(scen_dir, tmp_path):
    d = tmp_path / "camp"
    d.mkdir()
    (d / "x.toml").write_text('[[rule]]\ncampaign = "labelling_drive"\nexpect = "none"\nmatch = ["run:aeb_known_negative_*"]\n')
    rep = RP.run_report(Store(scen_dir).get("aeb_known_negative_spray_ghost"), DEF, rules=EX.load_campaign_rules(str(d)))
    e = rep["sequences"][0]["expectation"]
    assert (e["kind"], e["campaign"], e["source"]) == ("none", "labelling_drive", "campaign:x.toml#1")
    assert rep["sequences"][0]["verdict"]["verdict"] == "FALSE_ACTIVATION"


# ------------------------------------------------------------------------------------------------ triage rules
def _tri(frs, p=DEF, **kw):
    res = run_sequence(p, "s", frs)
    assert res.events, "scenario must activate"
    return TR.triage_event(res.events[0], frs, res, p, run_id="r", **kw), res


def test_triage_rules_in_order():
    ok = H.approaching(40, 40.0, radar=H.RadarStats(5, 5.0, 0.2))        # consistent, radar-supported, static lead
    t, _ = _tri(ok)
    assert t["category"] == "surrogate_sensitive"
    t, _ = _tri(ok, bus=[(0.0, 9.0, "aeb_active")])
    assert t["category"] == "real_critical" and t["rules"][0]["applies"]
    t, _ = _tri(ok, gt_confirm={"confirmed": True, "detail": "GT side activates"}, has_gt=True)
    assert t["category"] == "real_critical"
    t, _ = _tri(ok, gt_confirm={"confirmed": False, "detail": "x"}, has_gt=True)
    assert t["category"] == "prediction_error" and "GT side" in t["rules"][2]["detail"]
    t, _ = _tri(ok, hard=[{"t_start_s": 0.0, "t_end_s": 9.0, "min_ax_m_s2": -6.0, "start_index": 0, "end_index": 9}])
    assert t["category"] == "likely_real"
    bus_and_hard = _tri(ok, bus=[(0.0, 9.0, "fcw_active")], hard=[{"t_start_s": 0, "t_end_s": 9, "min_ax_m_s2": -6.0}])[0]
    assert bus_and_hard["category"] == "real_critical"                    # first rule wins, all recorded
    assert [r["rule"] for r in bus_and_hard["rules"]] == ["bus_or_gt_confirms", "hard_ego_braking", "prediction_error",
                                                          "surrogate_sensitive"]
    bad = H.approaching(40, 40.0, radar=H.RadarStats(0))                  # camera-only: radar_support fails
    assert _tri(bad)[0]["category"] == "prediction_error"
    nodata = H.approaching(40, 40.0)                                      # no radar at all: gates unavailable
    assert _tri(nodata)[0]["category"] == "undetermined"


def test_events_far_from_any_reference_are_false_and_missed_refs_listed():
    frs = [H.FrameInput("s", k, k * 0.1, H.ego(), ()) for k in range(400)]
    model = JD.model_side(frs, run_sequence(DEF, "s", frs).decisions, DEF)
    e1, e2 = _ev(1.0, 2.0, 1), _ev(10.0, 11.0, 10)
    refs = [CL.RefEvent("bus", 1.2, 2.0), CL.RefEvent("bus", 30.0, 31.0)]
    cls, _ = JD.check_events([e1, e2], model, None, refs, "unknown")
    assert cls[e1.event_id]["class"] == "true" and cls[e1.event_id]["offset_s"] == pytest.approx(-0.2)
    missed, unclear = JD.expected([e1, e2], cls, model, None, refs)
    assert cls[e2.event_id]["class"] == "false" and [(m["kind"], m["t0_s"]) for m in missed] == [("bus", 30.0)] and not unclear
    late, _ = JD.check_events([_ev(2.0, 3.0)], model, None, [CL.RefEvent("expectation", 1.0, 1.5)], "activation")
    assert late["s:0"]["late"] is True and late["s:0"]["offset_s"] == 1.0


def test_hard_braking_proxy_needs_the_minimum_duration():
    def frs(ax_of):
        return [H.FrameInput("s", k, k * 0.1, H.EgoState(10, 10, 0, 0, ax_of(k), "t"), ()) for k in range(30)]
    long_ = TR.hard_braking(frs(lambda k: -5.0 if 5 <= k < 12 else 0.0), DEF)
    assert len(long_) == 1 and long_[0]["t_start_s"] == pytest.approx(0.5) and long_[0]["min_ax_m_s2"] == -5.0
    assert TR.hard_braking(frs(lambda k: -5.0 if 5 <= k < 6 else 0.0), DEF) == []      # 0.1 s < 0.2 s
    assert TR.hard_braking(frs(lambda k: -3.9), DEF) == []                              # above -4.0
    assert len(TR.hard_braking(frs(lambda k: -4.0 if k >= 25 else 0.0), DEF)) == 1      # ends with the sequence


def test_variant_frames_and_bus_intervals():
    frs = H.frames(6, lambda k, t: [H.obj(1, 30.0, 0.0, 1.0, 2.0), H.obj(2, 20.0, 0.0, 3.0, 0.0)])
    z = TR.variant_frames(frs, 1, "v_zero")
    assert (z[3].objects[0].vx_m_s, z[3].objects[0].vy_m_s) == (0.0, 0.0) and z[3].objects[1].vx_m_s == 3.0
    y = TR.variant_frames(frs, 1, "yaw_heading")[2].objects[0]
    assert y.yaw_rad == pytest.approx(1.1071487, abs=1e-6)   # atan2(vy=2, vx=1)
    slow = TR.variant_frames(H.frames(6, lambda k, t: [H.obj(1, 30.0, 0.0, 0.0, 0.2)]), 1, "yaw_heading")[1].objects[0]
    assert slow.yaw_rad == 0.0                                          # below 0.5 m/s the yaw is kept
    with_sig = [H.FrameInput("s", k, k * 0.1, H.ego(), (), {"brake_request": {"value": 1, "active": 2 <= k < 5}}) for k in range(8)]
    assert TR.bus_active_intervals(with_sig) == [(pytest.approx(0.2), pytest.approx(0.4), "brake_request")]


# ------------------------------------------------------------------------------------------------ run input
def test_runinput_birth_slot_and_ego_sources(tmp_path):
    b = helpers.BundleBuilder(str(tmp_path), "lin", nl=8, nm=4)
    ego = {"ego_motion": {"velocity": [10.0, 0.0], "yaw_rate": 0.0, "source": "t"}}
    det = lambda q, tid: [helpers.det(0, q, 0, 0.9, 20.0, 0.0, track_id=tid)]   # noqa: E731
    b.add_frame("s", 0, [], det(3, 7), mss=[3, 0, 1, 2], extra=ego)
    b.add_frame("s", 1, [], det(8, 7), mss=[8, 0, 1, 2], extra=ego)
    b.add_frame("s", 2, [], det(8, 7), mss=[8, 0, 1, 2], extra=ego)
    b.write()
    run = Run(b.dir, "lin")
    si = RI.sequence_input(run, "s", DEF)
    o = si.frames[2].objects[0]
    assert (o.slot, o.slot_type, o.birth_slot, o.birth_slot_type, o.track_age_frames) == (8, "memory", 3, "learned", 3)
    f0 = si.frames[0].objects[0]
    assert (f0.slot_type, f0.birth_slot_type, f0.birth_slot, f0.track_age_frames) == ("learned", "learned", 3, 1)
    assert si.ego_sources == {"ego_motion": 3} and si.has_radar is False and si.frames[1].t_s == pytest.approx(1e-7)


def test_runinput_ego_fallbacks_and_errors(tmp_path):
    def build(name, extras, ts=None):
        b = helpers.BundleBuilder(str(tmp_path), name, nl=8, nm=0)
        for k, ex in enumerate(extras):
            b.add_frame("s", k, [], [], extra={"timestamp_ns": (ts[k] if ts else k * 100_000_000), **ex})
        b.write()
        return Run(b.dir, name)
    pose = lambda x: [[1, 0, 0, x], [0, 1, 0, 0.0], [0, 0, 1, 0], [0, 0, 0, 1]]  # noqa: E731
    r = build("poses", [{"ego_pose": pose(x)} for x in (0.0, 1.0, 2.0, 3.0)])
    si = RI.sequence_input(r, "s", DEF)
    assert si.ego_sources == {"ego_pose": 4} and si.frames[1].ego.speed_m_s == pytest.approx(10.0)
    rel = [{"rel_ego": {"curr_T_prev": [[1, 0, 0, -1.0], [0, 1, 0, 0.0], [0, 0, 1, 0], [0, 0, 0, 1]], "dt_s": 0.1}}] * 4
    assert RI.sequence_input(build("rel", rel), "s", DEF).frames[2].ego.speed_m_s == pytest.approx(10.0)
    none = RI.sequence_input(build("none", [{}, {}, {}]), "s", DEF)
    assert none.ego_sources == {"none": 3} and "stationary" in none.warnings[0]
    with pytest.raises(RI.RunInputError, match="strictly"):
        RI.sequence_input(build("bad_t", [{}, {}, {}], ts=[0, 100, 100]), "s", DEF)


def test_runinput_ax_is_the_smoothed_speed_derivative(scen_dir):
    si = RI.sequence_input(Store(scen_dir).get("aeb_hard_brake_no_object"), "seq_0001", DEF)
    mid = si.frames[10].ego.ax_m_s2
    assert mid is not None and mid == pytest.approx(-5.0, abs=0.6)
    assert si.frames[60].ego.ax_m_s2 == pytest.approx(0.0, abs=0.1)


# ------------------------------------------------------------------------------------------------ GT fixtures
def test_tiny_1v5r_gt_no_gt_mode_and_gt_side():
    run = Store(helpers.tiny_1v5r_gt_runs()["runs_dir"]).get("tiny_1v5r_gt")
    # the fixture is a consistent scene (STEP 0 fix): nothing activates the default profile; a sensitive one does
    assert RP.run_report(run, DEF, gt="off")["summary"]["events"] == 0
    c = DEF.canonical()
    c["stages"].update(fcw_ttc_s=4.0, partial_ttc_s=3.0, full_ttc_s=2.0, activation_stage="fcw")
    c["predict"]["horizon_s"] = 5.0
    c["persistence"].update(min_confirm_s=0.0, min_track_age_s=0.0)
    c["relevance"]["min_closing_m_s"] = 0.0
    sens = PM.from_mapping({**c, "name": "sensitive", "description": "test"})
    off = RP.run_report(run, sens, gt="off")
    on = RP.run_report(run, sens, gt="auto")
    assert off["run"]["has_gt"] is False and on["run"]["has_gt"] is True
    assert off["sequences"][0]["events"][0]["event_id"] == on["sequences"][0]["events"][0]["event_id"]
    assert on["sequences"][0]["events"][0]["classify"]["class"] in ("true", "false")
    assert all(r["rule"] for r in on["sequences"][0]["events"][0]["rules"])
    json.dumps(on)
    o = RI.sequence_input(run, "seq_0001", DEF).frames[10].objects[0]
    assert o.sector in ("fc1", "radar-only") and o.slot_type in ("learned", "memory", "radar")


def test_synthetic_fixture_time_base_matches_ego_motion():
    """STEP 0 regression: scene motion was integrated with dt 0.1 s while 1v5r frames are 1/15 s apart, so positions moved 1.5x
    faster than velocity and ego speed said (the motion gate saw 23.8 vs 12.6 m/s). The frame-to-frame change of a GT
    centre (ego frame) must equal (v_over_ground - v_ego) * dt."""
    import statistics
    run = Store(helpers.tiny_1v5r_gt_runs()["runs_dir"]).get("tiny_1v5r_gt")
    seq = "seq_0001"
    prev: dict = {}
    errs = []
    for i in run.seq_frames[seq]:
        fr = run.frame(seq, i)
        t, ev = fr["timestamp_ns"] / 1e9, fr["ego_motion"]["velocity"][0]
        cur = {g["track_id"]: (t, g["center"][0], g["velocity"][0]) for g in fr["gt"] if not g.get("ignore")}
        for k, (t1, x1, v1) in cur.items():
            if k in prev and abs(x1) < 60:
                t0, x0, v0 = prev[k]
                errs.append(abs((x1 - x0) / (t1 - t0) - ((v1 + v0) / 2 - ev)))
        prev = cur
    assert len(errs) > 100 and statistics.median(errs) < 1.0, statistics.median(errs)


def test_lidar_gt_fixture_still_works():
    run = Store(helpers.tiny_1v5r_gt_runs()["gt_runs_dir"]).get("tiny_gt_lidar")
    rep = RP.run_report(run, DEF)
    assert rep["run"]["has_gt"] is True and rep["sequences"][0]["n_frames"] == 24
    assert "surrogate" in RP.render_markdown(rep)
    assert "radar" in {s["kind"] for s in run.manifest["model"]["sensors"]}


# ------------------------------------------------------------------------------------------------ CLI
def _cli(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-I", "-B", os.path.join(WS, "tools", "aeb", "aeb_report.py"), *args],
                          capture_output=True, text=True, env=env, timeout=300, check=False)


def test_cli_writes_the_report_and_prints_the_marker(scen_dir, tmp_path):
    r = _cli("aeb_known_negative_vegetation_ped", "--runs-dir", scen_dir, "--expect", "none", "--out", str(tmp_path),
             "--fail-on-false")
    assert r.returncode == 1, r.stderr
    line = next(x for x in r.stdout.splitlines() if x.startswith("GTDEBUG_AEB_REPORT "))
    info = json.loads(line.split(" ", 1)[1])
    assert info["verdicts"] == {"FALSE_ACTIVATION": 1} and info["false_activations"] == 1
    assert os.path.isfile(info["report"]) and "surrogate" in _read(info["report"]).decode("utf-8")
    ok = _cli("aeb_known_negative_clean", "--runs-dir", scen_dir, "--expect", "none", "--out", str(tmp_path), "--fail-on-false")
    assert ok.returncode == 0, ok.stderr


def test_cli_with_a_malformed_bundle_reports_it_and_still_does_the_other_runs(scen_dir, tmp_path):
    runs = tmp_path / "runs"
    for name in ("good", "broken"):
        shutil.copytree(os.path.join(scen_dir, "aeb_known_negative_clean"), runs / name)
    for f in (runs / "broken" / "frames").rglob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr["ego_motion"] = {"velocity": [None, None], "yaw_rate": 0.0}      # schema-valid, but float(None) is a TypeError in the run input
        f.write_text(json.dumps(fr), encoding="utf-8")
    r = _cli("broken", "good", "--runs-dir", str(runs), "--expect", "none", "--out", str(tmp_path / "o"))
    assert r.returncode == 2 and "Traceback" not in r.stderr and "aeb_report: broken: TypeError" in r.stderr
    assert "GTDEBUG_AEB_REPORT" in r.stdout and '"run": "good"' in r.stdout          # the failure did not stop the next run


def test_a_reversing_ego_is_not_a_forward_aeb_case(scen_dir, tmp_path):
    """Reversing at 15 m/s towards... away from a lead 60 m ahead: the speed is signed (vx < 0), so no forward activation and no forward path
    (the old unsigned hypot() simulated the ego driving FORWARD at 15 m/s and activated)."""
    from gtdebug_backend.aeb import overlay as OV
    dst = tmp_path / "runs"
    shutil.copytree(os.path.join(scen_dir, "aeb_stationary_lead"), dst / "rev")
    shutil.copytree(os.path.join(scen_dir, "aeb_stationary_lead"), dst / "fwd")
    for f in (dst / "rev" / "frames").rglob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        em = fr["ego_motion"]
        em["velocity"] = [-abs(em["velocity"][0]), em["velocity"][1]]
        f.write_text(json.dumps(fr), encoding="utf-8")
    fwd = OV.simulate(Store(str(dst)).get("fwd"), "seq_0001", DEF)
    rev = OV.simulate(Store(str(dst)).get("rev"), "seq_0001", DEF)
    assert fwd.res.events and fwd.si.frames[10].ego.speed_m_s > 0
    assert rev.si.frames[10].ego.speed_m_s < 0 and rev.si.frames[10].ego.vx_m_s < 0
    assert rev.res.events == []
    assert all(d.stage == "none" and not d.ego_speed_ok for d in rev.res.decisions)


def test_cli_errors_are_clean(scen_dir, tmp_path):
    for args in (["nope", "--runs-dir", scen_dir], ["aeb_cut_in", "--runs-dir", scen_dir, "--profile", "../x"],
                 ["aeb_cut_in", "--runs-dir", scen_dir, "--expect", "maybe"]):
        r = _cli(*args, "--out", str(tmp_path))
        assert r.returncode == 2 and "aeb_report:" in r.stderr and "Traceback" not in r.stderr, (args, r.stderr)


def test_object_dataclass_is_frozen():
    o = H.obj()
    assert isinstance(o, AebObject)
    with pytest.raises(AttributeError):
        o.x_m = 1.0   # type: ignore[misc]
