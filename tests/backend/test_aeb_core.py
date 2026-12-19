"""AEB surrogate core (aeb/params, corridor, predict, gates, simulator): analytic TTC, corridor arcs, persistence, stages,
holds, speed limits, gates (off / observe / enforce / unavailable), determinism and profile validation."""
from __future__ import annotations

import json
import math
import os
import tempfile

import aeb_helpers as H
import pytest
from gtdebug_backend.aeb import corridor as C
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import predict as P
from gtdebug_backend.aeb import simulator as S
from gtdebug_backend.aeb.model import EgoState, Event, FrameInput, RadarStats

DEF = PM.load_profile("default")


def _with(**sections) -> PM.Params:
    d = DEF.to_dict()
    for sec, over in sections.items():
        d[sec] = {**d[sec], **over} if not any(isinstance(v, dict) for v in over.values()) else _merge(d[sec], over)
    return PM.from_mapping(d)


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) else v
    return out


# ------------------------------------------------------------------------------------------------ params
def test_profiles_load_and_differ():
    names = PM.profile_names()
    assert {"default", "gated", "evaluator_corridor"} <= set(names)
    g, e = PM.load_profile("gated"), PM.load_profile("evaluator_corridor")
    assert g.gates.motion.mode == "enforce" and DEF.gates.motion.mode == "observe"
    assert e.corridor.half_width_m == 1.875 and e.relevance.require_in_corridor
    assert len({DEF.key(), g.key(), e.key()}) == 3
    assert "surrogate" in DEF.label() and "not the production AEB" in DEF.label()


def test_key_ignores_name_and_description_but_not_values():
    d = DEF.to_dict()
    d["name"], d["description"] = "other", "x"
    assert PM.from_mapping(d).key() == DEF.key()
    d["stages"]["partial_ttc_s"] = 1.5
    assert PM.from_mapping(d).key() != DEF.key()


@pytest.mark.parametrize("patch,msg", [
    ({"stages": {"nope": 1}}, "stages.nope"),
    ({"stages": {"partial_ttc_s": 99.0}}, "outside"),
    ({"stages": {"partial_ttc_s": 3.0}}, "full_ttc_s <= partial_ttc_s <= fcw_ttc_s"),
    ({"corridor": {"path": "spline"}}, "one of arc, straight"),
    ({"predict": {"horizon_s": "4"}}, "must be a number"),
    ({"persistence": {"min_confirm_s": "x"}}, "must be a number"),
    ({"persistence": {"min_frames": 3}}, "persistence.min_frames"),
    ({"gates": {"motion": {"mode": "maybe"}}}, "gates.motion.mode"),
    ({"relevance": {"require_in_corridor": 1}}, "true or false"),
    ({"relevance": {"vehicle_names": "car"}}, "list of non-empty strings"),
    ({"bogus": {}}, "bogus"),
])
def test_invalid_values_are_refused_with_the_key_path(patch, msg):
    d = DEF.to_dict()
    for k, v in patch.items():
        d[k] = _merge(d.get(k, {}), v) if isinstance(v, dict) and isinstance(d.get(k), dict) else v
    with pytest.raises(PM.ParamError, match=msg):
        PM.from_mapping(d)


def test_profile_name_is_checked_and_extends_loops_refused():
    for bad in ("../x", "Default", "a b", ""):
        with pytest.raises(PM.ParamError):
            PM.load_profile(bad)
    with tempfile.TemporaryDirectory() as td:
        for n, other in (("a", "b"), ("b", "a")):
            with open(os.path.join(td, f"{n}.toml"), "w", encoding="utf-8") as f:
                f.write(f'extends = "{other}"\n')
        with pytest.raises(PM.ParamError, match="loops"):
            PM.load_profile("a", td)


# ------------------------------------------------------------------------------------------------ corridor
def test_arc_geometry_left_and_right():
    left = C.make_path(10.0, 0.2, DEF.corridor)
    assert left.kind == "arc" and left.radius_m == pytest.approx(50.0)
    x, y, psi = C.pose_at(left, 2.0)
    assert (x, y, psi) == pytest.approx((50 * math.sin(0.4), 50 * (1 - math.cos(0.4)), 0.4))
    s, d = C.frenet(left, x, y)
    assert s == pytest.approx(20.0) and d == pytest.approx(0.0, abs=1e-9)
    assert C.frenet(left, x, y - 1.0)[1] == pytest.approx(-1.0, abs=0.1)    # outside of the curve = right of the path
    assert C.frenet(left, x, y + 1.0)[1] == pytest.approx(1.0, abs=0.1)
    right = C.make_path(10.0, -0.2, DEF.corridor)
    xr, yr, _ = C.pose_at(right, 2.0)
    assert (xr, yr) == pytest.approx((x, -y))
    assert C.frenet(right, xr, yr)[1] == pytest.approx(0.0, abs=1e-9)
    assert C.frenet(right, xr, yr + 1.0)[1] == pytest.approx(1.0, abs=0.1)   # left of a right turn = outside the curve


def test_straight_below_the_yaw_rate_limit_and_at_low_speed():
    assert C.make_path(10.0, 0.004, DEF.corridor).kind == "straight"
    assert C.make_path(0.05, 0.3, DEF.corridor).kind == "straight"


def test_corridor_width_and_fixed_evaluator_corridor():
    path = C.make_path(10.0, 0.0, DEF.corridor)
    assert C.in_corridor(path, DEF.corridor, DEF.ego, 20.0, 1.2, 0.0, 4.5, 1.9)       # 1.25 half + 0.95 object
    assert not C.in_corridor(path, DEF.corridor, DEF.ego, 20.0, 2.4, 0.0, 4.5, 1.9)
    e = PM.load_profile("evaluator_corridor")
    ep = C.make_path(10.0, 0.0, e.corridor)
    assert C.in_corridor(ep, e.corridor, e.ego, 20.0, 1.8, 0.1)
    assert not C.in_corridor(ep, e.corridor, e.ego, 20.0, 1.9, 0.1)           # |y| <= 1.875
    assert not C.in_corridor(ep, e.corridor, e.ego, 20.0, 0.0, math.radians(50))   # yaw <= 45 deg
    assert not C.in_corridor(ep, e.corridor, e.ego, -1.0, 0.0, 0.0)
    assert not C.in_corridor(ep, e.corridor, e.ego, 101.0, 0.0, 0.0)


def test_polygon_is_closed_outline_of_the_right_width():
    path = C.make_path(10.0, 0.0, DEF.corridor)
    poly = C.polygon(path, DEF.corridor, DEF.ego, 50.0, 4)
    assert len(poly) == 10 and poly[0] == [0.0, 1.25] and poly[-1] == [0.0, -1.25] and poly[4] == [50.0, 1.25]


# ------------------------------------------------------------------------------------------------ predict
def _ttc(o, speed=15.0, yaw_rate=0.0, p=DEF):
    e = H.ego(speed, yaw_rate)
    return P.predict_object(o, "pedestrian" if o.cls_name == "pedestrian" else "vehicle", e,
                            C.make_path(speed, yaw_rate, p.corridor), p)


def test_lead_ttc_matches_the_geometry_within_one_step():
    pr = _ttc(H.obj(x=30.0))
    # ego front circle edge 3.65 m, actor rear circle edge x - 2.25 m, safety margin 0.2 m
    expected = (30.0 - 3.65 - 2.25 - 0.2) / 15.0
    assert pr.ttc_s is not None and abs(pr.ttc_s - expected) <= DEF.predict.dt_s
    assert pr.closing_m_s == pytest.approx(15.0) and pr.ttc_long_s == pytest.approx(2.0)


def test_no_ttc_when_not_closing_or_beyond_horizon_or_behind():
    assert _ttc(H.obj(x=30.0, vx=15.0)).ttc_s is None             # same speed
    assert _ttc(H.obj(x=30.0, vx=20.0)).ttc_s is None             # pulling away
    assert _ttc(H.obj(x=80.0), speed=15.0).ttc_s is None          # 80 m / 15 m/s = 5.3 s > 4 s horizon
    assert _ttc(H.obj(x=-10.0, vx=30.0)).ttc_s is None            # behind
    assert _ttc(H.obj(x=30.0, y=6.0)).ttc_s is None               # next lane


def test_already_overlapping_gives_zero_and_in_front_rule():
    assert _ttc(H.obj(x=4.0)).ttc_s == 0.0
    assert _ttc(H.obj(x=-3.0, vx=0.0)).ttc_s is None              # centre behind the ego centre


def test_arc_collision_left_vs_right():
    o_left = H.obj(x=50 * math.sin(0.4), y=50 * (1 - math.cos(0.4)))
    o_right = H.obj(x=o_left.x_m, y=-o_left.y_m)
    pl = _ttc(o_left, 10.0, 0.2)
    assert pl.ttc_s is not None and 1.0 < pl.ttc_s < 2.2
    assert _ttc(o_right, 10.0, 0.2).ttc_s is None
    pr = _ttc(o_right, 10.0, -0.2)
    assert pr.ttc_s == pytest.approx(pl.ttc_s)                     # mirror image
    assert _ttc(o_left, 10.0, -0.2).ttc_s is None


def test_crossing_pedestrian_and_zero_velocity_pedestrian():
    ped = H.obj(x=20.0, y=3.0, vy=-1.5, cls_name="pedestrian")      # reaches y = 0 at 2 s, ego there at 1.33 s
    pr = _ttc(ped)
    assert pr.ttc_s is not None and pr.t_enter_s is not None
    assert abs(pr.t_enter_s - 0.95) <= DEF.predict.dt_s and pr.ttc_s >= pr.t_enter_s
    still = H.obj(x=20.0, y=3.0, cls_name="pedestrian")
    assert _ttc(still).ttc_s is None                                # v = 0 at 3 m lateral: no collision


def test_ctrv_turns_the_object_into_the_path():
    o = H.obj(x=30.0, y=-4.0, vx=0.0, vy=3.0, yaw_rate=0.0)
    cv = _ttc(o, 12.0)
    o_turn = H.obj(x=30.0, y=-4.0, vx=0.0, vy=3.0, yaw_rate=-0.8)  # turns right: away from the path
    ctrv = PM.from_mapping({**DEF.to_dict(), "predict": {**DEF.to_dict()["predict"], "model": "ctrv"}})
    assert _ttc(o_turn, 12.0, p=ctrv).ttc_s != cv.ttc_s
    assert P.object_state_at(o_turn, 0.0, "ctrv")[:2] == (30.0, -4.0)
    assert P.object_state_at(o_turn, 1.0, "cv")[:2] == (30.0, -1.0)


def test_circle_counts_follow_the_reference_rules():
    pc = DEF.predict
    assert P.circle_count(0.7, 0.7, pc, ego=False) == 1
    assert P.circle_count(4.5, 1.9, pc, ego=False) == 3
    assert P.circle_count(4.7, 2.0, pc, ego=True) == 3            # max(min_circles 3, ceil(2.7 / (2 * 0.7)) + 1)
    assert P.circle_count(4.7, 2.0, PM.from_mapping({**DEF.to_dict(), "predict": {**DEF.to_dict()["predict"],
                                                                                   "target_overlap_ratio": 0.5}}).predict,
                          ego=True) == 4
    assert P.circle_count(10.0, 2.6, pc, ego=False) == 6
    assert P.circle_offsets(4.5, 1.9, 3) == pytest.approx([-1.3, 0.0, 1.3])


# ------------------------------------------------------------------------------------------------ simulator
def _run(frs, p=DEF):
    return S.run_sequence(p, "s", frs)


def test_lead_activates_with_the_stage_ladder_and_one_event():
    res = _run(H.approaching(60, gap0=60.0))
    stages = [d.stage for d in res.decisions]
    assert stages[0] == "none" and "fcw" in stages and "partial" in stages and "full" in stages
    assert stages.index("fcw") < stages.index("partial") < stages.index("full")
    assert len(res.events) == 1 and res.events[0].peak_stage == "full" and res.events[0].target_track_id == 1


def test_activation_stage_fcw_vs_partial_event_counts():
    same_speed = H.frames(30, lambda k, t: [H.obj(1, 33.0, 0.0, 15.0)])
    assert not _run(same_speed).events
    # a target that stays at TTC ~2.3 s (fcw band only) never creates an event with activation_stage = partial
    held = H.frames(30, lambda k, t: [H.obj(1, 40.0, 0.0, 0.0)], speed=15.0)       # static 40 m ahead in every frame
    res = _run(held)
    assert all(d.stage in ("none", "fcw") for d in res.decisions) and not res.events
    p_fcw = _with(stages={"activation_stage": "fcw"})
    assert len(_run(held, p_fcw).events) == 1


def test_persistence_boundary_two_vs_three_frames():
    def frs(n_on):
        return H.frames(12, lambda k, t: [H.obj(1, 12.0, 0.0, 0.0, age=10)] if 4 <= k < 4 + n_on else [])
    assert not _run(frs(2)).events
    assert len(_run(frs(3)).events) == 1
    young = H.frames(12, lambda k, t: [H.obj(1, 12.0, 0.0, 0.0, age=1)])
    assert not _run(young).events and "persistence" in _run(young).decisions[5].objects[0].reasons
    untracked = H.frames(12, lambda k, t: [H.obj(1, 12.0, 0.0, 0.0, track_id=-1)])
    assert "untracked" in _run(untracked).decisions[5].objects[0].reasons
    off = _with(persistence={"min_confirm_s": 0.0, "min_track_age_s": 0.0})
    assert _run(untracked, off).events


def test_hold_keeps_the_stage_for_min_hold_s():
    def make(k, t):
        return [H.obj(1, 12.0, 0.0, 0.0)] if k < 8 else []
    res = _run(H.frames(20, make))
    last_on = max(d.index for d in res.decisions if d.raw_stage != "none")
    held = [d for d in res.decisions if d.index > last_on and d.stage != "none"]
    assert len(held) == 5 and res.events[0].end_index == last_on + 5     # 0.5 s hold at 10 Hz


def test_ego_speed_limits_block_activation():
    slow = H.frames(15, lambda k, t: [H.obj(1, 6.0, 0.0, 0.0)], speed=2.0)
    assert not _run(slow).events and not _run(slow).decisions[8].ego_speed_ok
    fast = H.frames(15, lambda k, t: [H.obj(1, 40.0, 0.0, 0.0)], speed=45.0)
    assert not _run(fast).events


def test_relevance_reasons_in_order():
    ego_frames = H.frames(8, lambda k, t: [H.obj(1, 25.0, 0.0, 0.0, cls_name="traffic_cone"),
                                           H.obj(2, 25.0, 0.0, 0.0, score=0.2),
                                           H.obj(3, 150.0, 0.0, 0.0),
                                           H.obj(4, 25.0, 0.0, 20.0),
                                           H.obj(5, 25.0, 8.0, 0.0)])
    ds = _run(ego_frames).decisions[6].objects
    assert [d.reasons[0] for d in ds] == ["class", "score", "range", "not_closing", "no_path"]
    assert not any(d.relevant for d in ds)


def test_corridor_requirement_of_the_evaluator_profile():
    e = PM.load_profile("evaluator_corridor")
    crossing = H.frames(30, lambda k, t: [H.obj(1, 20.0 - 15 * t, 3.0 - 1.5 * t, -0.0, -1.5, "pedestrian")])
    # moving pedestrian: relevant in the default profile through its predicted path, not for the fixed corridor
    assert _run(crossing).events or _run(crossing, DEF).events
    assert "outside_corridor" in _run(crossing, e).decisions[5].objects[0].reasons


def test_gates_observe_enforce_off_and_unavailable():
    frs = H.approaching(16, 40.0, radar=RadarStats(0))             # consistent motion, no radar points, judged from 15 m
    obs = _run(frs)
    g = {x.name: x for x in obs.decisions[10].objects[0].gates}
    assert g["radar_support"].passed is False and g["radar_support"].mode == "observe"
    assert obs.events                                              # observe never suppresses
    assert obs.decisions[10].objects[0].would_suppress == ("radar_support",)
    enf = _run(frs, _with(gates={"radar_support": {"mode": "enforce"}}))
    assert not enf.events and enf.decisions[10].objects[0].suppressed_by == "radar_support"
    assert "gate:radar_support" in enf.decisions[10].objects[0].reasons
    off = _run(frs, _with(gates={"radar_support": {"mode": "off"}}))
    assert "radar_support" not in {x.name for x in off.decisions[10].objects[0].gates} and off.events
    nodata = _run(H.approaching(16, 40.0), _with(gates={"radar_support": {"mode": "enforce"}}))
    gg = {x.name: x for x in nodata.decisions[10].objects[0].gates}["radar_support"]
    assert gg.passed is None and nodata.events                      # unavailable never suppresses, never passes


def test_observe_and_enforce_change_only_the_suppression():
    frs = H.approaching(16, 40.0, radar=RadarStats(0))
    a, b = _run(frs), _run(frs, _with(gates={"radar_support": {"mode": "enforce"}}))
    for da, db in zip(a.decisions, b.decisions, strict=True):
        for oa, ob in zip(da.objects, db.objects, strict=True):
            assert (oa.ttc_s, oa.t_enter_s, oa.in_corridor, [g.value for g in oa.gates]) == \
                (ob.ttc_s, ob.t_enter_s, ob.in_corridor, [g.value for g in ob.gates])


def test_doppler_gate():
    def run(res_m_s, vx=-3.0, points=4):
        frs = H.frames(12, lambda k, t: [H.obj(1, 25.0, 0.0, vx, radar=RadarStats(points, 5.0, res_m_s))], speed=10.0)
        return {g.name: g for g in _run(frs).decisions[8].objects[0].gates}["doppler"]
    assert run(0.3).passed is True
    bad = run(2.5)
    assert bad.passed is False and bad.value == 2.5 and bad.threshold == 1.0
    assert run(2.5, points=1).passed is None
    frs = H.frames(12, lambda k, t: [H.obj(1, 25.0, 0.0, 0.2, radar=RadarStats(4, 5.0, 2.5))], speed=10.0)
    assert "doppler" not in {g.name for g in _run(frs).decisions[8].objects[0].gates}   # radial part < 0.5: not applicable


def test_motion_gate_flags_invented_velocity_and_yaw_flip():
    # object stands still but the model says it moves 3 m/s towards the ego path
    frs = H.frames(20, lambda k, t: [H.obj(1, 25.0, 4.0, 0.0, -3.0, "pedestrian")], speed=10.0)
    m = {g.name: g for g in _run(frs).decisions[15].objects[0].gates}["motion"]
    assert m.passed is False and m.value is not None and m.value > 1.0 and "position change" in m.reason
    # consistent motion passes
    ok = H.frames(20, lambda k, t: [H.obj(1, 25.0, 4.0 - 1.5 * t, 0.0, -1.5, "pedestrian")], speed=0.0 + 10.0)
    ok = [FrameInput(f.seq, f.index, f.t_s, EgoState(0.0, 0.0, 0.0, 0.0), f.objects) for f in ok]
    assert {g.name: g for g in _run(ok).decisions[15].objects[0].gates}["motion"].passed is True
    # yaw flips by 90 degrees within the window while position and velocity are consistent
    flip = [FrameInput("s", k, k * 0.1, EgoState(0.0, 0.0, 0.0, 0.0),
                       (H.obj(1, 20.0, 3.0, 0.0, 0.0, yaw=0.0 if k < 12 else math.pi / 2),)) for k in range(16)]
    g = {x.name: x for x in _run(flip).decisions[14].objects[0].gates}["motion"]
    assert g.passed is False and "yaw changed" in g.reason
    # too little history: unavailable
    assert {x.name: x for x in _run(flip).decisions[1].objects[0].gates}["motion"].passed is None


def _world_frames(objs_world, n=20, speed=10.0, yaw_rate=0.0, dt=0.1, cls="car"):
    """Frames of an ego driving ``speed`` / ``yaw_rate`` past objects given by world (x, y, vx, vy); each object is reported in
    the CURRENT ego frame with its velocity over ground in the ego axes (the run convention)."""
    ex = ey = psi = 0.0
    out = []
    for k in range(n):
        c, s_ = math.cos(psi), math.sin(psi)
        objs = []
        for i, (wx, wy, wvx, wvy) in enumerate(objs_world):
            px, py = wx + wvx * k * dt - ex, wy + wvy * k * dt - ey
            objs.append(H.obj(i + 1, c * px + s_ * py, -s_ * px + c * py, c * wvx + s_ * wvy, -s_ * wvx + c * wvy, cls))
        out.append(FrameInput("s", k, k * dt, EgoState(speed, speed, 0.0, yaw_rate, 0.0, "test"), tuple(objs)))
        ex += speed * c * dt
        ey += speed * s_ * dt
        psi += yaw_rate * dt
    return out


@pytest.mark.parametrize("yaw_rate", [0.0, 0.15])
def test_motion_gate_compensates_ego_motion_static_and_moving_objects(yaw_rate):
    """Positions are in the current ego frame, velocities over ground: a static object seen from a moving (and turning) ego
    passes the motion gate with a ~0 difference; a mover with its true over-ground velocity passes too; the same mover
    reported with the RELATIVE velocity (v_obj - v_ego) is flagged."""
    frs = _world_frames([(60.0, 3.0, 0.0, 0.0), (40.0, -6.0, 5.0, 0.0)], yaw_rate=yaw_rate)
    for i in (0, 1):
        g = {x.name: x for x in _run(frs).decisions[15].objects[i].gates}["motion"]
        assert g.passed is True and g.value is not None and g.value < 0.2, (i, g)
    rel = [FrameInput(f.seq, f.index, f.t_s, f.ego, tuple(
        H.obj(o.id, o.x_m, o.y_m, o.vx_m_s - f.ego.vx_m_s, o.vy_m_s, "car") for o in f.objects)) for f in frs]
    assert {x.name: x for x in _run(rel).decisions[15].objects[0].gates}["motion"].passed is False


def test_ttc_uses_over_ground_velocity_and_ego_velocity():
    """A static object 30 m ahead and a lead driving 15 m/s at the ego speed: the first has a TTC, the second none."""
    static = _run(H.frames(1, lambda k, t: [H.obj(1, 30.0, 0.0, 0.0)], speed=15.0)).decisions[0].objects[0]
    follow = _run(H.frames(1, lambda k, t: [H.obj(1, 30.0, 0.0, 15.0)], speed=15.0)).decisions[0].objects[0]
    assert static.ttc_s is not None and 1.4 < static.ttc_s < 2.0 and follow.ttc_s is None


def test_slow_pedestrian_gate():
    def gate(speed_y, y=4.0):
        frs = H.frames(8, lambda k, t: [H.obj(1, 20.0, y, 0.0, speed_y, "pedestrian")])
        g = {g.name: g for g in _run(frs).decisions[6].objects[0].gates}.get("slow_ped_static")
        assert g is not None
        return g
    assert gate(-0.3).passed is False and gate(-0.3).value == pytest.approx(0.3)
    assert gate(-1.5).passed is True
    assert gate(0.0, y=0.5).passed is True                          # static but already in the corridor
    assert H.frames(1, lambda k, t: [H.obj(1, 20.0, 4.0, 0.0, 0.0, "car")]) and \
        "slow_ped_static" not in {g.name for g in _run(H.frames(8, lambda k, t: [H.obj(1, 20.0, 4.0, 0.0, 0.0)]))
                                  .decisions[6].objects[0].gates}


def test_radar_only_sector_is_not_judged_for_radar_support():
    frs = H.frames(8, lambda k, t: [H.obj(1, 20.0, 0.0, 0.0, sector="radar-only", radar=RadarStats(0))])
    assert "radar_support" not in {g.name for g in _run(frs).decisions[6].objects[0].gates}
    near = H.frames(8, lambda k, t: [H.obj(1, 10.0, 0.0, 0.0, radar=RadarStats(0))])
    assert "radar_support" not in {g.name for g in _run(near).decisions[6].objects[0].gates}


def test_deterministic_bytes_and_events_serialise():
    frs = H.approaching(50, 55.0)
    a, b = _run(frs), _run(frs)
    dump = lambda r: json.dumps([r.events and [e.to_dict() for e in r.events], [d.stage for d in r.decisions]])  # noqa: E731
    assert dump(a) == dump(b)


def test_the_cheap_skip_in_predict_object_gives_identical_results(monkeypatch):
    """Objects far away (the skip) and near (the loop): every field equals the full horizon loop, for straight / arc paths and CTRV."""
    import random
    rnd = random.Random(7)
    for prof in ("default", "evaluator_corridor"):
        p = PM.load_profile(prof)
        for _ in range(400):
            o = H.obj(x=rnd.uniform(-10, 400), y=rnd.uniform(-80, 80), vx=rnd.uniform(-30, 30), vy=rnd.uniform(-30, 30),
                      cls_name=rnd.choice(["car", "truck", "pedestrian", "cyclist"]), yaw=rnd.uniform(-3, 3),
                      yaw_rate=rnd.choice([None, rnd.uniform(-1, 1)]))
            speed, yr = rnd.uniform(0, 35), rnd.choice([0.0, rnd.uniform(-0.4, 0.4)])
            kind = "pedestrian" if o.cls_name == "pedestrian" else "vehicle"
            path, ego = C.make_path(speed, yr, p.corridor), H.ego(speed, yr)
            fast = P.predict_object(o, kind, ego, path, p)
            with monkeypatch.context() as m:
                m.setattr(P, "corridor_reach", lambda *_a: 1e18)           # no skip: the full loop
                full = P.predict_object(o, kind, ego, path, p)
            assert fast == full, (o, speed, yr)


def test_the_cheap_skip_actually_skips_the_far_objects(monkeypatch):
    p = DEF
    o = H.obj(x=900.0, y=300.0)
    calls: list[float] = []
    real = P.object_state_at

    def counting(obj, t, model):
        calls.append(t)
        return real(obj, t, model)

    monkeypatch.setattr(P, "object_state_at", counting)
    pr = P.predict_object(o, "vehicle", H.ego(15.0, 0.0), C.make_path(15.0, 0.0, p.corridor), p)
    assert pr.ttc_s is None and pr.t_enter_s is None and calls == []


def test_a_lower_stage_seen_during_a_higher_hold_gets_its_own_hold():
    """Doc rule 3: a stage is held for min_hold_s after its last frame at that level OR HIGHER. full at 0.0 s, partial at 0.1 s, then
    nothing: full until 0.5 s (its own hold), then partial until 0.6 s (0.1 + 0.5), then none. The old code dropped the partial."""
    sim = S.SurrogateAeb(DEF)                                  # min_hold_s 0.5
    assert DEF.stages.min_hold_s == 0.5
    seq = [(0.0, "full"), (0.1, "partial"), (0.2, "none"), (0.5, "none"), (0.55, "none"), (0.6, "none"), (0.65, "none")]
    got = [sim._hold(t, raw, None) for t, raw in seq]
    assert got == ["full", "full", "full", "full", "partial", "partial", "none"]
    sim.reset("")
    assert [sim._hold(t, raw, None) for t, raw in [(0.0, "partial"), (0.1, "full"), (0.2, "partial"), (0.7, "none")]] == ["partial", "full", "full", "partial"]


def _ev(eid, t0, t1, track, ttc=1.0):
    return Event(eid, "s", int(t0 * 10), int(t1 * 10), t0, t1, "full", track, track, ttc, int(t0 * 10))


def test_an_event_is_removed_only_if_no_activation_overlaps_and_a_changed_target_is_reported():
    from types import SimpleNamespace
    from typing import cast

    import gtdebug_backend.aeb.triage as T
    from gtdebug_backend.aeb.model import SequenceResult

    def res(*events):
        return cast(SequenceResult, SimpleNamespace(events=list(events)))

    orig = _ev("s:10", 1.0, 2.0, track=7)
    nothing = res()
    other_time = res(_ev("s:50", 5.0, 6.0, 7))
    other_target = res(_ev("s:11", 1.1, 2.1, 9))                                # same moment, ANOTHER object: still an activation
    same_target = res(_ev("s:11", 1.1, 2.1, 7), _ev("s:12", 1.2, 2.0, 9))
    late = res(_ev("s:30", 1.9, 3.0, 7))
    assert T._gone(nothing, orig, 7) == (True, None)
    assert T._gone(other_time, orig, 7) == (True, None)
    gone, hit = T._gone(other_target, orig, 7)
    assert gone is False and hit is not None and hit.target_track_id == 9 and T._changed(hit, 7) is True      # the old code called this "removed"
    gone, hit = T._gone(same_target, orig, 7)
    assert gone is False and hit is not None and hit.target_track_id == 7 and T._changed(hit, 7) is False     # the same target is preferred
    assert T._gone(late, orig, 7)[0] is True                                               # delayed beyond DELAY_REMOVES_S
    assert T._changed(None, 7) is False and T._changed(hit, None) is False
