"""``scenarios``: every fault that was built into hand-made tracks is found again with its size and its sign, and only where it is."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest
from contract_check import check, schema, validate_result
from metrics_fixtures import real_store
from scenario_fixtures import STEP_S, Box, False_, Label, Ours, World, drive

from sensor_state import app, cli
from sensor_state.core.errors import UsageError
from sensor_state.metrics import engine
from sensor_state.metrics import scenarios as S
from sensor_state.metrics.rows import Run

Fault = Callable[[Label, Ours], Box | None]


def right(_a: Label, _o: Ours) -> Box:
    return Box()


def _inline(sch: Any, defs: Mapping[str, Any]) -> Any:
    """The small validator of the package does not follow ``$ref``."""
    if isinstance(sch, list):
        return [_inline(x, defs) for x in sch]
    if not isinstance(sch, dict):
        return sch
    own = {k: _inline(v, defs) for k, v in sch.items() if k not in ("$ref", "$defs")}
    return {**_inline(defs[sch["$ref"].rsplit("/", 1)[1]], defs), **own} if "$ref" in sch else own


def ask(*runs: Run, **kw: Any) -> dict[str, Any]:
    out = S.compute("hand", opened=list(runs), **kw)
    json.dumps(out, allow_nan=False)
    sch = schema("scenarios")
    assert not check(out, _inline(sch, sch["$defs"])) and S.render(out)
    return out


def of(out: Mapping[str, Any], run: int = 0, band: int | None = None) -> dict[str, Any]:
    part = out["whole"] if band is None else out["bands"][band]
    return {k: v["value"] for k, v in part["models"][run]["measures"].items()}


def texts(out: Mapping[str, Any]) -> str:
    return " | ".join(m["text"] for m in out["messages"])


def seen_as(pattern: str) -> Fault:
    """x = a box, . = none, - = a box under the score limit; by frame."""
    return lambda a, _o: {"x": Box(), ".": None, "-": Box(score=0.1)}[pattern[a.frame]]


# ------------------------------------------------------------------------------------------------------------------ place
@pytest.mark.parametrize("heading", [180.0, 0.0, 90.0, -45.0])
def test_a_box_one_metre_behind(heading):
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    m = of(ask(drive(heading=heading).run(lambda _a, _o: Box(dx=-c, dy=-s))))
    assert (m["along_m"], m["across_m"], m["position_m"], m["spread_m"]) == tuple(pytest.approx(v, abs=1e-6) for v in (-1.0, 0.0, 1.0, 0.0))
    m = of(ask(drive(heading=heading).run(lambda _a, _o: Box(dx=-s, dy=c))))             # one metre to the left of its travel
    assert (m["along_m"], m["across_m"]) == (pytest.approx(0.0, abs=1e-6), pytest.approx(1.0))


def test_noise_around_a_fixed_offset_is_spread_and_not_offset():
    m = of(ask(drive(heading=0.0).run(lambda a, _o: Box(dx=0.5 + (0.3 if a.frame % 2 else -0.3)))))
    assert m["along_m"] == pytest.approx(0.5) and m["spread_m"] == pytest.approx(0.3)


def test_a_model_cannot_win_by_losing_the_hard_ones():
    out = ask(drive(frames=8).run(lambda a, _o: Box(dx=0.1)), drive(frames=8).run(lambda a, _o: Box() if a.frame < 3 else None, name="B", index=1))
    m = out["whole"]["models"][1]["measures"]
    assert m["position_m"] == {"value": None, "n": 8, "interval": None, "over": True, "diff": None, "diff_interval": None}
    assert m["along_m"]["value"] == 0.0 and m["along_m"]["n"] == 3 and "over 4 m" in S.render(out)


def test_found_another_class_far_off_and_not_seen_are_kept_apart():
    boxes = [Box(), Box(dx=3.0), Box(cls="LargeVehicle", dx=1.0), Box(cls="LargeVehicle", dx=3.0), None, Box(score=0.1), Box(cls="LargeVehicle", dx=1.0, score=0.1), Box()]
    out = ask(drive().run(lambda a, _o: boxes[a.frame]))
    m = of(out)
    assert (m["found"], m["wrong_class"], m["not_seen"]) == (2 / 8, 1 / 8, 4 / 8)
    assert out["whole"]["models"][0]["measures"]["along_m"]["n"] == 4                        # the far one and the one of another class are measured
    with_limit = of(ask(drive().run(lambda a, _o: boxes[a.frame], by_class={"LargeVehicle": 0.95})))
    assert with_limit["wrong_class"] == 0 and with_limit["found"] == 2 / 8                   # a box counts from the score limit of its own class


# ------------------------------------------------------------------------------------------------------------------ motion
def test_a_speed_that_is_a_fifth_too_low_and_one_in_the_wrong_direction():
    m = of(ask(drive(heading=180.0).run(lambda a, _o: Box(dvx=-0.2 * a.vx, dvy=-0.2 * a.vy))))
    assert (m["speed_m_s"], m["speed_bias_m_s"], m["speed_across_m_s"]) == (pytest.approx(2.0), pytest.approx(-2.0), pytest.approx(0.0, abs=1e-5))
    m = of(ask(drive(heading=180.0).run(lambda _a, _o: Box(dvx=10.0 - 10.0 * math.cos(0.3), dvy=-10.0 * math.sin(0.3)))))  # 10 m/s too, but turned left
    assert m["speed_across_m_s"] == pytest.approx(10.0 * math.sin(0.3), abs=1e-4) and m["speed_bias_m_s"] == pytest.approx(-0.4466, abs=1e-3)


def test_speed_of_a_standing_object_has_a_size_but_no_direction():
    m = of(ask(drive(speed=0.0).run(lambda _a, _o: Box(dx=1.0, dvx=3.0, dvy=4.0))))
    assert m["speed_m_s"] == pytest.approx(5.0) and all(m[k] is None for k in ("speed_bias_m_s", "speed_across_m_s", "along_m", "across_m", "spread_m"))


def moving(recs: int = 24, mirror: int = 1) -> World:
    """Vehicles of 4 to 20 m/s, oncoming and with us, while our car drives 5 to 14 m/s."""
    labels, ours = [], {}
    for r in range(recs):
        v, way = 4.0 + r % 9 * 2.0, 180.0 if r % 3 else 0.0
        for f in range(8):
            ours[(f"r{r:02d}", f)] = Ours(speed=5.0 + (r * 7 + f) % 10)
            labels.append(Label(f"r{r:02d}", f, f"r{r:02d}-t", 30.0, mirror * 4.0, v if way == 0.0 else -v, 0.0, way))
    return World(labels, ours)


def late_by(s: float) -> Fault:
    """The box of the moment ``s`` earlier, as the object moved over the ground."""
    return lambda a, _o: Box(dx=-a.vx * s, dy=-a.vy * s)


def test_a_box_that_is_late_on_the_motion_of_the_object():
    out = ask(moving().run(late_by(0.1)), moving().run(lambda a, _o: Box(dx=math.copysign(0.5, a.vx)), name="B", index=1))
    assert out["late"][0]["motion"]["ms"] == pytest.approx(100, abs=2) and out["late"][0]["motion"]["recordings"] == 24
    assert out["late"][1]["motion"]["ms"] == pytest.approx(0, abs=2)                          # always half a metre off is no delay
    got = ask(moving().run(lambda a, o: Box(dx=-(a.vx - o.speed) * 0.1)))["late"][0]           # a picture that is late as a whole, our own motion too
    assert got["motion"]["ms"] == pytest.approx(100, abs=2)


def test_late_by_a_fifth_of_a_second_when_our_speed_never_changes():
    w = moving()
    slow = World([replace(a, vx=a.vx / 3) for a in w.labels], dict.fromkeys(w.ours, Ours(speed=10.0)))
    assert ask(slow.run(late_by(0.2)))["late"][0]["motion"]["ms"] == pytest.approx(200, abs=2)


def test_the_link_offset_of_a_frame_is_no_delay_of_the_model():
    def older(a: Label, o: Ours) -> Box:  # the right box for a moment 80 ms before the label
        return Box(dx=-(a.vx - o.speed) * 0.08, dyaw=-(a.turn - o.turn) * 0.08)
    out = ask(moving().run(older, offset_ms=80.0))
    assert out["late"][0]["motion"]["ms"] == pytest.approx(0, abs=2) and out["runs"][0]["link_offset_ms"] == 80.0
    out = ask(turns("target").run(older, offset_ms=80.0))
    assert out["late"][0]["turn"]["ms"] == pytest.approx(0, abs=2)


# ------------------------------------------------------------------------------------------------------------------ heading
def turns(who: str, side: int = 0, recs: int = 24) -> World:
    """The vehicle (``target``) or our car (``us``) turns; ``side`` 1 left, -1 right, 0 both."""
    labels, ours = [], {}
    for r in range(recs):
        for f in range(8):
            w = (4.0 + (r + 3 * f) % 14) * (side or (1 if r % 2 else -1))
            ours[(f"r{r:02d}", f)] = Ours(speed=8.0, turn=w if who == "us" else 0.0)
            labels.append(Label(f"r{r:02d}", f, f"r{r:02d}-t", 20.0, 5.0, 6.0, 0.0, 10.0 * f, turn=w if who == "target" else 0.0))
    return World(labels, ours)


@pytest.mark.parametrize("who", ["target", "us"])
@pytest.mark.parametrize("side", [1, -1, 0])
def test_a_turn_that_is_followed_late(who, side):
    out = ask(turns(who, side).run(lambda a, o: Box(dyaw=-(a.turn - o.turn) * 0.3)))
    assert out["late"][0]["turn"]["ms"] == pytest.approx(300, abs=3)
    m = of(out)
    assert m["behind_turn_deg"] == pytest.approx(-m["heading_deg"], abs=1e-4) and m["behind_turn_deg"] < -2
    assert out["late"][0]["motion"]["ms"] is None or abs(out["late"][0]["motion"]["ms"]) < 2


def test_a_box_the_wrong_way_round_is_its_own_fault():
    m = of(ask(drive().run(lambda a, _o: Box(dyaw=182.0 if a.frame < 2 else 2.0))))
    assert m["turned_around"] == 0.25 and m["heading_deg"] == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------------------------ steady
@pytest.mark.parametrize(("pattern", "want"), [
    ("xxxxxxxx", {"every_frame": 1, "with_holes": 0, "never": 0, "long_hole": 0, "not_again": 0, "misses_after_first": 0, "delay_s": 0, "box_below_limit": None}),
    ("x..xxxxx", {"every_frame": 0, "with_holes": 1, "never": 0, "long_hole": 1, "not_again": 0, "misses_after_first": 100 * 2 / 7, "delay_s": 0, "box_below_limit": 0}),
    ("x.x.xxxx", {"every_frame": 0, "with_holes": 1, "long_hole": 0, "not_again": 0, "misses_after_first": 100 * 2 / 7}),
    ("...xxxxx", {"every_frame": 0, "with_holes": 1, "long_hole": 0, "misses_after_first": 0, "delay_s": 1.5}),
    ("........", {"every_frame": 0, "with_holes": 0, "never": 1, "long_hole": 0, "not_again": 0, "misses_after_first": None, "delay_s": None}),
    ("xxxxxx..", {"with_holes": 1, "long_hole": 1, "not_again": 1}),
    ("xxxxxxx.", {"with_holes": 1, "long_hole": 0, "not_again": 0}),
    ("-xx--.xx", {"long_hole": 1, "misses_after_first": 100 * 3 / 6, "box_below_limit": 2 / 3, "delay_s": 0.5})])
def test_one_object_over_time(pattern, want):
    m = of(ask(drive().run(seen_as(pattern))))
    assert {k: m[k] for k in want} == {k: v if v is None else pytest.approx(v) for k, v in want.items()}


def test_a_hole_of_the_condition_is_bridged_and_a_long_one_is_not():
    def world(gap: int) -> World:
        w = drive(frames=12)
        return World([replace(a, direction="oncoming" if not 4 <= a.frame < 4 + gap else "crossing") for a in w.labels], w.ours)
    for gap, episodes in ((2, 1), (3, 2)):  # 1.5 s from label to label, and 2 s
        out = ask(world(gap).run(right), where=["direction = 'oncoming'"])
        assert out["scenario"] | {"recordings": 1} == {"recordings": 1, "labels": 12 - gap, "tracks": 1, "episodes": episodes, "short_episodes": 0, "split_unknown": 0}


def test_a_frame_that_is_not_judged_neither_extends_nor_ends_a_hole():
    w = drive(frames=12)
    w = World([replace(a, supported=a.frame not in (4, 5, 6, 7)) for a in w.labels], w.ours)
    out = ask(w.run(lambda a, _o: None if a.frame in (3, 8) else Box()), case_run=0)
    assert out["scenario"]["episodes"] == 1 and out["scenario"]["labels"] == 8 and of(out)["long_hole"] == 1
    assert (out["cases"]["episodes"][0]["longest_hole"], out["cases"]["episodes"][0]["judged"], out["cases"]["episodes"][0]["frame_index"]) == (2, 8, 3)
    assert ask(w.run(lambda a, _o: None if a.frame == 3 else Box()), case_run=0)["cases"]["episodes"][0]["longest_hole"] == 1


def test_short_episodes_and_labels_without_a_track_count_for_found_only():
    w = World([Label("r0", f, "short", 20.0, 0.0) for f in range(2)] + [Label("r0", f, None, 40.0, 0.0) for f in range(5)])
    out = ask(w.run(lambda a, _o: None if a.track else Box()))
    assert out["whole"]["labels"] == 7 and out["whole"]["episodes"] == 0 and out["scenario"]["episodes"] == out["scenario"]["short_episodes"] == 1
    assert of(out)["found"] == pytest.approx(5 / 7) and of(out)["every_frame"] is None
    assert "fewer than 3 judged" in texts(out) and "5 labels have no track" in texts(out)


# ------------------------------------------------------------------------------------------------------------------ false boxes
def test_false_boxes_that_stay_and_those_that_jump():
    w = drive(frames=10)
    stays = [False_("r00", f, 30.0, -20.0) for f in range(2, 7)]
    jumps = [False_("r00", f, 10.0 + 15 * (f % 3), -40.0 - 7 * f) for f in range(5)]
    b = [False_("r00", f, 30.5, -20.0) for f in range(2, 7)]
    got = ask(w.run(right, [*stays, *jumps]), w.run(right, b, name="B", index=1), w.run(right, name="C", index=2))["false_boxes"]
    assert [(g["per_100_frames"]["value"], g["staying_per_100_frames"]["value"], g["staying_length_s"], g["staying_shared"]) for g in got] == [(100.0, 10.0, 2.0, 1.0), (50.0, 10.0, 2.0, 1.0), (0.0, 0.0, None, None)]
    assert got[1]["per_100_frames"]["diff"] == -50.0 and "diff" not in got[0]["per_100_frames"]
    alone = ask(w.run(right, stays))["false_boxes"][0]
    assert alone["staying_shared"] is None and alone["scenario_per_100_frames"] is None


def test_a_false_box_is_followed_in_the_world_while_our_car_drives():
    ours = {("r00", f): Ours(speed=20.0, x=10.0 * f) for f in range(6)}
    w = World([Label("r00", f, "t", 30.0, 0.0) for f in range(6)], ours)
    fixed = [False_("r00", f, 60.0 - 10.0 * f, 9.0) for f in range(6)]
    with_us = [False_("r00", f, 60.0, 9.0) for f in range(6)]  # 20 m/s over the ground without saying so: nobody can follow that
    assert [ask(w.run(right, x))["false_boxes"][0]["staying_per_100_frames"]["value"] for x in (fixed, with_us)] == [pytest.approx(100 / 6), 0.0]


def test_a_condition_on_our_car_alone_gives_the_false_boxes_of_its_frames():
    w = drive(frames=10)
    w = World(w.labels, {k: Ours(turn=10.0 if k[1] >= 6 else 0.0) for k in w.ours})
    run = lambda: w.run(right, [False_("r00", f, 30.0, -20.0 - 9 * f) for f in (1, 7, 8)])  # noqa: E731
    got = ask(run(), where=["ego_yaw_rate_deg_s > 5"])
    assert got["false_boxes"][0]["scenario_per_100_frames"]["value"] == 50.0 and got["false_boxes"][0]["per_100_frames"]["value"] == 30.0
    assert got["scenario"]["labels"] == 4 and "in the frames asked for" in S.render(got)
    assert ask(run(), where=["ego_yaw_rate_deg_s > 5", "x_m > 0"])["false_boxes"][0]["scenario_per_100_frames"] is None


def test_equal_false_boxes():
    w = drive(frames=10)
    a = w.run(right, [False_("r00", f, 30.0, -20.0 - 9 * f) for f in range(2)])
    b = lambda: w.run(lambda l, _o: Box(score=0.6 if l.frame < 5 else 0.9), [False_("r00", f, 30.0, -20.0 - 9 * f, score=0.5 + 0.04 * f) for f in range(10)], name="B", index=1)  # noqa: E731, E741
    own, equal = ask(a, b()), ask(w.run(right, [False_("r00", f, 30.0, -20.0 - 9 * f) for f in range(2)]), b(), at="equal")
    assert [x["per_100_frames"]["value"] for x in own["false_boxes"]] == [20.0, 100.0] and [x["per_100_frames"]["value"] for x in equal["false_boxes"]] == [20.0, 20.0]
    assert equal["runs"][1]["score_limit"]["default"] == pytest.approx(0.78) and (of(own, 1)["found"], of(equal, 1)["found"]) == (1.0, 0.5)
    assert of(equal, 1)["box_below_limit"] is None                                             # those misses are before the first find
    lower = ask(w.run(right, [False_("r00", f, 30.0, -20.0 - 9 * f) for f in range(2)]), w.run(right, name="B", index=1), at="equal")
    assert "not at equal false boxes" in texts(lower)


# ------------------------------------------------------------------------------------------------------------------ models and bands
def faulty(k: int) -> Fault:
    return lambda a, _o: None if (a.frame * 7 + int(a.rec[1:]) * 3 + k) % (5 + k) == 0 else Box(dx=0.1 * k + 0.02 * a.frame, dy=0.05 * k, dvx=0.3 * k, dyaw=2.0 * k - 1)


def junk(k: int) -> list[False_]:
    return [False_(f"r{r:02d}", f, 30.0, -20.0 - 9 * k) for r in range(0, 24, k + 1) for f in range(2, 6)]


def test_the_order_of_the_models_changes_no_value():
    w = moving()
    runs = lambda order: [w.run(faulty(k), junk(k), name="ABC"[k], index=i) for i, k in enumerate(order)]  # noqa: E731
    a, b = ask(*runs((0, 1, 2)), split="target_speed"), ask(*runs((2, 0, 1)), split="target_speed")
    plain = lambda m: {k: {n: x for n, x in v.items() if not n.startswith("diff")} if isinstance(v, dict) else v for k, v in m.items() if k != "run"}  # noqa: E731
    for i, k in enumerate((2, 0, 1)):
        assert plain(a["false_boxes"][k]) == plain(b["false_boxes"][i]) and plain(a["late"][k]) == plain(b["late"][i])
        for pa, pb in zip([a["whole"], *a["bands"]], [b["whole"], *b["bands"]], strict=True):
            assert plain(pa["models"][k]["measures"]) == plain(pb["models"][i]["measures"])


def test_two_equal_models_have_no_difference():
    w = moving()
    out = ask(w.run(faulty(1), junk(1)), w.run(faulty(1), junk(1), name="B", index=1), split="our_speed", edges=[0, 8, 20])
    for part in (out["whole"], *out["bands"]):
        for key, m in part["models"][1]["measures"].items():
            assert m["diff"] == (None if m["value"] is None else 0) and m["diff_interval"] in (None, [0.0, 0.0]), key
    assert out["whole"]["models"][1]["measures"]["found"]["diff_interval"] == [0.0, 0.0] and out["whole"]["models"][0]["measures"]["position_m"]["interval"] is not None


def test_a_mirrored_world_mirrors_only_what_has_a_side():
    def fault(side: int) -> Fault:
        return lambda a, o: Box(dx=0.3 - 0.1 * a.vx, dy=side * 0.4, dvy=side * 0.5, dyaw=-(a.turn - o.turn) * 0.2)
    a, b = (of(out) | {k: v["ms"] for k, v in out["late"][0].items() if k != "run"} for side in (1, -1)
            for out in [ask(World([replace(x, turn=side * (x.frame + 5)) for x in moving(mirror=side).labels], moving().ours).run(fault(side)))])
    sides = ("across_m", "speed_across_m_s")
    assert {k: v for k, v in a.items() if k not in sides} == {k: v if v is None else pytest.approx(v, abs=1e-5) for k, v in b.items() if k not in sides}
    assert all(a[k] == pytest.approx(-b[k], abs=1e-5) and a[k] != 0 for k in sides)


def test_bands_hold_what_their_edges_say_and_the_rest_is_told():
    labels = [Label("r0", f, f"t{k}", d, 0.0) for k, d in enumerate((5.0, 10.0, 39.9, 80.0)) for f in range(4)]
    out = ask(World(labels).run(lambda a, _o: None if a.x == 10.0 else Box()), split="distance", edges=[5, 10, 40])
    assert [(b["from"], b["to"], b["labels"], b["episodes"]) for b in out["bands"]] == [(5.0, 10.0, 4, 1), (10.0, 40.0, 8, 2)]
    assert of(out, band=1)["found"] == 0.5 and out["whole"]["labels"] == 16 and "4 labels lie outside the edges" in texts(out)
    out = ask(World([*labels, Label("r0", 9, "t9", 5.0, 0.0, vx=math.nan)]).run(right), split="closing_speed")
    assert out["scenario"]["split_unknown"] == 1 and out["split"]["edges"][0] is None and out["split"]["edges"][-1] is None and out["bands"][1]["labels"] == 16


@pytest.mark.parametrize(("split", "value"), [("target_speed", 5.0), ("closing_speed", 13.0), ("target_turn", 7.0), ("our_turn", 9.0), ("our_speed", 10.0), ("distance", 50.0)])
def test_what_each_split_measures(split, value):
    w = World([Label("r0", f, "t", 30.0, 40.0, vx=-3.0, vy=-4.0, turn=-7.0) for f in range(3)], {("r0", f): Ours(speed=10.0, turn=-9.0) for f in range(3)})
    want = value if split != "closing_speed" else (13.0 * 30 + 4 * 40) / 50                     # it and we come closer
    out = ask(w.run(right), split=split, edges=[want - 0.01, want + 0.01, 1000])
    assert [b["labels"] for b in out["bands"]] == [3, 0]


@pytest.mark.parametrize("recs", [19, 20])
def test_few_recordings_give_values_without_intervals(recs):
    w = drive(recs=recs)
    out = ask(w.run(faulty(0)), w.run(faulty(1), name="B", index=1))
    m = out["whole"]["models"][1]["measures"]["found"]
    assert out["whole"]["few"] is (recs < 20) and (m["interval"] is None) is (recs < 20) and (m["diff_interval"] is None) is (recs < 20) and m["diff"] is not None


def test_found_and_false_boxes_are_those_of_metrics():
    w = moving()
    both = lambda: [w.run(faulty(k), junk(k), name="AB"[k], index=k, evaluated=lambda _r, f, k=k: f != k) for k in range(2)]  # noqa: E731
    for where in ([], ["distance_m < 1000", "vx_m_s > 0"], ["ego_speed_m_s > 9"]):
        ours, theirs = ask(*both(), where=where), engine.compute("hand", opened=both(), where=where)
        for k, answer in enumerate(theirs["answers"]):
            m = ours["whole"]["models"][k]["measures"]["found"]
            assert m["value"] == pytest.approx(answer["recall"]["value"], abs=1e-6) and m["n"] == answer["counts"]["labels"]
            box = ours["false_boxes"][k]["per_100_frames" if not where else "scenario_per_100_frames"]
            if box is not None:
                assert box["value"] == pytest.approx(answer["false_boxes"]["per_100_frames"]) and box["n"] == answer["false_boxes"]["frames"]
        assert ours["ground"] == theirs["comparison"]["common"] and "did not evaluate the same frames" in texts(ours)


def test_manual_and_automatic_labels_are_not_mixed():
    w = drive(recs=5)
    w.kinds = {"r00": "auto", "r01": "auto"}
    out = ask(w.run(right))
    assert (out["label_kind"], out["label_kinds"], out["ground"]["recordings"], out["ground"]["labels"]) == ("manual", ["manual", "auto"], 3, 24) and "never mixed" in texts(out)
    assert ask(w.run(right), label_kind="auto")["scenario"]["labels"] == 16
    with pytest.raises(UsageError, match="no other labels"):
        ask(w.run(right), label_kind="other")


# ------------------------------------------------------------------------------------------------------------------ cases
def test_the_worst_episodes_first_and_two_of_a_recording_at_most():
    holes = {"r0-a": "xxxxx", "r0-b": "x...x", "r0-c": "x..xx", "r1-a": ".....", "r1-b": "xxxxx"}
    w = World([Label(t[:2], f, t, 20.0 + 5 * k, 3.0 * k, 10.0, 0.0) for k, t in enumerate(holes) for f in range(5)])
    fault: Fault = lambda a, _o: {"x": Box(dx=1.0 if a.track == "r1-b" and a.frame == 2 else 0.2), ".": None}[holes[str(a.track)][a.frame]]  # noqa: E731
    got = ask(w.run(fault), case_run=0)["cases"]
    assert (got["run"], got["band"]) == (0, None)
    assert [(c["track_key"], c["longest_hole"], c["missed"], c["frame_index"], c["position_m"]) for c in got["episodes"]] == [
        ("r1-a", 5, 5, 0, None), ("r0-b", 3, 3, 1, None), ("r0-c", 2, 2, 1, 0.2), ("r1-b", 0, 0, 2, 0.2)]
    assert got["episodes"][0]["object_key"] == "o000015" and {c["class"] for c in got["episodes"]} == {"PassengerCar"}
    near = ask(w.run(fault), split="distance", edges=[0, 23, 100], case_run=0, case_band=0)["cases"]
    assert near["band"] == 0 and [c["track_key"] for c in near["episodes"]] == ["r0-a"]
    assert ask(w.run(right), where=["distance_m > 900"], case_run=0)["cases"]["episodes"] == []


def test_the_path_starts_at_the_first_label_with_its_heading_up_and_holds_no_real_place():
    """Our car stands turned by 30 degrees far from the origin; the vehicle drives 5 m per frame to its front, the boxes are 1 m to the left of it."""
    h = math.radians(70.0)
    w = World([Label("r0", f, "t", 20.0 + 5 * f * math.cos(h), 7.0 + 5 * f * math.sin(h), 10 * math.cos(h), 10 * math.sin(h), 70.0) for f in range(3)],
              {("r0", f): Ours(x=5000.0, y=-3000.0, yaw=30.0) for f in range(3)})
    left = Box(dx=-math.sin(h), dy=math.cos(h), dyaw=10.0)
    runs = [w.run(lambda a, _o: None if a.frame == 1 else left), w.run(right, name="B", index=1)]
    path = ask(*runs, case_run=0)["cases"]["episodes"][0]["path"]
    close = lambda points, want: all(p == (None if q is None else pytest.approx(q, abs=2e-3)) for p, q in zip(points, want, strict=True))  # noqa: E731
    label = [[STEP_S * f, 0.0, 5.0 * f, 90.0] for f in range(3)]
    assert close(path["label"], label) and path["models"][0]["run"] == 0 and close(path["models"][1]["points"], label)
    assert close(path["models"][0]["points"], [[0.0, -1.0, 0.0, 100.0], None, [1.0, -1.0, 10.0, 100.0]])


def test_point_n_of_the_path_is_the_same_frame_everywhere_and_an_unknown_heading_is_no_miss():
    """Our place is unknown in frame 2, the box is missing in frame 4 and has no heading in frame 1."""
    w = drive(frames=6)
    w.ours = {k: Ours(x=math.nan) if k[1] == 2 else v for k, v in w.ours.items()}
    run = w.run(lambda a, _o: None if a.frame == 4 else Box(dyaw=math.nan if a.frame == 1 else 0.0))
    case = ask(run, case_run=0)["cases"]["episodes"][0]
    label, points = case["path"]["label"], case["path"]["models"][0]["points"]
    assert case["missed"] == 1 and [p[0] for p in label] == [0.0, 0.5, 1.5, 2.0, 2.5] and len(points) == len(label)
    assert [None if p is None else p[0] for p in points] == [0.0, 0.5, 1.5, None, 2.5]
    assert points[1][3] is None and points[1][:3] == label[1][:3]


def test_two_runs_without_a_common_frame_are_refused_with_the_reason():
    w = drive(frames=6)
    runs = [w.run(right, evaluated=lambda _r, f: f < 3), w.run(right, name="B", index=1, evaluated=lambda _r, f: f >= 3)]
    for kind in (None, "manual"):
        with pytest.raises(UsageError, match="no label in common"):
            ask(*runs, label_kind=kind)


# ------------------------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize(("kw", "words"), [
    ({"split": "colour"}, "--split"), ({"edges": [0, 5]}, "no bands without a split"), ({"split": "distance", "edges": [5, 0]}, "larger than the one before"), ({"split": "distance", "edges": [5]}, "at least two"),
    ({"at": "best"}, "--at"), ({"case_band": 0}, "--case-run"), ({"case_run": 1}, "--case-run"), ({"case_run": 0, "case_band": 0}, "no bands"), ({"where": ["colour = 'red'"]}, "unknown column"),
    ({"where": ["SELECT 1"]}, "not a SELECT"), ({"where": ["x_m > 0) OR (SELECT count(*) FROM frame) > 0 OR (TRUE"]}, "."), ({"where": ["x_m > 0; DROP TABLE match"]}, "."), ({"where": ["x_m"]}, "yes/no")])
def test_what_is_refused(kw, words):
    with pytest.raises(UsageError, match=words):
        ask(drive().run(right), **kw)


def test_a_run_without_the_wide_rules_is_to_be_matched_again():
    for rules in (("strict", "far4m"), ("strict", "any_class"), ("far4m", "any_class")):
        with pytest.raises(UsageError, match="sensor-state match --store hand --run run-A"):
            ask(drive().run(right, rules=rules))


def test_more_than_four_runs_and_different_versions_are_refused():
    runs = [drive().run(right, name=n, index=min(i, 3)) for i, n in enumerate("ABCDE")]
    with pytest.raises(UsageError, match="one to 4"):
        ask(*runs)
    runs[1].dataset_version = "other"
    with pytest.raises(UsageError, match="different dataset versions"):
        ask(*runs[:2])


def test_an_empty_situation_says_so():
    out = ask(drive().run(right), where=["distance_m > 900"], split="distance")
    assert out["scenario"]["labels"] == 0 and of(out)["found"] is None and "Make the condition wider" in texts(out) and out["ground"]["labels"] == 8


def test_edges_from_the_command_line():
    assert S.parse_edges("-inf,0,2.5,inf") == (-math.inf, 0.0, 2.5, math.inf)
    with pytest.raises(UsageError, match="--edges"):
        S.parse_edges("0,five")


def test_the_command_on_a_store(tmp_path, capsys):
    s = real_store(tmp_path, runs=(("seed=1",), ("seed=2", "miss_rate=0.3")), names=("A", "B"))
    args = ["scenarios", "--store", s["store"], "--run", "A", "--run", "B", "--split", "distance", "--edges=0,25,80", "--where", "distance_m < 70", "--case-run", "1"]
    assert cli.main([*args, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    sch = schema("scenarios")
    assert not validate_result(env) and not check(env["result"], _inline(sch, sch["$defs"])) and env["contract_version"] == "1.19"
    out = env["result"]
    assert [b["labels"] for b in out["bands"]] == [48, 48] and out["whole"]["few"] and [r["run_name"] for r in out["runs"]] == ["A", "B"] and out["cases"]["episodes"][0]["path"]["label"]
    theirs = app.metrics(store=s["store"], runs=["A", "B"], where=["distance_m < 70"]).result["answers"]
    assert [of(out, k)["found"] for k in (0, 1)] == [pytest.approx(a["recall"]["value"], abs=1e-6) for a in theirs]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "scenarios: (distance_m < 70), manual labels" in text and "worst episodes of run B" in text
    assert cli.main(["scenarios", "--store", s["store"], "--run", "nobody"]) == 2
    assert app.scenarios(store=s["store"]).exit_code == 0                                        # the newest matched run
    on_sensors = app.scenarios(store=s["store"], runs=["A", "B"], where=["radar_points >= 0", "lidar_points >= 0"])  # the columns of a sensor set are made when they are asked for
    assert on_sensors.exit_code == 0 and on_sensors.result["scenario"]["labels"] == on_sensors.result["ground"]["labels"] == 96


def test_the_choices_of_the_command_are_those_of_the_module():
    [choices] = [a.choices for p in [cli.parser()] for s in p._actions if isinstance(s.choices, dict) for a in s.choices["scenarios"]._actions if a.dest == "split"]
    assert list(choices) == list(S.SPLITS) == schema("scenarios")["properties"]["split"]["properties"]["name"]["enum"]
