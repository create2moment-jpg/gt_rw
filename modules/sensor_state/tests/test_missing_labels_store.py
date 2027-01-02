"""``missing-labels`` on a small real store: labels are taken out of made-up drives that two models predicted in full, and the answer names exactly those places."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from contract_check import check, schema, validate_result
from helpers import reader_of

import sensor_state
from sensor_state import app
from sensor_state.cli import main
from sensor_state.metrics import missing_labels_run as MR
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    ego_at,
    lidar_points,
    radar_points,
)

NS = 1_000_000_000
FRAMES = 6
EXACT = ("pos_sigma_m=0", "yaw_sigma_deg=0", "size_sigma_m=0", "speed_sigma_m_s=0", "miss_rate=0", "false_per_frame=0", "score_sigma=0")
# parked cars in the world: track number -> (forward, left). 1 to 5 stand side by side, 2.5 m from centre to centre
ROW = {1: (40.0, 5.0), 2: (40.0, 7.5), 3: (40.0, 10.0), 4: (40.0, 12.5), 5: (40.0, 15.0)}
MORE = {6: (30.0, -20.0), 7: (75.0, 0.0), 8: (130.0, -5.0)}


def drive(n: int, labels: dict[int, tuple[float, float]], without: dict[int, Sequence[int]], *, areas: Sequence[tuple[float, float]] = (), kind: str = "manual") -> SceneRecording:
    """We drive past at 4 m/s. ``without``: track number -> frames without its label; ``areas``: ignore areas of 6 x 6 m."""
    out = []
    for f in range(FRAMES):
        x = 2.0 * f
        row = [box(k, (wx - x, wy, 0.75), (4.5, 1.9, 1.5)) for k, (wx, wy) in labels.items() if f not in without.get(k, ())]
        row += [box(None, (wx - x, wy, 0.75), (6.0, 6.0, 2.0), kind="ignore", instance=f"area{i}") for i, (wx, wy) in enumerate(areas)]
        out.append(SceneFrame(NS + f * NS // 2, row, ego_at(x, 0.0, 0.0, 4.0), radar_points([]), lidar_points([])))
    return SceneRecording(key=hashlib.sha256(str(n).encode()).hexdigest(), frames=out, label_kind=kind)


ALL = tuple(range(FRAMES))


class Made:
    """A store whose labels have holes, and one with every label, from which the predictions are made."""

    def __init__(self, tmp: Path, scenes: Sequence[dict[str, Any]]) -> None:
        self.tmp, self.store, self.full = tmp, str(tmp / "store"), str(tmp / "full")
        cars = {**ROW, **MORE}
        for out, holes in ((self.store, True), (self.full, False)):
            made = [drive(i, cars, s.get("without", {}) if holes else {}, areas=s.get("areas", ()) if holes else (), kind=s.get("kind", "manual")) for i, s in enumerate(scenes)]
            assert sensor_state.build(out=out, reader=reader_of(*made)).exit_code == 0

    def blind_to(self, *cars: int) -> str:
        """A store without these cars: who predicts from it does not see them."""
        out = str(self.tmp / f"without_{'_'.join(map(str, cars))}")
        made = drive(0, {**ROW, **MORE}, {c: ALL for c in cars})
        assert sensor_state.build(out=out, reader=reader_of(made)).exit_code == 0
        return out

    def model(self, name: str, *, options: Sequence[str] = (), by_class: str = "", data: str = "", **judged: Any) -> tuple[str, str]:
        r = app.add_run(store=self.store, reader="synthetic", data=data or self.full, reader_options=[*EXACT, *options], run_name=name, config_name=name, **judged)
        assert r.exit_code == 0, r.problems
        rules = self.tmp / f"{name}.toml"
        rules.write_text(f"[rule.strict]\ndistance_m = 2.0\nsame_class = true\nscore_min = 0.3\n{by_class}", encoding="utf-8")
        m = app.match(store=self.store, run=r.result["run_id"], rules_file=str(rules))
        assert m.exit_code == 0, m.problems
        return m.result["match_set_id"], name

    def ask(self, *models: tuple[str, str]) -> dict[str, Any]:
        r = app.missing_labels(store=self.store, models=models)
        assert r.exit_code == 0, r.problems
        return r.result


def places(kind: dict[str, Any], which: str = "suspicions") -> list[tuple[float | None, float | None, int]]:
    """(place in the world, frames) of every suspicion."""
    return sorted((c["x_m"] + 2.0 * c["frame_index"], c["y_m"], c["frames"]) for c in kind[which])


def test_a_label_taken_out_of_a_row_is_found_and_what_is_explained_is_not(tmp_path):
    made = Made(tmp_path, [{"without": {3: ALL, 8: ALL}}, {}, {"without": {6: ALL, 7: (3, 4, 5)}, "areas": [(30.0, -20.0)]}, {"without": {2: (1, 2)}, "kind": "auto"}])
    a, b = made.model("a", options=["seed=1"]), made.model("b", options=["seed=2", "score_hit=0.6"])
    before = {p: p.stat().st_mtime_ns for p in Path(made.store).rglob("*")}
    got = made.ask(a, b)
    assert {p: p.stat().st_mtime_ns for p in Path(made.store).rglob("*")} == before
    assert not check(got, schema("missing-labels")) and got["usage"] == "test"
    manual, auto = got["kinds"]
    assert places(manual) == [(40.0, 10.0, 6)] == places(manual, "largest")     # not the one beyond 100 m, in the ignore area, or whose own label ends where the boxes go on
    assert (manual["fired"], manual["continues_label"], manual["recordings"], manual["recordings_checked"], manual["frames_checked"]) == (1, 1, 3, 3, 3 * FRAMES)
    assert (auto["label_kind"], auto["fired"], auto["suspicions"], auto["largest_sequence_share"]) == ("auto", 0, [], None)        # two frames are too few
    (c,) = manual["suspicions"]
    whole = schema("missing-labels")["$defs"]["suspicion"]
    assert not check(c, whole)
    assert (c["seen_by"], c["first_frame_index"], c["last_frame_index"], c["frame_index"]) == (["m0", "m1"], 0, 5, 5)                                            # the nearest of six
    assert (c["x_m"], c["distance_m"], c["length_m"], c["width_m"]) == (30.0, round(math.hypot(30, 10), 1), 4.5, 1.9)
    assert c["points"] == [[NS + f * NS // 2, 40.0 - 2 * f, 10.0] for f in ALL] and len(c["boxes"]) == 12
    first = dict(zip(got["box_columns"], c["boxes"][1], strict=True))
    assert first == {"model": "m1", "frame_index": 0, "x_m": 40.0, "y_m": 10.0, "z_m": 0.75, "length_m": 4.5, "width_m": 1.9, "height_m": 1.5, "yaw_deg": 0.0, "score": 0.6}
    assert [(m["id"], m["name"], m["score_limit"], m["evaluation_range_known"]) for m in got["models"]] == [("m0", "a", 0.3, False), ("m1", "b", 0.3, False)]
    assert "does not prove" in MR.render(got) and "1 more continue a labelled object" in MR.render(got)


def test_only_where_all_models_are_judged_and_with_the_limit_of_each(tmp_path):
    made = Made(tmp_path, [{"without": {3: ALL, 7: ALL}}])
    near, far = made.model("near", options=["seed=1"], evaluation_range=["50"]), made.model("far", options=["seed=2"], evaluation_range=["100"])
    got = made.ask(near, far)
    assert places(got["kinds"][0]) == [(40.0, 10.0, 6)] and got["searched"]["evaluation_range"]["all_m"] == 50.0
    # from -48 to 9 m to the side: the car at 10 m is not asked for; a labelled one outside this grid gets a right box that counts as false, and is no suspicion
    grid = made.model("grid", options=["seed=3"], evaluation_range=["100"], evaluation_grid=[-96, 192, -48, 9])
    assert places(made.ask(grid, far)["kinds"][0]) == [(75.0, 0.0, 6)]
    weak = made.model("weak", options=["seed=4", "score_hit=0.2"])
    assert made.ask(weak, far)["kinds"][0]["fired"] == 0
    own = made.model("own", options=["seed=5", "score_hit=0.2"], by_class="[rule.strict.score_min_by_class]\nPassengerCar = 0.1\n")
    got = made.ask(own, far)
    assert places(got["kinds"][0]) == [(40.0, 10.0, 6), (75.0, 0.0, 6)] and got["models"][0]["score_limit_by_class"] == {"PassengerCar": 0.1}
    three = made.ask(own, far, weak)["kinds"][0]                               # a third model that sees nothing takes nothing away
    assert three["fired"] == 2 and {tuple(c["seen_by"]) for c in three["suspicions"]} == {("m0", "m1")}


def test_a_neighbour_hides_the_car_only_when_no_model_found_it(tmp_path):
    """Car 3 has no label; 2 and 4 stand 2.5 m beside it."""
    made = Made(tmp_path, [{"without": {3: ALL}}])
    a, b, c = made.model("a", data=made.blind_to(2)), made.model("b", data=made.blind_to(4)), made.model("c", data=made.blind_to(2, 4))
    assert places(made.ask(a, b)["kinds"][0]) == [(40.0, 10.0, 6)]
    assert made.ask(a, c)["kinds"][0]["fired"] == 0                            # nobody found car 2: the boxes may be that car in the wrong place
    d = made.model("d", data=made.full)
    assert places(made.ask(a, c, d)["kinds"][0]) == [(40.0, 10.0, 6)]


def test_a_label_no_model_was_asked_for_is_not_missed(tmp_path):
    """Judged up to 11 m to the side: car 4 at 12.5 m counts for nobody, so nobody missed it, and car 3 at 10 m is found beside it."""
    made = Made(tmp_path, [{"without": {3: ALL}}])
    blind = made.blind_to(4, 5)
    a, b = (made.model(n, data=blind, evaluation_range=["100"], evaluation_grid=[-96, 192, -48, 11]) for n in "ab")
    assert places(made.ask(a, b)["kinds"][0]) == [(40.0, 10.0, 6)]


def test_a_wrong_question_is_refused_with_the_way_out(tmp_path, capsys):
    made = Made(tmp_path, [{"without": {3: ALL}}])
    a, b = made.model("a", options=["seed=1"]), made.model("b", options=["seed=2"])
    for models, text in (((a,), "at least two"), ((a, a), "named twice"), ((a, ("0" * 32, "x")), "no match")):
        r = app.missing_labels(store=made.store, models=models)
        assert r.exit_code == 2 and text in r.problems[0].text
    # the command line: the envelope and the schema, and a text for people
    args = ["missing-labels", "--store", made.store, *(x for i, n in (a, b) for x in ("--model", f"{i}={n}"))]
    assert main([*args, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert not validate_result(env) and env["result"]["kinds"][0]["fired"] == 1
    assert main(args) == 0 and "seen by 2 models" in capsys.readouterr().out
    assert main([*args[:3], "--model", "abc"]) == 2 and "MATCH_SET=NAME" in capsys.readouterr().err


def test_the_recordings_of_the_draw_come_in_the_order_of_a_hash_and_all_suspicions_of_one_stay_together(tmp_path, monkeypatch):
    monkeypatch.setattr(MR, "DRAW", 3)
    monkeypatch.setattr(MR, "CASES", 5)
    made = Made(tmp_path, [{"without": {1: ALL, 3: ALL, 5: ALL} if i % 2 else {3: ALL}} for i in range(6)])
    a, b = made.model("a", options=["seed=1"]), made.model("b", options=["seed=2"])
    k = made.ask(a, b)["kinds"][0]
    order = list(dict.fromkeys(c["recording_key"] for c in k["suspicions"]))
    recs = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(6)]
    assert order == sorted(recs, key=lambda r: hashlib.sha256(f"draw/1|several_models|{r}".encode()).hexdigest())[:3]
    assert (k["fired"], k["fired_recordings"], k["largest_sequence_share"]) == (12, 6, 0.25)
    assert len(k["suspicions"]) == sum(3 if recs.index(r) % 2 else 1 for r in order)
    largest = [c["recording_key"] for c in k["largest"]]
    assert len(largest) == 5 and max(map(largest.count, largest)) == MR.PER_RECORDING


def test_frames_that_only_one_model_evaluated_are_not_searched(tmp_path):
    made = Made(tmp_path, [{"without": {3: ALL}}])
    a, b = made.model("a", options=["seed=1"]), made.model("b", options=["seed=2", "unevaluated_rate=0.5"])
    k = made.ask(a, b)["kinds"][0]
    assert 0 < k["frames_checked"] < FRAMES and all(c["frames"] <= k["frames_checked"] for c in k["suspicions"])
