"""Objects that several models see and nobody labelled, as a source of the label review: which models are asked, that only ``start`` calculates, and that an answer finds its object again after another night.
A small stand-in for the sensor_state module prints made-up cases; the last test asks the real module about a made-up store."""
from __future__ import annotations

import csv
import io
import itertools
import json
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from gtdebug_backend.api.errors import BadRequest, StoreError
from gtdebug_backend.guard.core import DEFAULTS as GUARD
from gtdebug_backend.label_review import core
from gtdebug_backend.label_review.export import COLUMNS
from gtdebug_backend.label_review.sources import NotCalculated
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view import metrics_missing as MISSING
from gtdebug_backend.sensor_state_view import metrics_run
from gtdebug_backend.sensor_state_view.metrics_missing import choose
from gtdebug_backend.settings import registry as REG
from test_label_review import Review, hashes, post, table
from test_sensor_state_metrics import Env

SLOW = '''
import os, sys, time
with open(os.environ["MISSING_LOG"], "a") as f: f.write("|".join(sys.argv[1:]) + "\\n")
while os.path.exists(os.environ["MISSING_WAIT"]): time.sleep(0.05)
sys.stdout.write(open(os.environ["MISSING_ANSWER"], encoding="utf-8").read())
'''
T0, STEP = 1_700_000_000_000_000_000, 500_000_000
WHO = {"source": "missing_labels", "client": "c1"}
LIST = {**WHO, "rule": "several_models", "label_kind": "manual", "order": "random"}


def chain(rec: int, *, x: float = 30.0, y: float = 5.0, first: int = 2, n: int = 4, cls: str = "PassengerCar") -> dict[str, Any]:
    """One suspicion as the module gives it: a parked car we come 1 m nearer per frame."""
    points = [[T0 + f * STEP, x - f, y] for f in range(first, first + n)]
    return {"recording_key": f"rec{rec}", "class": cls, "frame_index": first + n - 1, "frame_time_ns": points[-1][0], "x_m": points[-1][1], "y_m": y, "z_m": 0.8, "length_m": 4.5, "width_m": 1.9,
            "height_m": 1.6, "yaw_deg": 1.0, "distance_m": 27.0, "frames": n, "first_frame_index": first, "last_frame_index": first + n - 1, "seen_by": ["m0", "m1"], "points": points,
            "boxes": [[m, f, x - f, y, 0.8, 4.5, 1.9, 1.6, 1.0, 0.7] for f in range(first, first + n) for m in ("m0", "m1")]}


def made_up(chains: list[dict[str, Any]], *, largest: int = 5, names: tuple[str, ...] = ("A", "B"), version: str = "v1") -> dict[str, Any]:
    return {"schema_version": "1", "kind": "missing_labels", "dataset_version": version, "usage": "test", "label_stream": "labels", "rules_sha256": "cd" * 32, "rule": "several_models",
            "models": [{"id": f"m{i}", "name": n, "match_set_id": f"s{i}", "score_limit": 0.3, "score_limit_by_class": {}, "evaluation_range_known": i == 0, "frames": 9} for i, n in enumerate(names)],
            "searched": {"evaluation_range": None, "text": "100 m", "at_most_m": 100.0},
            "box_columns": ["model", "frame_index", "x_m", "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg", "score"],
            "kinds": [{"label_kind": "manual", "recordings": 50, "recordings_checked": 45, "frames_checked": 900, "frames_without_pose": 0, "fired": len(chains), "fired_recordings": len({c["recording_key"] for c in chains}),
                       "continues_label": 7, "largest_sequence_share": 0.1, "suspicions": chains, "largest": chains[:largest]}], "settings": {}}


class Missing(Review):
    def __init__(self, tmp: Path, monkeypatch, **values: str) -> None:
        super().__init__(tmp, monkeypatch, **values)
        script, self.wait_file, self.asked_file, self.out = tmp / "ml.py", tmp / "wait", tmp / "asked.txt", tmp / "missing.json"
        script.write_text(SLOW, encoding="utf-8")
        for name, path in (("LOG", self.asked_file), ("WAIT", self.wait_file), ("ANSWER", self.out)):
            monkeypatch.setenv(f"MISSING_{name}", str(path))
        monkeypatch.setattr(CLI, "MISSING_LABELS", (str(script),))
        self.nights = 0
        for old in (self.store / "catalog").iterdir():
            old.unlink()
        (self.store / "catalog" / "000.json").write_text(json.dumps({"kind": "dataset", "id": "v1", "manifest": "datasets/v1/manifest.json"}))
        (self.store / "datasets" / "v1").mkdir(parents=True)
        (self.store / "datasets" / "v1" / "manifest.json").write_text("{}")
        self.say_missing(made_up([chain(i) for i in range(40)]))

    def say_missing(self, doc: dict[str, Any]) -> None:
        self.out.write_text(json.dumps(doc), encoding="utf-8")

    def night(self, config: str | None, name: str = "", **match: Any) -> str:
        """A run with its match set; the newest comes last."""
        self.nights += 1
        run, ms = f"r{self.nights:03}", f"s{self.nights:03}"
        docs = {("runs", run): {"run_name": name or f"{config} {self.nights}", "config_name": config},
                ("matches", ms): {"run_id": run, "dataset_version": "v1", "ignore_areas": "out", "rules": {"strict": {"distance_m": 2.0, "same_class": True}}, **match}}
        for i, ((folder, ident), doc) in enumerate(docs.items()):
            (self.store / folder / ident).mkdir(parents=True)
            (self.store / folder / ident / "manifest.json").write_text(json.dumps(doc))
            (self.store / "catalog" / f"{self.nights:03}{i}.json").write_text(json.dumps({"kind": ("run", "match")[i], "id": ident, "run_id": run, "manifest": f"{folder}/{ident}/manifest.json"}))
        return ms

    def asked(self) -> list[str]:
        return self.asked_file.read_text().splitlines() if self.asked_file.exists() else []

    def until(self, state: str) -> dict[str, Any]:
        end = time.monotonic() + 30
        while (got := post(self.app, "summary", WHO))["state"] != state:
            assert time.monotonic() < end, got
            time.sleep(0.05)
        return got

    def search(self) -> dict[str, Any]:
        post(self.app, "start", WHO)
        return self.until("ready")

    def queue(self, **more: Any) -> dict[str, Any]:
        return post(self.app, "queue", {**LIST, **more})

    def judge(self, case_id: str, verdict: str = "label_wrong", **more: Any) -> dict[str, Any]:
        return post(self.app, "judge", {**LIST, "case_id": case_id, "verdict": verdict, **more})


@pytest.fixture()
def make(tmp_path, monkeypatch):
    made: list[Missing] = []

    def one(**values: str) -> Missing:
        made.append(Missing(tmp_path, monkeypatch, **values))
        return made[-1]
    yield one
    for e in made:
        e.wait_file.unlink(missing_ok=True)
        post(e.app, "cancel", WHO)
        REG.set_registry(e.prev)


@pytest.fixture()
def two(make: Callable[..., Missing]) -> Missing:
    e = make()
    e.night("A")
    e.night("B")
    return e


# ------------------------------------------------------------------------------------------------ which models


def test_the_newest_night_of_every_config_is_asked_and_two_nights_of_one_are_one_model(make):
    e = make()
    e.night("A", "A old")
    e.night("A", "A new")
    got = post(e.app, "summary", WHO)
    assert (got["state"], got["models"], got["rules"]) == ("needs_two_models", [{"name": "A new", "config": "A"}], [])
    assert post(e.app, "start", WHO)["state"] == "needs_two_models" and not e.asked()
    e.night("B", dataset_version="v0")
    e.night("C", ignore_areas=None)
    e.night("D", rules={"wide": {"distance_m": 4.0, "same_class": True}})
    e.night("A", "A newest, old facts", dataset_version="v0")
    got = post(e.app, "summary", WHO)
    assert got["state"] == "needs_two_models" and {(m["run_id"], m["reason"]) for m in got["match_again"]} == {("r003", "older_scene_facts"), ("r004", "ignore_areas"), ("r005", "distance")}
    for c in "EFGHI":
        e.night(c)
    assert [m.config for m in choose(e.store).models] == ["I", "H", "G", "F", "E"]          # at most five, the newest


def test_the_set_of_models_has_one_name_whatever_the_night(two):
    before = choose(two.store)
    two.night("A")
    after = choose(two.store)
    assert before.digest == after.digest and before.models != after.models
    two.night("C")
    assert choose(two.store).digest != before.digest


def test_a_run_that_names_no_config_is_not_asked_and_listed(two):
    """One model with two limits has two run families: it would agree with itself."""
    two.night(None, "night 12")
    two.night("  ", "night 12, other limit")
    got = post(two.app, "summary", WHO)
    assert [m["config"] for m in got["models"]] == ["B", "A"] and got["match_again"] == []
    assert got["not_chosen"] == [{"run_id": "r004", "name": "night 12, other limit", "reason": "no_config_name"}, {"run_id": "r003", "name": "night 12", "reason": "no_config_name"}]


# ------------------------------------------------------------------------------------------------ only on request


def test_nothing_but_start_calculates(two):
    got = post(two.app, "summary", WHO)
    assert got["state"] == "not_calculated" and [m["config"] for m in got["models"]] == ["B", "A"]
    with pytest.raises(NotCalculated) as e:
        two.queue()
    assert (e.value.status, e.value.code, e.value.details["state"]) == (409, "not_calculated", "not_calculated")
    with pytest.raises(StoreError):
        two.judge("0" * 32)
    table(two.app, "test")
    assert not two.asked()
    two.wait_file.write_text("")
    got = post(two.app, "start", WHO)
    assert got["state"] == "calculating" and got["limit_s"] == 900
    assert post(two.app, "start", WHO)["state"] == "calculating" and post(two.app, "summary", WHO)["seconds"] >= 0
    with pytest.raises(NotCalculated) as e:
        two.queue()
    assert e.value.details["state"] == "calculating"
    two.wait_file.unlink()
    got = two.until("ready")
    assert len(two.asked()) == 1 and two.asked()[0].endswith("--model=s002=B 2|--model=s001=A 1|--json")
    assert got["about"]["models"] == ["A", "B"] and got["about"]["range_unknown"] == ["B"] and got["about"]["kinds"][0]["continues_label"] == 7
    assert [(r["rule"], r["summary"]["of"]) for r in got["rules"]] == [("several_models", 40)]
    assert post(two.app, "start", WHO)["state"] == "ready" and len(two.asked()) == 1
    two.change_store()                                                # something else came into the store: the answer took minutes and still holds
    assert post(two.app, "summary", WHO)["state"] == "ready"


def test_a_search_can_be_cancelled_and_a_failed_one_says_why(two):
    two.wait_file.write_text("")
    post(two.app, "start", WHO)
    end = time.monotonic() + 30
    while not two.asked() and time.monotonic() < end:
        time.sleep(0.05)
    post(two.app, "cancel", WHO)
    two.until("not_calculated")
    two.wait_file.unlink()
    two.out.write_text("no json")
    post(two.app, "start", WHO)
    assert two.until("failed")["message"]
    two.say_missing(made_up([chain(1)]))
    assert two.search()["rules"][0]["summary"]["of"] == 1             # started again after a failure


def test_a_cancel_before_the_search_reached_the_runner_is_not_lost(two, monkeypatch):
    here, go_on, command = threading.Event(), threading.Event(), CLI.command

    def slow(*args: Any) -> list[str]:
        here.set()
        assert go_on.wait(30)
        return command(*args)
    monkeypatch.setattr(CLI, "command", slow)
    assert post(two.app, "start", WHO)["state"] == "calculating" and here.wait(30)
    post(two.app, "cancel", WHO)
    go_on.set()
    two.until("not_calculated")
    assert not two.asked()
    assert two.search()["state"] == "ready"                           # the next start is not cancelled


def test_a_search_that_cannot_start_says_so(two, monkeypatch):
    class NoThread:
        def __init__(self, **_: Any) -> None: ...

        def start(self) -> None:
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(MISSING, "threading", types.SimpleNamespace(Thread=NoThread, Lock=threading.Lock))
    got = post(two.app, "start", WHO)
    assert got["state"] == "failed" and "can't start new thread" in got["message"]
    monkeypatch.setattr(MISSING, "threading", threading)
    assert two.search()["state"] == "ready"


def test_who_asks_during_the_search_is_told_about_it(two):
    """At once: a page that waited would look like a hang to the guard of the server."""
    two.wait_file.write_text("")
    post(two.app, "start", WHO)
    end = time.monotonic() + 30
    while not two.asked() and time.monotonic() < end:
        time.sleep(0.05)
    asked = time.monotonic()
    with pytest.raises(metrics_run.Busy, match=r"search for missing labels is running.*GT quality") as e:
        two.ask("summary")
    assert e.value.code == "busy" and time.monotonic() - asked < 5


def test_the_others_still_wait_for_a_short_calculation_and_the_search_waits_longer(two, monkeypatch):
    runner, script = metrics_run.Runner(), [sys.executable, "-c", "import time; time.sleep(1.5); print('{}')"]
    assert GUARD["classes"]["interactive"]["deadline_s"] > metrics_run.WAIT_S
    got: list[Any] = []

    def work(**more: Any) -> None:
        try:
            got.append(runner.run(str(more), script, 30, read=lambda *_: "done", **more))
        except metrics_run.Busy:
            got.append("busy")

    def second(**more: Any) -> Any:
        got.clear()
        threads = [threading.Thread(target=work), threading.Thread(target=work, kwargs=more)]
        for t in threads:
            t.start()
            time.sleep(0.4)
        for t in threads:
            t.join(30)
        return sorted(got)
    assert second(busy="x") == ["done", "done"]
    monkeypatch.setattr(metrics_run, "WAIT_S", 0.2)
    assert second(busy="x") == ["busy", "done"] and second(wait_s=20.0) == ["done", "done"]


def test_the_answer_is_kept_for_the_models_that_were_asked(two, monkeypatch):
    """A match set that comes in between two looks at the store."""
    n = itertools.count()
    monkeypatch.setattr(MISSING, "set_stamp", lambda root: next(n))          # every look sees a changed store
    monkeypatch.setattr(MISSING, "choose", lambda root: MISSING.Choice("v1", tuple(MISSING.Model(c, c, f"{c}{i}") for i in [next(n)] for c in "AB"), ()))
    search = MISSING.MissingLabels(lambda: two.store, metrics_run.Runner(), metrics_run.AnswerCache())
    kept: list[tuple] = []
    monkeypatch.setattr(search._answers, "put", lambda key, answer: kept.append(key))
    search.start()
    end = time.monotonic() + 30
    while not kept and time.monotonic() < end:
        time.sleep(0.05)
    (asked,) = two.asked()
    assert [f"--model={m}={m[0]}" for m in kept[0][4:]] == [a for a in asked.split("|") if a.startswith("--model")]


def test_the_time_limit_is_its_own_and_is_named(make, monkeypatch):
    e = make(missing_labels_timeout_s="30", metrics_timeout_s="60")
    e.night("A")
    e.night("B")
    assert MISSING.value(MISSING.LIMIT) == 30
    monkeypatch.setattr(MISSING, "value", lambda key: 0.5)
    e.wait_file.write_text("")
    post(e.app, "start", WHO)
    assert "sensor_state.missing_labels_timeout_s" in e.until("failed")["message"]


def test_the_other_source_has_nothing_to_start(two):
    with pytest.raises(BadRequest):
        post(two.app, "start", {"source": "gt_quality", "client": "c1"})
    assert set(post(two.app, "summary", {"source": "gt_quality", "client": "c1"})) == {"source", "rules", "file", "damaged_lines"}


# ------------------------------------------------------------------------------------------------ cases and answers


def test_a_case_has_boxes_and_no_label_and_no_time_a_browser_would_round(two):
    two.search()
    q = two.queue()
    c = q["cases"][0]
    assert c["boxes"][0] == ["A", 2, 28.0, 5.0, 0.8, 4.5, 1.9, 1.6, 1.0, 0.7] and q["about"]["box_columns"][0] == "model"
    assert (c["value"], c["frame_index"], c["object_key"], c["seen_by"], c["first_frame_index"]) == (4, 5, "", ["A", "B"], 2) and "points" not in c and str(T0)[:6] not in json.dumps(q["cases"])


def test_another_night_keeps_the_thirty_cases_and_their_answers(two):
    """The boxes lie 0.3 m beside, every chain starts a frame earlier or later and some have another class."""
    two.search()
    verdicts = ["label_wrong"] * 18 + ["label_fine"] * 8 + ["unsure"] * 4
    first = [c["case_id"] for c in two.queue()["cases"]][:30]
    got: dict[str, Any] = {}
    for case_id, v in zip(first, verdicts, strict=True):
        got = two.judge(case_id, v)
    assert got["summary"]["range"]["wrong"] == 18 and got["summary"]["other_models"] == 0
    two.night("B")
    assert post(two.app, "summary", WHO)["state"] == "not_calculated"
    two.say_missing(made_up([chain(i, x=30.3, first=1 + 2 * (i % 2), cls="LargeVehicle" if i % 5 == 0 else "PassengerCar") for i in range(40)]))
    two.search()
    q = two.queue()
    assert [c["case_id"] for c in q["cases"]][:30] == first and q["summary"]["range"] == got["summary"]["range"]
    assert len({c["case_id"] for c in q["cases"]}) == 40
    assert two.judge(first[0], "label_fine")["summary"]["range"]["wrong"] == 17


def test_answers_about_other_models_are_counted_but_give_no_share(two):
    two.search()
    for c in two.queue()["cases"][:30]:
        two.judge(c["case_id"])
    two.night("C")
    two.say_missing(made_up([chain(i) for i in range(40)], names=("C", "B", "A")))
    two.search()
    q = two.queue()
    s = q["summary"]
    assert (s["judged"], s["range"], s["other_models"], s["next_case_id"]) == (0, None, 30, q["cases"][0]["case_id"])
    assert q["answers"][q["cases"][0]["case_id"]]["state"] == "other_models"
    assert two.judge(q["cases"][0]["case_id"])["summary"]["judged"] == 1


def test_objects_beside_each_other_never_swap_their_answers(two):
    """Two cars 2.5 m apart, judged; the next night both lie 1.3 m further left, so that each answer could mean either."""
    two.say_missing(made_up([chain(0, y=5.0), chain(0, y=7.5), chain(1)]))
    two.search()
    cases = {c["recording_key"]: c for c in two.queue()["cases"]}
    assert len(cases) == 2                                            # one per sequence
    both = two.queue(order="largest")["cases"]
    for c, v in zip(both, ("label_wrong", "label_fine", "label_wrong"), strict=True):
        two.judge(c["case_id"], v, order="largest")
    two.night("A")
    two.say_missing(made_up([chain(0, y=6.3), chain(0, y=8.8), chain(1)]))
    two.search()
    q = two.queue()
    assert q["unclear"] == 2 and [c["recording_key"] for c in q["cases"]] == ["rec1"] and list(q["answers"]) == [both[2]["case_id"]]
    assert len(two.queue(order="largest")["cases"]) == 1


def test_the_case_that_was_drawn_stays_the_one_of_its_sequence(two):
    two.search()
    many = [chain(0, y=y) for y in (-20.0, -10.0, 0.0, 10.0, 20.0)]
    two.night("A")
    two.say_missing(made_up(many))
    two.search()
    (c,) = two.queue()["cases"]
    two.judge(c["case_id"])
    for shift in (0.2, 0.4, 0.6):
        two.night("A")
        two.say_missing(made_up([chain(0, y=y + shift) for y in (-20.0, -10.0, 0.0, 10.0, 20.0)]))
        two.search()
        assert [x["case_id"] for x in two.queue()["cases"]] == [c["case_id"]]


def test_another_night_shows_the_same_chain_of_every_sequence(two):
    """Two chains per sequence, nothing judged yet; the next night all lie 0.3 m beside."""
    def night(dx: float, dy: float) -> list[tuple[str, int]]:
        two.night("A")
        two.say_missing(made_up([c for i in range(40) for c in (chain(i, x=33.1 + dx, y=4.2 + dy), chain(i, x=34.2 - dx, y=-14.1 + dy, first=2 + i % 2))]))
        two.search()
        return [(c["recording_key"], round(c["y_m"] / 5)) for c in two.queue()["cases"]]
    first = night(0.0, 0.0)
    assert len(first) == 40 and night(0.3, 0.0) == first and night(0.0, 0.3) == first and night(-0.3, -0.3) == first


@pytest.mark.parametrize("source", ["missing_labels", "gt_quality"])
def test_a_drawn_case_judged_again_in_another_order_stays_in_the_share(two, source):
    if source == "missing_labels":
        two.say_missing(made_up([chain(i, y=y) for i in range(12) for y in (5.0, -15.0)], largest=24))
        two.search()
    ask = {**LIST, "source": source, **({"rule": "jump"} if source == "gt_quality" else {})}
    for c in post(two.app, "queue", ask)["cases"][:12]:
        post(two.app, "judge", {**ask, "case_id": c["case_id"], "verdict": "label_wrong"})
    before = post(two.app, "queue", ask)
    drawn = {c["case_id"] for c in before["cases"]}
    largest = post(two.app, "queue", {**ask, "order": "largest"})["cases"]
    for c in largest:
        post(two.app, "judge", {**ask, "order": "largest", "case_id": c["case_id"], "verdict": "label_fine"})
    lines = [json.loads(x) for x in two.file.read_text(encoding="utf-8").splitlines()][12:]
    assert {x["order"] for x in lines if x["case_id"] in drawn} == {"random"} and (source == "gt_quality" or {x["order"] for x in lines if x["case_id"] not in drawn} == {"largest"})
    two.app = types.SimpleNamespace(ext_state={})                     # a restart, and the same answer again
    if source == "missing_labels":
        two.search()
    after = post(two.app, "queue", ask)
    assert [c["case_id"] for c in after["cases"]] == [c["case_id"] for c in before["cases"]] and after["summary"]["judged"] == before["summary"]["judged"] == 12


def seen_at(frames: range | list[int], case_id: str, y: float = 5.0) -> core.Case:
    points = [[T0 + f * STEP, 30.0, y] for f in frames]
    return core.Case("missing_labels", "several_models", "manual", "test", "rec0", "labels", "", T0, 5, "", {"points": points, "unit": "frames", "value": len(points)}, known_as=case_id * 32, models="m")


def answered(*cases: core.Case, order: str = "random") -> dict[str, core.Answer]:
    return dict(core.read_answer(core.make_record(c, "label_wrong", "", order, id="x", at="2027-01-01T10:00:00Z", facts={"dataset_version": "v1", "rules_sha256": "0"})) for c in cases)


def test_two_pieces_of_one_object_do_not_make_its_answer_unclear():
    whole, one, two_ = seen_at(range(2, 14), "a"), seen_at(range(2, 5), "b"), seen_at(range(8, 14), "c")
    got = core.recognise([one, two_], answered(whole))
    assert not got.unclear and [c.case_id[0] for c in got.cases] == ["b", "a"]                            # the piece with most frames in common
    got = core.recognise([seen_at(range(2, 5), "a"), two_], answered(whole))
    assert [c.case_id[0] for c in got.cases] == ["a", "c"]                                                # never two cases with one id
    got = core.recognise([whole], {**answered(one), **answered(two_, order="largest")})
    assert not got.unclear and got.cases[0].case_id[0] == "b" and got.drawn == {"b" * 32}                 # the answer of the fair draw
    beside = core.recognise([seen_at(range(2, 14), "d", 5.9), seen_at(range(2, 14), "e", 4.1)], answered(whole))
    assert beside.unclear == {"d" * 32, "e" * 32}                                                         # at the same time: two objects


def test_damaged_points_recognise_nothing():
    c = core.Case("missing_labels", "several_models", "manual", "test", "rec0", "labels", "", T0, 5, "", {"points": [[T0, 1.0, 2.0]], "unit": "frames", "value": 3}, known_as="a" * 32, models="m")
    _, whole = core.read_answer(core.make_record(c, "label_wrong", "", "random", id="x", at="2027-01-01T10:00:00Z", facts={"dataset_version": "v1", "rules_sha256": "0"}))
    assert core.recognise([c], {"b" * 32: whole}).cases[0].case_id == "b" * 32
    for points in (None, "abc", [[T0, 1.0]], [[T0, None, 2.0]], [[T0, float("nan"), 2.0]], [], [True]):
        damaged = replace(whole, seen={"points": points})
        assert core.recognise([c], {"b" * 32: damaged}).cases[0].case_id == "a" * 32


# ------------------------------------------------------------------------------------------------ the table


def rows(e: Missing) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(table(e.app, "test").decode("utf-8-sig"))))


def test_the_table_names_the_models_and_never_starts_the_search(two):
    two.search()
    two.judge(two.queue()["cases"][0]["case_id"], note="a white van")
    (row,) = rows(two)
    assert (row["state"], row["models"], row["note"]) == ("as judged", "A; B", "a white van")
    two.night("B")
    (row,) = rows(two)
    assert row["state"] == "not checked now" and len(two.asked()) == 1
    two.night("C")
    two.say_missing(made_up([chain(i) for i in range(40)], names=("A", "B", "C")))
    two.search()
    assert rows(two)[0]["state"] == "as judged"
    two.night("C")
    two.say_missing(made_up([chain(99)]))
    two.search()
    assert rows(two)[0]["state"] == "not in the cases shown now"


def test_the_table_of_the_other_source_has_no_new_column(two):
    two.ask("judge", case_id=two.ask("queue")["cases"][0]["case_id"], verdict="label_wrong")
    assert tuple(rows(two)[0]) == COLUMNS


def test_the_real_module_searches_a_real_store_and_changes_nothing(tmp_path, monkeypatch):
    """Two models with many wrong boxes at random places: they are searched, and nothing lasts for three frames at both."""
    pytest.importorskip("duckdb")
    try:
        CLI.module_source()
    except CLI.ModuleMissing:
        pytest.skip("the module is not in this copy")
    place = tmp_path / "real"

    def module(*args: str) -> dict[str, Any]:
        done = subprocess.run(CLI.command(("-m", "sensor_state"), *args, "--json"), env=CLI.environment(), capture_output=True, text=True, encoding="utf-8", timeout=300, check=False)
        assert done.returncode == 0, done.stdout[-500:] + done.stderr[-500:]
        return json.loads(done.stdout)["result"]
    module("build", "--reader", "synthetic", "--data", "scale:2:8:6", f"--out={place}")
    for seed, config in enumerate(("A", "B")):
        run = module("add-run", f"--store={place}", "--reader", "synthetic", "--data", str(place), "--run-name", f"night = {config}", "--config-name", config, "--option", f"seed={seed}", "--option", "false_per_frame=3")
        module("match", f"--store={place}", "--run", run["run_id"])
    e = Env(tmp_path, monkeypatch, store_folder=str(place))
    monkeypatch.undo()
    try:
        before = hashes(place)
        assert post(e.app, "start", WHO)["state"] == "calculating"
        end = time.monotonic() + 120
        while (got := post(e.app, "summary", WHO))["state"] == "calculating" and time.monotonic() < end:
            time.sleep(0.2)
        assert got["state"] == "ready", got
        assert set(got["about"]["models"]) == {"night = A", "night = B"} and got["about"]["kinds"][0]["recordings_checked"] == 2 and got["about"]["kinds"][0]["frames_checked"] == 16
        assert hashes(place) == before
    finally:
        REG.set_registry(e.prev)
