"""The label review: which cases come next, when a share may be said and how wide it is, the file of the answers, the table for the label team, and the routes.
A small stand-in for the sensor_state module prints made-up cases; the last test asks the real module about a made-up store."""
from __future__ import annotations

import ast
import csv
import hashlib
import http.client
import io
import json
import subprocess
import sys
import threading
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import helpers
import pytest
from gtdebug_backend.api.errors import BadRequest, Forbidden, NotFound, StoreError
from gtdebug_backend.ext import ExtResponse
from gtdebug_backend.ext import label_review as ROUTES
from gtdebug_backend.label_review import core, export, store
from gtdebug_backend.label_review.sources import SOURCES, ListChanged
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.settings import registry as REG
from gtdebug_backend.settings import userfile
from test_sensor_state_metrics import Env

FAKE = '''
import os, sys
with open(os.environ["FAKE_LOG"], "a") as f: f.write("start\\n")
sys.stdout.write(open(os.environ["FAKE_ANSWER"], encoding="utf-8").read())
'''
FACTS = {"dataset_version": "v1", "rules_sha256": "00"}


def case(i: int, rule: str = "jump", **seen: Any) -> core.Case:
    return core.Case("gt_quality", rule, "manual", "test", f"rec{i}", "labels", str(i), 1000 + i, i, f"obj{i}",
                     {"class": "PassengerCar", "x_m": 30.0, "y_m": -3.0, "length_m": 4.5, "yaw_deg": 2.0, "value": 1.8, "unit": "m", **seen}, 30.1)


def found(draw: list[core.Case], largest: list[core.Case] | None = None) -> core.CaseList:
    return core.CaseList("jump", "manual", "test", "m", tuple(draw), tuple(largest or []), 100, len(draw), 0, 0.1)


def answer(c: core.Case, verdict: str, note: str = "", at: str = "2027-01-01T10:00:00Z") -> dict[str, core.Answer]:
    case_id, a = core.read_answer(core.make_record(c, verdict, note, "random", id="x", at=at, facts=FACTS))
    return {case_id: a}


def answers(cases: list[core.Case], verdicts: list[str]) -> dict[str, core.Answer]:
    return {k: v for c, verdict in zip(cases, verdicts, strict=False) for k, v in answer(c, verdict).items()}


DRAW = [case(i) for i in range(60)]
MIX = ["label_wrong"] * 18 + ["label_fine"] * 8 + ["unsure"] * 4


# ------------------------------------------------------------------------------------------------ core


def test_the_core_imports_the_standard_library_only():
    tree = ast.parse(Path(str(core.__file__)).read_text(encoding="utf-8"))
    roots = {n.module.split(".")[0] if isinstance(n, ast.ImportFrom) and n.module and not n.level else "." for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    roots |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert roots <= set(sys.stdlib_module_names)


def test_eighteen_wrong_eight_fine_four_unsure_is_42_to_86_percent():
    got = core.summarise(found(DRAW), answers(DRAW, MIX))
    assert got["range"] == {"judged": 30, "wrong": 18, "fine": 8, "unsure": 4, "low_percent": 42, "high_percent": 86} and got["no_range"] is None
    assert (got["block_end"], got["goal"], got["in_block"], got["next_case_id"]) == (True, 30, 30, DRAW[30].case_id)


@pytest.mark.parametrize(("size", "judged", "why", "in_block", "goal"), [
    (60, 0, "block_open", 0, 30), (60, 12, "block_open", 12, 30), (60, 29, "block_open", 29, 30), (4, 4, "too_few", 4, 4), (9, 9, "too_few", 9, 9), (0, 0, "no_cases", 0, 0), (11, 10, "block_open", 10, 11)])
def test_no_range_before_the_end_of_a_block(size, judged, why, in_block, goal):
    got = core.summarise(found(DRAW[:size]), answers(DRAW[:judged], ["label_wrong"] * judged))
    assert got["range"] is None and (got["no_range"], got["in_block"], got["goal"]) == (why, in_block, goal)
    assert "wrong" not in got                                         # no share to peek at before the end


def test_a_short_draw_ends_with_a_range_and_the_second_block_keeps_the_first_one():
    got = core.summarise(found(DRAW[:11]), answers(DRAW[:11], ["label_wrong"] * 11))
    assert got["block_end"] and got["next_case_id"] is None and (got["range"]["judged"], got["range"]["high_percent"]) == (11, 100)
    got = core.summarise(found(DRAW), answers(DRAW, [*MIX, *["label_fine"] * 10]))
    assert got["range"]["judged"] == 30 and got["range"]["low_percent"] == 42 and (got["goal"], got["in_block"], got["block_end"]) == (60, 40, False)
    assert core.summarise(found(DRAW), answers(DRAW, MIX * 2))["range"]["judged"] == 60


def test_new_cases_in_between_are_judged_first_and_told_from_skipped_ones():
    old = [c for i, c in enumerate(DRAW[:35]) if i not in (2, 9, 11, 20, 31)]
    got = core.summarise(found(DRAW), answers(old, MIX))
    assert (got["judged"], got["new_before"], got["skipped_before"]) == (30, 5, 0) and got["range"] is None
    assert got["next_case_id"] == DRAW[2].case_id and got["in_block"] == 26
    skipped = core.summarise(found(DRAW), {**answers(DRAW, MIX), **answer(DRAW[5], "skipped")})
    assert (skipped["new_before"], skipped["skipped_before"], skipped["range"], skipped["no_range"]) == (0, 1, None, "block_open")
    assert skipped["next_case_id"] == DRAW[5].case_id                 # nothing else is open in this block
    both = core.summarise(found(DRAW), {**answers(DRAW[:10], MIX), **answer(DRAW[3], "skipped")})
    assert both["next_case_id"] == DRAW[10].case_id                   # a skipped case comes back at the end of the block


def test_an_answer_that_was_taken_back_opens_the_case():
    got = core.summarise(found(DRAW), {**answers(DRAW[:3], MIX), **answer(DRAW[1], "withdrawn")})
    assert got["judged"] == 2 and got["next_case_id"] == DRAW[1].case_id


def test_largest_first_never_gives_a_share():
    got = core.summarise(found(DRAW, DRAW[:20]), answers(DRAW[:20], ["label_wrong"] * 14 + ["label_fine"] * 6), "largest")
    assert got["range"] is None and got["no_range"] == "largest_first" and got["found_wrong"] == 14 and got["block_end"]
    others = [case(i) for i in range(100, 130)]
    got = core.summarise(found(DRAW, others), answers(others, ["label_wrong"] * 30))
    assert (got["judged"], got["range"], got["found_wrong"]) == (0, None, 30)      # what is not in the draw never counts there


@pytest.mark.parametrize(("unit", "now", "changed"), [
    ("m", {}, False), ("m", {"x_m": 30.05}, False), ("m", {"x_m": 30.06}, True), ("m", {"length_m": 4.6}, True), ("m", {"yaw_deg": 3.0}, False), ("m", {"yaw_deg": 3.1}, True),
    ("m", {"class": "LargeVehicle"}, True), ("m", {"value": 1.9}, True), ("deg", {"value": 2.8}, False), ("deg", {"value": 2.9}, True), ("frames", {"value": 1.81}, True),
    ("", {"value": None}, True)])
def test_when_a_label_counts_as_changed(unit, now, changed):
    before = case(1, unit=unit)
    after = case(1, unit=unit, **now)
    assert core.state_of(after, answer(before, "label_wrong")[before.case_id]) == ("changed" if changed else "counts")


def test_a_heading_over_the_end_of_the_circle_is_no_change_and_a_changed_label_is_judged_again():
    assert not core.label_changed(case(1, yaw_deg=-179.8).seen, case(1, yaw_deg=179.9).seen)
    got = core.summarise(found([case(0, x_m=31.0), *DRAW[1:]]), answers(DRAW, MIX))
    assert got["changed_before"] == 1 and got["judged"] == 29 and got["next_case_id"] == DRAW[0].case_id and got["found_wrong"] == 17


def test_the_id_of_a_case_holds_over_dataset_versions_and_differs_between_cases():
    a = case(1)
    moved = replace(a, object_key="other", frame_index=99, usage="train")
    assert moved.case_id == a.case_id and len(a.case_id) == 32
    assert len({a.case_id, case(2).case_id, case(1, rule="hole").case_id, replace(a, label_stream="other").case_id}) == 4


# ------------------------------------------------------------------------------------------------ the file


def line(i: int, verdict: str = "label_wrong", **more: Any) -> dict[str, Any]:
    return {**core.make_record(case(i), verdict, "", "random", id=f"id{i}", at="2027-01-01T10:00:00Z", facts=FACTS), **more}


@pytest.fixture()
def book(tmp_path) -> store.Judgements:
    return store.Judgements(tmp_path / "label_review" / "judgements.jsonl")


def test_the_last_answer_counts_and_every_line_stays(book):
    assert book.read().answers == {} and not book.path.exists()
    for verdict in ("label_wrong", "label_fine", "withdrawn", "unsure"):
        last = book.append(line(1, verdict))
    assert last == book.read() and last.answers[case(1).case_id].verdict == "unsure" and len(book.path.read_bytes().splitlines()) == 4


def test_a_cut_off_last_line_is_ended_skipped_and_named(book):
    book.append(line(1))
    with open(book.path, "ab") as f:
        f.write(json.dumps(line(2)).encode()[:50])
    before = book.path.read_bytes()
    assert book.read().damaged_lines == (2,)
    got = book.append(line(3))
    assert got == book.read() and got.damaged_lines == (2,) and set(got.answers) == {case(1).case_id, case(3).case_id}
    assert book.path.read_bytes().startswith(before + b"\n{")


@pytest.mark.parametrize("bad", [b"[]", b"5", b"\xff\xfe", b'{"schema":"other/1"}', json.dumps(line(5, "maybe")).encode(), json.dumps(line(5, seen=None)).encode(),
                                 json.dumps(line(5, seen={"x_m": "far"})).encode(), json.dumps({**line(5), "verdict": ["label_wrong"]}).encode(), b"[" * 100_000])
def test_a_line_that_is_no_answer_hides_only_itself(book, bad):
    book.append(line(1))
    with open(book.path, "ab") as f:
        f.write(bad + b"\n")
    got = book.append(line(2))
    assert got.damaged_lines == (2,) and len(got.answers) == 2


def test_a_file_of_a_newer_workbench_is_refused_and_left_alone(book):
    book.append(line(1))
    with open(book.path, "ab") as f:
        f.write(json.dumps({"schema": "label_judgement/2", "anything": 1}).encode() + b"\n")
    before = book.path.read_bytes()
    for call in (book.read, lambda: book.append(line(2))):
        with pytest.raises(store.StoreProblem, match="newer workbench"):
            call()
    assert book.path.read_bytes() == before


def test_two_threads_write_whole_lines(book):
    def work(k: int) -> None:
        for i in range(40):
            store.Judgements(book.path).append(line(100 * k + i))
    threads = [threading.Thread(target=work, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    got = book.read()
    assert len(got.answers) == 80 and got.damaged_lines == () and len(book.path.read_bytes().splitlines()) == 80


def test_a_file_that_cannot_be_written_says_so(tmp_path):
    (tmp_path / "label_review").write_text("a file where the folder should be")
    with pytest.raises(store.StoreProblem, match="press Try again"):
        store.Judgements(store.path_beside(str(tmp_path / "settings.toml"))).append(line(1))


# ------------------------------------------------------------------------------------------------ the table for the label team


def test_the_table_has_the_wrong_labels_of_one_usage_and_no_formulas():
    kept: dict[str, core.Answer] = {}
    for i, (verdict, note, usage) in enumerate([("label_wrong", "=1+1", "test"), ("label_fine", "", "test"), ("label_wrong", "far, off", "test"), ("label_wrong", "", "train"), ("label_wrong", "", "test")]):
        case_id, a = core.read_answer(line(i, verdict, note=note, usage=usage, at=f"2027-01-01T10:00:0{9 - i}Z", label_kind=None))
        kept[case_id] = a
    raw = export.label_errors_csv(kept, "test", [case(0), case(2, x_m=40.0)], {("gt_quality", "jump"): "beside its path"})
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert tuple(rows[0]) == export.COLUMNS
    assert [(r["recording_key"], r["note"], r["state"]) for r in rows] == [("rec4", "", export.NOT_LISTED), ("rec2", "far, off", "changed since"), ("rec0", "'=1+1", "as judged")]
    assert (rows[0]["y_m"], rows[0]["distance_m"], rows[0]["what"], rows[0]["unit"], rows[0]["reviewer"]) == ("-3.0", "30.1", "beside its path", "m", "A")
    assert len(export.label_errors_csv(kept, "train", [], {}).splitlines()) == 2


# ------------------------------------------------------------------------------------------------ the routes


def made_up(n: int = 40, *, usage: str = "test", kind: str | None = "manual", x: float = 30.0) -> dict[str, Any]:
    """An answer of ``gt-quality`` with ``n`` sequences that have a jump."""
    def row(i: int, **more: Any) -> dict[str, Any]:
        return {"recording_key": f"rec{i}", "frame_index": i, "value": 1.8, "note": "", "track": f"k{i}", "class": "PassengerCar", "distance_m": 30.1, "x_m": x, "y_m": -3.0, "object_key": f"obj{i}",
                "track_id": str(i), "frame_time_ns": 1_700_000_000_000_000_000 + i, "clear_identity": True, "length_m": 4.5, "yaw_deg": 2.0, **more}
    jump = {"rule": "jump", "of": "labels", "unit": "m", "fired": 3 * n, "cases": [row(i) for i in range(5)] + [row(900, clear_identity=False)], "draw": [row(i) for i in range(n)], "draw_recordings": n,
            "unclear_identity": 2, "largest_sequence_share": 0.25}
    return {"schema_version": "1", "kind": "gt_quality", "dataset_version": "v1", "usage": usage, "label_stream": "labels", "rules_sha256": "ab" * 32,
            "kinds": [{"label_kind": kind, "rules": [jump, {"rule": "frame_gap", "of": "frames", "unit": "s", "fired": 1, "cases": []}]}]}


def post(app: Any, route: str, doc: dict[str, Any]) -> dict[str, Any]:
    got = ROUTES.handle(app, "POST", [route], {}, json.dumps(doc).encode())
    assert isinstance(got, dict)
    return json.loads(json.dumps(got))


def table(app: Any, usage: str) -> bytes:
    got = ROUTES.handle(app, "GET", ["export"], {"usage": usage}, None)
    assert isinstance(got, ExtResponse)
    return got.body


class Review(Env):
    def __init__(self, tmp: Path, monkeypatch, **values: str) -> None:
        super().__init__(tmp, monkeypatch, **values)
        script, self.made = tmp / "gt.py", tmp / "answer.json"
        script.write_text(FAKE, encoding="utf-8")
        self.say(made_up())
        monkeypatch.setenv("FAKE_ANSWER", str(self.made))
        monkeypatch.setattr(CLI, "GT_QUALITY", (str(script),))
        self.file = tmp / "label_review" / "judgements.jsonl"

    def say(self, doc: dict[str, Any]) -> None:
        self.made.write_text(json.dumps(doc), encoding="utf-8")

    def change_store(self) -> None:
        (self.store / "catalog" / "new.json").write_text("{}")

    def ask(self, route: str, **doc: Any) -> dict[str, Any]:
        base = {"source": "gt_quality", "client": "c1"} if route == "summary" else {"source": "gt_quality", "rule": "jump", "label_kind": "manual", "order": "random", "client": "c1"}
        return post(self.app, route, {**base, **doc})


@pytest.fixture()
def review(tmp_path, monkeypatch):
    e = Review(tmp_path, monkeypatch)
    yield e
    REG.set_registry(e.prev)


def test_from_the_queue_to_the_range_and_back_after_a_restart(review):
    q = review.ask("queue")
    assert [c["position"] for c in q["cases"]] == list(range(1, 41)) and q["answers"] == {} and q["usage"] == "test" and q["unclear"] == 2 and q["sequences"] == 40
    assert q["summary"]["next_case_id"] == q["cases"][0]["case_id"] and q["file"] == str(review.file)
    step: dict[str, Any] = {}
    for verdict in MIX:
        step = review.ask("judge", case_id=step.get("summary", q["summary"])["next_case_id"], verdict=verdict)
    assert step["summary"]["range"]["low_percent"] == 42 and step["summary"]["range"]["high_percent"] == 86 and step["summary"]["block_end"]
    assert review.starts() == 1                                       # no answer waited for a calculation
    review.app = types.SimpleNamespace(ext_state={})                  # a restart
    again = review.ask("queue")
    assert len(again["answers"]) == 30 and again["summary"] == step["summary"]
    rules = review.ask("summary")["rules"]
    assert [(r["rule"], r["summary"]["range"]["judged"]) for r in rules] == [("jump", 30)]


def test_note_skip_undo_and_change_of_mind(review):
    first = review.ask("queue")["cases"][0]["case_id"]
    got = review.ask("judge", case_id=first, verdict="label_wrong", note="  half a\nmetre left ")
    assert got["answer"] | {"at": ""} == {"verdict": "label_wrong", "note": "half a metre left", "at": "", "state": "counts"}
    assert review.ask("judge", case_id=first, verdict="withdrawn")["answer"] is None and review.ask("queue")["answers"] == {}
    got = review.ask("judge", case_id=first, verdict="skipped")
    assert got["answer"]["state"] == "skipped" and got["summary"]["next_case_id"] != first
    assert review.ask("judge", case_id=first, verdict="label_fine")["summary"]["judged"] == 1
    assert len(review.file.read_bytes().splitlines()) == 4


def test_largest_first_leaves_out_unclear_labels_and_has_no_share(review):
    q = review.ask("queue", order="largest")
    assert len(q["cases"]) == 5
    got = [review.ask("judge", order="largest", case_id=c["case_id"], verdict="label_wrong") for c in q["cases"]][-1]
    assert got["summary"]["range"] is None and got["summary"]["found_wrong"] == 5 and got["summary"]["next_case_id"] is None
    assert json.loads(review.file.read_bytes().splitlines()[0])["order"] == "largest"


def test_an_answer_to_a_list_that_is_gone_is_refused_and_nothing_is_calculated_or_stored(review):
    with pytest.raises(ListChanged):
        review.ask("judge", case_id=case(1).case_id, verdict="unsure")         # never opened
    first = review.ask("queue")["cases"][0]["case_id"]
    with pytest.raises(ListChanged) as e:
        review.ask("judge", case_id="0" * 32, verdict="unsure")
    assert (e.value.status, e.value.code) == (409, "list_changed")
    review.change_store()
    with pytest.raises(ListChanged, match="Open it again"):
        review.ask("judge", case_id=first, verdict="unsure")
    assert review.starts() == 1 and not review.file.exists()
    review.ask("queue")
    assert review.ask("judge", case_id=first, verdict="unsure")["summary"]["judged"] == 1 and review.starts() == 2


def test_a_corrected_label_asks_again(review):
    first = review.ask("queue")["cases"][0]["case_id"]
    review.ask("judge", case_id=first, verdict="label_wrong")
    review.say(made_up(x=31.0))
    review.change_store()
    q = review.ask("queue")
    assert q["answers"][first]["state"] == "changed" and q["summary"]["judged"] == 0 and q["summary"]["next_case_id"] == first


def test_the_server_says_what_is_training_data_and_exports_are_kept_apart(review):
    review.say(made_up(usage="train"))
    first = review.ask("queue")["cases"][0]["case_id"]
    with pytest.raises(BadRequest, match="usage"):
        review.ask("judge", case_id=first, verdict="label_wrong", usage="test")
    review.ask("judge", case_id=first, verdict="label_wrong")
    lines = {u: table(review.app, u).splitlines() for u in ("train", "test")}
    assert (len(lines["train"]), len(lines["test"])) == (2, 1) and b"as judged" in lines["train"][1]
    with pytest.raises(BadRequest):
        ROUTES.handle(review.app, "GET", ["export"], {"usage": "all"}, None)


def test_labels_of_unknown_kind_and_a_kind_that_is_not_there(review):
    review.say(made_up(kind=None))
    assert review.ask("queue", label_kind=None)["label_kind"] is None
    with pytest.raises(ListChanged, match="no manual labels"):
        review.ask("queue")


@pytest.mark.parametrize("doc", [{"source": "other"}, {"rule": "frame_gap"}, {"rule": ["jump"]}, {"order": "worst"}, {"label_kind": 5}, {"client": "a b"}, {"client": None}, {"path": "C:/x"}])
def test_a_request_that_makes_no_sense_is_refused(review, doc):
    with pytest.raises(BadRequest):
        review.ask("queue", **doc)
    review.ask("queue")
    with pytest.raises(BadRequest):
        review.ask("judge", **{"case_id": "0", "verdict": "unsure", **doc})
    assert not review.file.exists()


@pytest.mark.parametrize("doc", [{"verdict": "label_right"}, {"verdict": None}, {"note": "x" * 501}, {"note": 5}])
def test_an_answer_that_makes_no_sense_is_refused(review, doc):
    first = review.ask("queue")["cases"][0]["case_id"]
    with pytest.raises(BadRequest):
        review.ask("judge", **{"case_id": first, "verdict": "unsure", **doc})
    assert not review.file.exists()


def test_an_older_module_is_named_with_the_fix(review):
    old = made_up()
    del old["usage"]
    review.say(old)
    with pytest.raises(StoreError, match="Update modules/sensor_state"):
        review.ask("queue")


def test_off_with_the_sensor_state_and_unknown_routes(tmp_path, monkeypatch):
    e = Review(tmp_path, monkeypatch, enabled="0")
    try:
        with pytest.raises(NotFound, match="switched off"):
            e.ask("queue")
    finally:
        REG.set_registry(e.prev)
    e = types.SimpleNamespace(ext_state={})
    with pytest.raises(NotFound):
        ROUTES.handle(e, "GET", ["queue"], {}, None)


def test_the_file_is_beside_the_settings_file_in_use_and_never_the_users(review, tmp_path, monkeypatch):
    users = tmp_path / "users" / "settings.toml"
    monkeypatch.setenv(userfile.ENV_FILE, str(users))                 # what the process would use; the registry of this test has its own file
    first = review.ask("queue")["cases"][0]["case_id"]
    review.ask("judge", case_id=first, verdict="label_wrong")
    assert review.file.is_file() and review.file.parent.parent == Path(REG.registry().user_path()).parent and not users.parent.exists()
    prev = REG.set_registry(REG.SettingsRegistry(helpers.WS))         # a server started with GTWB_SETTINGS_FILE
    try:
        assert ROUTES._judgements().path == users.parent / "label_review" / "judgements.jsonl"
    finally:
        REG.set_registry(prev)


def test_who_may_ask():
    ok = {"Host": "127.0.0.1:1", "Content-Type": "application/json"}
    here, lan = types.SimpleNamespace(bind_host="127.0.0.1"), types.SimpleNamespace(bind_host="0.0.0.0")
    ROUTES.request_guard(here, "GET", ok)
    ROUTES.route_guard(here, "POST", ["judge"], ok)
    for headers in ({**ok, "Origin": "http://other.example"}, {**ok, "Host": "other.example"}, {**ok, "Sec-Fetch-Site": "cross-site"}):
        with pytest.raises(Forbidden):
            ROUTES.request_guard(here, "GET", headers)
    for app, method, route, headers in ((here, "POST", "judge", {**ok, "Content-Type": "text/plain"}), (lan, "POST", "judge", ok), (lan, "GET", "export", ok)):
        with pytest.raises(Forbidden):
            ROUTES.route_guard(app, method, [route], headers)


def test_over_http_and_switched_off(review, tmp_path, monkeypatch):
    from gtdebug_backend.server import App, make_server
    for d in ("runs", "sessions", "frontend"):
        (tmp_path / d).mkdir()
    srv = make_server(App(str(tmp_path / "runs"), str(tmp_path / "sessions"), str(tmp_path / "frontend"), workspace_root=str(tmp_path)), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(method: str, route: str, doc: dict[str, Any] | None = None, **headers: str) -> tuple[int, str, bytes]:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
        c.request(method, f"/api/x/label_review/{route}", None if doc is None else json.dumps(doc), {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        out = r.status, str(r.getheader("Content-Type")), r.read()
        c.close()
        return out
    ask = {"source": "gt_quality", "rule": "jump", "label_kind": "manual", "order": "random", "client": "c1"}
    try:
        first = json.loads(call("POST", "queue", ask)[2])["cases"][0]["case_id"]
        judged = {**ask, "case_id": first, "verdict": "label_wrong", "note": ""}
        assert call("POST", "judge", judged, Origin="http://other.example")[0] == 403 and not review.file.exists()
        assert call("POST", "judge", judged)[0] == 200
        status, kind, body = call("GET", "export?usage=test")
        assert status == 200 and kind.startswith("text/csv") and len(body.splitlines()) == 2
        status, _, body = call("POST", "judge", {**judged, "case_id": "0" * 32})
        assert status == 409 and json.loads(body)["error"]["code"] == "list_changed"
        helpers.switch_off_plugins(monkeypatch, "task.label_review")
        assert call("POST", "queue", ask)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_the_real_module_gives_cases_and_judging_leaves_the_store_alone(tmp_path, monkeypatch):
    """The small scene of the module has cars without a lidar point."""
    pytest.importorskip("duckdb")
    try:
        CLI.module_source()
    except CLI.ModuleMissing:
        pytest.skip("the module is not in this copy")
    place = tmp_path / "real"
    built = subprocess.run(CLI.command(("-m", "sensor_state"), "build", "--reader", "synthetic", "--data", "basic", f"--out={place}"), env=CLI.environment(), capture_output=True, text=True, timeout=300, check=False)
    assert built.returncode == 0, built.stderr
    e = Env(tmp_path, monkeypatch, store_folder=str(place))
    monkeypatch.undo()
    try:
        before = hashes(place)
        assert before
        ask = {"source": "gt_quality", "client": "c1"}
        rules = post(e.app, "summary", ask)["rules"]
        assert {r["rule"] for r in rules} == set(SOURCES["gt_quality"].rules) and {r["usage"] for r in rules} == {"test"}
        some = next(r for r in rules if r["summary"]["of"])
        doc = {**ask, "rule": some["rule"], "label_kind": some["label_kind"], "order": "random"}
        q = post(e.app, "queue", doc)
        post(e.app, "judge", {**doc, "case_id": q["cases"][0]["case_id"], "verdict": "label_wrong"})
        assert len(table(e.app, "test").splitlines()) == 2
        assert hashes(place) == before and (tmp_path / "label_review" / "judgements.jsonl").is_file()
    finally:
        REG.set_registry(e.prev)
