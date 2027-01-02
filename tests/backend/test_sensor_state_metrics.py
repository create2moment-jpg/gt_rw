"""Metrics for a selection in the workbench: the text of a query, the query files, the requests, the one process at a time with cancel and
time limit, the switch, and the write guards over HTTP. A small stand-in for the sensor_state module answers here (it echoes its arguments
or sleeps), so nothing of the module is needed; the last test runs the real module when it is in the checkout."""
from __future__ import annotations

import http.client
import json
import threading
import time
import tomllib
import types
from pathlib import Path

import helpers
import pytest
from gtdebug_backend.api.errors import BadRequest, Forbidden, NotFound, StoreError
from gtdebug_backend.ext import sensor_state as ROUTES
from gtdebug_backend.sensor_state_view import metrics as M
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view import metrics_run as RUN
from gtdebug_backend.sensor_state_view import metrics_text as T
from gtdebug_backend.sensor_state_view import query_files as FILES
from gtdebug_backend.sensor_state_view import results as R
from gtdebug_backend.settings import registry as REG

WS = helpers.WS
RULE = {"distance_m": 2.0, "same_class": True, "score_min": 0.3, "by_class": {"Pedestrian": 0.2}, "strategy": "greedy_center_bev"}
FAKE = '''
import json, os, sys, time
a = sys.argv[1:]
log = os.environ["FAKE_LOG"]
with open(log, "a") as f: f.write("start " + str(time.time()) + "\\n")
text = " ".join(x[8:] for x in a if x.startswith("--where="))
if "slow" in text: time.sleep(30)
if "wait" in text: time.sleep(0.6)
with open(log, "a") as f: f.write("end " + str(time.time()) + "\\n")
if "refuse" in text:
    print("error: 'clas': unknown column 'clas'; closest: class", file=sys.stderr); sys.exit(2)
if "crash" in text:
    print("Traceback ...\\nMemoryError", file=sys.stderr); sys.exit(1)
sql = [open(x[7:]).read() for x in a if x.startswith("--file=")]
print(json.dumps({"kind": "metrics", "args": a, "sql": sql, "table": {"rows": [["label_v", "class", "VARCHAR"], ["box_v", "class", "VARCHAR"],
      ["label_v", "lidar_points", "BIGINT"], ["label_v", "on_highway", "BOOLEAN"], ["box_v", "on_highway", "BOOLEAN"], ["frame_v", "on_highway", "BOOLEAN"], ["match_v", "hit", "BOOLEAN"]]}}))
'''


def make_results(root: Path) -> None:
    """Two synthetic runs with a match set each; m1 has the distances 2 and 4 m, m2 all four."""
    (root / "catalog").mkdir(parents=True)
    add_results(root, {"m1": (2.0, 4.0), "m2": (0.5, 1.0, 2.0, 4.0)})


def add_results(root: Path, dist: dict[str, tuple[float, ...]]) -> None:
    """A run with a match set per entry: ``m1`` belongs to ``r1``, with these distances."""
    for ms in dist:
        i, run = int(ms[1:]) - 1, f"r{ms[1:]}"
        (root / "runs" / run).mkdir(parents=True)
        (root / "matches" / ms).mkdir(parents=True)
        (root / "runs" / run / "manifest.json").write_text(json.dumps({"limits": {"score_min": 0.1 if run == "r3" else 0.05}, "files": {}}))
        rules = {("strict" if d == 2.0 else f"d{int(d * 10)}"): {**RULE, "distance_m": d} for d in dist[ms]}
        (root / "matches" / ms / "manifest.json").write_text(json.dumps({"run_id": run, "dataset_version": "v1", "rules": rules}))
        (root / "catalog" / f"{i}1.json").write_text(json.dumps({"kind": "run", "id": run, "run_name": f"model_{run}", "source_kind": "synthetic", "manifest": f"runs/{run}/manifest.json"}))
        (root / "catalog" / f"{i}2.json").write_text(json.dumps({"kind": "match", "id": ms, "run_id": run, "manifest": f"matches/{ms}/manifest.json"}))


class Env:
    def __init__(self, tmp: Path, monkeypatch, **values: str) -> None:
        self.store = tmp / "store"
        make_results(self.store)
        self.queries = tmp / "ws" / "commands" / "queries"
        self.queries.mkdir(parents=True)
        fake = tmp / "fake.py"
        fake.write_text(FAKE, encoding="utf-8")
        self.log = tmp / "log.txt"
        monkeypatch.setenv("FAKE_LOG", str(self.log))
        monkeypatch.setattr(CLI, "METRICS", (str(fake),))
        monkeypatch.setattr(CLI, "MATCH", (str(fake),))
        monkeypatch.setattr(CLI, "module_source", lambda: tmp)
        monkeypatch.setattr(FILES, "folder", lambda: self.queries)
        env = {"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(self.store),
               **{f"GTWB_SENSOR_STATE_{k.upper()}": v for k, v in values.items()}}
        self.prev = REG.set_registry(REG.SettingsRegistry(WS, env=env, user_file=str(tmp / "u.toml")))
        self.app = types.SimpleNamespace(ext_state={})

    def post(self, route: str, **doc):
        return ROUTES.handle(self.app, "POST", ["metrics", *route.split("/")], {}, json.dumps({"client": "tab", **doc}).encode())

    def get(self, route: str = "", **q):
        return ROUTES.handle(self.app, "GET", ["metrics", *([route] if route else [])], q, None)

    def starts(self) -> int:
        return self.log.read_text().count("start") if self.log.exists() else 0


@pytest.fixture()
def make_env(tmp_path, monkeypatch):
    made: list[Env] = []

    def make(**values: str) -> Env:
        made.append(Env(tmp_path, monkeypatch, **values))
        return made[-1]
    yield make
    for e in made:
        REG.set_registry(e.prev)


@pytest.fixture()
def env(make_env):
    return make_env()


# ------------------------------------------------------------------------------------------------ the text of a query


@pytest.mark.parametrize(("text", "parts"), [
    ("on_highway AND road_place = 'lane' and lane_rel = 0", ["on_highway", "road_place = 'lane'", "lane_rel = 0"]),
    ("in_ego_path AND path_distance_m BETWEEN 0 AND 60", ["in_ego_path", "path_distance_m BETWEEN 0 AND 60"]),
    ("(a AND b) AND c = 'x AND y'", ["(a AND b)", "c = 'x AND y'"]),
    ("a AND b OR c", None), ("CASE WHEN a AND b THEN c END", None), ("a) OR (b AND c", None), ("a AND 'b", None), ("a -- x AND y\nAND b", None),
    ("a AND", None), ("", None), ("a; DROP TABLE x AND b", None),
])
def test_a_chain_of_ands_is_given_as_its_parts_and_anything_else_stays_whole(text, parts):
    assert T.condition_parts(text) == (parts or [text])


def test_header_and_kind_of_a_query():
    meta, body = T.read_header("-- title: Near\n-- purpose: first\n--   second line\n\n-- plain note\nx_m < 5 -- keep\n")
    assert meta == {"title": "Near", "purpose": "first second line"} and body == "x_m < 5 -- keep"
    assert T.is_select("-- note\n/* c */ WITH a AS (SELECT 1) SELECT * FROM a") and T.is_select("(select 1)")
    assert not T.is_select("selected = 1") and not T.is_select("-- select\nx_m > 1")


# ------------------------------------------------------------------------------------------------ query files


def test_a_query_is_saved_and_listed(env):
    out = env.post("queries", name="near_cars", text="class = 'Car' AND\r\nx_m < 10", title="Near\n cars", purpose="p", by="class")
    assert (env.queries / "near_cars.sql").read_bytes() == b"-- title: Near cars\n-- purpose: p\n-- by: class\n-- saved: workbench\nclass = 'Car' AND\nx_m < 10\n"
    assert out["saved"] == "near_cars" and out["queries"][0] == {"name": "near_cars", "title": "Near cars", "purpose": "p", "by": "class", "needs": "", "read": "",
                                                                 "text": "class = 'Car' AND\nx_m < 10", "kind": "condition", "own": True}
    assert [p.name for p in env.queries.iterdir()] == ["near_cars.sql"]            # no left-over temporary file


@pytest.mark.parametrize("name", ["../up", "..", "a/b", "a\\b", "C:x", "/abs", "a.sql", "Con", "con", "nul", "com1", "", "1a", "a\0b", "ä", "x" * 61, None, 5, ["a"]])
def test_a_name_that_is_not_plain_is_refused(env, name):
    with pytest.raises(BadRequest):
        env.post("queries", name=name, text="x_m > 1")
    assert not list(env.queries.iterdir()) and not list(env.queries.parent.glob("*.sql"))


def test_examples_are_never_replaced_and_own_files_only_when_asked(env):
    shipped = env.queries / "night.sql"
    shipped.write_text("-- title: Night\ntrue\n", encoding="utf-8")
    for over in (False, True):
        with pytest.raises(FILES.Exists) as e:
            env.post("queries", name="night", text="x_m > 1", overwrite=over)
        assert e.value.details == {"own": False}
    assert shipped.read_text(encoding="utf-8") == "-- title: Night\ntrue\n"
    env.post("queries", name="mine", text="x_m > 1")
    with pytest.raises(FILES.Exists) as e:
        env.post("queries", name="mine", text="x_m > 2")
    assert e.value.details == {"own": True}
    env.post("queries", name="mine", text="x_m > 2", overwrite=True)
    assert "x_m > 2" in (env.queries / "mine.sql").read_text(encoding="utf-8")


def test_a_link_out_of_the_folder_is_not_followed(env, tmp_path):
    outside = tmp_path / "outside.sql"
    outside.write_text("-- saved: workbench\ntrue\n", encoding="utf-8")
    try:
        (env.queries / "link.sql").symlink_to(outside)
    except OSError:
        pytest.skip("no right to make links here")
    with pytest.raises(BadRequest):
        env.post("queries", name="link", text="x_m > 1", overwrite=True)
    assert outside.read_text(encoding="utf-8") == "-- saved: workbench\ntrue\n"


def test_a_header_in_the_text_cannot_replace_the_given_title_and_empty_text_is_refused(env):
    env.post("queries", name="q", text="-- title: other\n-- saved: no\nx_m > 1", title="mine")
    assert (env.queries / "q.sql").read_text(encoding="utf-8").splitlines() == ["-- title: mine", "-- purpose: ", "-- saved: workbench", "x_m > 1"]
    for text in ("", "-- only a comment", None, "x" * 8001):
        with pytest.raises(BadRequest):
            env.post("queries", name="r", text=text)


def test_a_damaged_file_hides_only_itself(env):
    (env.queries / "bad.sql").write_bytes(b"\xff\xfe\x00")
    (env.queries / "ok.sql").write_text("x_m > 1", encoding="utf-8")
    got = env.get("queries")
    assert [q["name"] for q in got["queries"]] == ["ok"] and "bad.sql" in got["problems"][0]


# ------------------------------------------------------------------------------------------------ requests


def test_the_arguments_of_the_command(env):
    a = env.post("run", text="on_highway AND -1 < x_m", runs=["m2"], score=0.5, distance=1, by="class", label_kind="auto")["answer"]["args"]
    assert a == [f"--store={env.store}", "--run=m2", "--distance=1.0", "--json", "--score=0.5", "--where=on_highway", "--where=-1 < x_m",
                 "--where=label_kind = 'auto'", "--by=class", "--relax"]
    a = env.post("run", text="", runs=["m1", "m2"], list="misses")["answer"]["args"]
    assert a[1:] == ["--run=m1", "--run=m2", "--distance=2.0", "--json", "--list=misses"]
    assert "--relax" not in env.post("run", text="x_m > 1", runs=["m2"], any_class=True)["answer"]["args"]
    got = env.post("run", text="-- hi\nSELECT 'a b' ", runs=["m1", "m2"])["answer"]
    assert got["sql"] == ["-- hi\nSELECT 'a b'\n"] and got["args"][1] == "--run=m1" and "--run=m2" not in got["args"]


@pytest.mark.parametrize("doc", [
    {"runs": ["nope"]}, {"runs": []}, {"runs": ["m1", "m1"]}, {"runs": "m1"}, {"runs": ["m1", "m2", "m1"]}, {"runs": ["--store=x"]}, {"runs": ["../m1"]},
    {"runs": ["m1"], "score": 2}, {"runs": ["m1"], "score": True}, {"runs": ["m1"], "distance": "2"}, {"runs": ["m1"], "by": "class; x"}, {"runs": ["m1"], "by": 5},
    {"runs": ["m1"], "list": "all"}, {"runs": ["m1"], "label_kind": "a' OR 'b"}, {"runs": ["m1"], "store": "C:/x"}, {"runs": ["m1"], "text": "x" * 8001},
    {"runs": ["m1"], "text": "a\0"}, {"runs": ["m1"], "text": 7}, {"runs": ["m1"], "client": ""}, {"runs": ["m1"], "client": "a b"},
])
def test_a_request_that_makes_no_sense_starts_nothing(env, doc):
    with pytest.raises(BadRequest):
        env.post("run", **{"text": "x_m > 1", **doc})
    assert env.starts() == 0


def test_a_limit_the_data_cannot_answer_is_refused_with_what_is_possible(env):
    with pytest.raises(BadRequest) as e:
        env.post("run", text="", runs=["m1"], score=0.01)
    assert e.value.details == {"lowest_score": 0.05}
    with pytest.raises(M.DistanceMissing) as e:
        env.post("run", text="", runs=["m1"], distance=0.5)
    assert e.value.details == {"match_set_id": "m1", "distances": [2.0, 4.0]} and env.starts() == 0


def test_three_and_four_runs_ask_for_one_table_without_a_list_or_other_distances(env):
    add_results(env.store, {"m3": (2.0, 4.0), "m4": (2.0, 4.0), "m5": (2.0, 4.0)})
    for runs in (["m1", "m2", "m3"], ["m4", "m3", "m2", "m1"]):
        a = env.post("run", text="x_m > 1", runs=runs, label_kind="auto")["answer"]["args"]
        assert a[1:] == [*(f"--run={r}" for r in runs), "--distance=2.0", "--json", "--where=x_m > 1", "--where=label_kind = 'auto'"]
    started = env.starts()
    for doc in ({"runs": ["m1", "m2", "m3", "m4", "m5"]}, {"runs": ["m1", "m2", "m1"]}, {"runs": ["m1", "m2", "m3"], "list": "misses"}):
        with pytest.raises(BadRequest):
            env.post("run", text="", **doc)
    with pytest.raises(BadRequest):                                            # the causes compare two at most
        env.post("why", text="", runs=["m1", "m2", "m3"])
    assert env.starts() == started
    got = env.post("run", text="SELECT 1", runs=["m2", "m1", "m3"])["answer"]["args"]
    assert [x for x in got if x.startswith("--run=")] == ["--run=m2"]


def test_a_refusal_for_three_runs_names_every_run_that_must_be_matched(env):
    add_results(env.store, {"m3": (2.0, 4.0), "m4": (2.0, 4.0)})
    with pytest.raises(M.DistanceMissing) as e:
        env.post("run", text="", runs=["m1", "m2", "m4"], distance=0.5)
    assert e.value.details == {"match": [{"index": 0, "match_set_id": "m1"}, {"index": 2, "match_set_id": "m4"}], "distances": [2.0, 4.0]}
    assert "model_r1 and model_r4 were not matched with 0.5 m" in e.value.message
    with pytest.raises(BadRequest) as low:                                     # the limit that all can answer, not the one of the first that refuses
        env.post("run", text="", runs=["m1", "m2", "m3"], score=0.01)
    assert low.value.details == {"lowest_score": 0.1} and env.starts() == 0


def test_a_store_without_match_sets_says_so(env):
    for p in (env.store / "catalog").glob("?2.json"):
        p.unlink()
    got = env.get()
    assert got["match_sets"] == [] and [r["run_id"] for r in got["unmatched"]] == ["r1", "r2"]
    with pytest.raises(M.NoResults):
        env.post("run", text="", runs=["m1"])


def test_runs_are_listed_with_their_distances_and_synthetic_ones_named(env):
    got = env.get()
    assert [(m["match_set_id"], m["run_name"], m["distances"], m["score_limit"], m["lowest_score"], m["synthetic"]) for m in got["match_sets"]] == [
        ("m2", "model_r2", [0.5, 1.0, 2.0, 4.0], 0.3, 0.05, True), ("m1", "model_r1", [2.0, 4.0], 0.3, 0.05, True)]
    assert env.post("run", text="", runs=["m1"])["synthetic"] == ["model_r1"]


def test_columns_say_what_boxes_know_too(env):
    assert env.post("columns", runs=["m1"]) == {"pairs": ["hit"], "columns": [
        {"name": "class", "type": "VARCHAR", "of": "both"}, {"name": "lidar_points", "type": "BIGINT", "of": "label"}, {"name": "on_highway", "type": "BOOLEAN", "of": "scene"}]}


def test_the_message_of_the_module_reaches_the_reader(env):
    with pytest.raises(BadRequest) as e:
        env.post("run", text="refuse", runs=["m1"])
    assert e.value.message == "'clas': unknown column 'clas'; closest: class"
    with pytest.raises(StoreError) as e:
        env.post("run", text="crash", runs=["m1"])
    assert e.value.status == 500 and "MemoryError" in e.value.message


def test_answers_with_and_without_the_envelope_of_the_main_command_line():
    env_ = {"tool": "sensor_state", "exit_code": 0, "result": {"kind": "metrics"}, "problems": []}
    assert RUN.parse(0, json.dumps(env_).encode(), b"") == RUN.parse(0, b'{"kind": "metrics"}', b"") == {"kind": "metrics"}
    bad = {**env_, "exit_code": 2, "result": {}, "problems": [{"code": "USAGE", "where": "x", "text": "no such run"}]}
    with pytest.raises(BadRequest, match="no such run"):
        RUN.parse(2, json.dumps(bad).encode(), b"USAGE: x: no such run\n")
    with pytest.raises(StoreError, match="no readable answer"):
        RUN.parse(0, b"hello", b"")


def test_a_matching_that_ends_with_a_problem_but_wrote_its_match_set_is_done_with_a_note():
    doc = {"exit_code": 1, "result": {"match_set_id": "m9"}, "problems": [{"text": "1 recording(s) of the run are not in the dataset version"}]}
    assert RUN.parse_match(1, json.dumps(doc).encode(), b"") == {"match_set_id": "m9", "note": "1 recording(s) of the run are not in the dataset version"}
    for code, bad in ((1, {**doc, "result": {}}), (2, doc)):
        with pytest.raises(StoreError):
            RUN.parse_match(code, json.dumps(bad).encode(), b"")
    with pytest.raises(StoreError):
        RUN.parse(1, json.dumps(doc).encode(), b"")                                # every other command: 1 stays an error


# ------------------------------------------------------------------------------------------------ one at a time, kept, cancelled


def in_thread(fn):
    box: dict = {}

    def work():
        try:
            box["value"] = fn()
        except StoreError as e:
            box["error"] = e
    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t, box


def wait_for(cond, seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "did not happen in time"
        time.sleep(0.02)


def test_the_last_answers_are_kept_until_the_store_changes(env):
    first = env.post("run", text="x_m > 1", runs=["m1"])
    again = env.post("run", text=" x_m > 1 ", runs=["m1"], client="other")
    assert (first["cached"], again["cached"]) == (False, True) and again["answer"] == first["answer"] and env.starts() == 1
    env.post("run", text="x_m > 1", runs=["m1"], score=0.4)
    time.sleep(0.02)
    (env.store / "catalog" / "zz.json").write_text("{}")
    assert env.post("run", text="x_m > 1", runs=["m1"])["cached"] is False and env.starts() == 3
    cache = RUN.AnswerCache()
    for i in range(RUN.KEEP + 5):
        cache.put((i,), {"i": i})
    assert cache.registered.item_count() == RUN.KEEP and cache.get((0,)) is None and cache.get((RUN.KEEP,)) == {"i": RUN.KEEP}
    assert cache.registered.clear() > 0 and cache.registered.item_count() == 0


def test_two_tabs_run_one_after_the_other(env):
    jobs = [in_thread(lambda i=i: env.post("run", text=f"wait_{i}", runs=["m1"], client=f"c{i}")) for i in range(2)]
    for t, _ in jobs:
        t.join(20)
    assert all("value" in b for _, b in jobs)
    kinds = [line.split()[0] for line in env.log.read_text().splitlines()]
    assert kinds == ["start", "end", "start", "end"]                       # never two processes at once


def test_a_newer_request_of_the_same_tab_replaces_the_running_one(env):
    t, old = in_thread(lambda: env.post("run", text="slow", runs=["m1"]))
    wait_for(lambda: env.starts() == 1)
    began = time.monotonic()
    assert env.post("run", text="x_m > 1", runs=["m1"])["answer"]
    t.join(10)
    assert old["error"].code == "cancelled" and time.monotonic() - began < 15


def test_cancel_stops_the_process_and_frees_the_slot(env):
    t, box = in_thread(lambda: env.post("run", text="slow", runs=["m1"]))
    wait_for(lambda: env.starts() == 1)
    t2, waiting = in_thread(lambda: env.post("run", text="slow 2", runs=["m1"], client="second"))
    wait_for(lambda: "second" in ROUTES.metrics_of(env.app)._runner._latest)
    assert env.post("cancel", client="second") == {"cancelled": True}        # one that still waits
    t2.join(10)
    assert waiting["error"].code == "cancelled" and env.starts() == 1 and t.is_alive()
    assert env.post("cancel") == {"cancelled": True}
    t.join(10)
    assert box["error"].code == "cancelled" and env.post("cancel") == {"cancelled": False}
    assert env.post("run", text="x_m > 1", runs=["m1"])["answer"]
    time.sleep(0.3)
    assert env.log.read_text().count("end") == 1                              # the stopped one never got to its end


def test_a_calculation_that_takes_too_long_is_stopped(make_env):
    env = make_env(metrics_timeout_s="5")
    assert REG.get("sensor_state.metrics_timeout_s") == 5
    began = time.monotonic()
    with pytest.raises(RUN.TooSlow) as e:
        ROUTES.metrics_of(env.app)._runner.run("tab", CLI.command(CLI.METRICS, "--where=slow"), 0.8)
    assert time.monotonic() - began < 10 and e.value.status == 504 and "metrics_timeout_s" in e.value.message
    assert env.post("run", text="x_m > 1", runs=["m1"])["answer"]             # and the slot is free


def test_somebody_who_waits_too_long_is_told(env, monkeypatch):
    monkeypatch.setattr(RUN, "WAIT_S", 0.2)
    t, _ = in_thread(lambda: env.post("run", text="slow", runs=["m1"]))
    wait_for(lambda: env.starts() == 1)
    with pytest.raises(RUN.Busy):
        env.post("run", text="x_m > 1", runs=["m1"], client="second")
    env.post("cancel")
    t.join(10)


# ------------------------------------------------------------------------------------------------ switched off, no module, match again


def test_off_or_without_the_module_every_route_says_why(make_env, monkeypatch):
    env = make_env(enabled="0")
    for call in (env.get, lambda: env.get("queries"), lambda: env.post("run", text="", runs=["m1"]), lambda: env.post("queries", name="a", text="b")):
        with pytest.raises(NotFound, match="switched off"):
            call()
    assert not list(env.queries.iterdir())


def test_a_missing_module_is_named_with_the_fix(env, monkeypatch):
    def gone():
        raise CLI.ModuleMissing("the module is not here; put modules/sensor_state next to backend/")
    monkeypatch.setattr(CLI, "module_source", gone)
    got = env.get()
    assert got["module"] is False and "modules/sensor_state" in got["module_message"] and len(got["match_sets"]) == 2
    with pytest.raises(CLI.ModuleMissing):
        env.post("run", text="", runs=["m1"])
    with pytest.raises(CLI.ModuleMissing):
        env.post("match", match_set_id="m1")
    assert env.get("match") == {"state": "idle"}


def test_match_again_keeps_the_rules_and_adds_the_missing_distances(env):
    doc = tomllib.loads(R.rules_with(R.manifest(env.store, "match", "m1")))["rule"]
    assert {k: v["distance_m"] for k, v in doc.items()} == {"strict": 2.0, "d40": 4.0, "near05m": 0.5, "near1m": 1.0}
    assert all(v["score_min"] == 0.3 and v["score_min_by_class"] == {"Pedestrian": 0.2} and v["same_class"] for v in doc.values())
    assert env.post("match", match_set_id="m1")["state"] == "running"
    wait_for(lambda: env.get("match")["state"] == "done")
    for bad in ({"match_set_id": "nope"}, {"run_id": "../r1"}, {}):
        with pytest.raises(StoreError):
            env.post("match", **bad)


def test_match_again_takes_an_evaluation_range(env, monkeypatch):
    seen: list[list[str]] = []
    monkeypatch.setattr(M.MatchJob, "start", lambda self, args, rules, limit: seen.append(list(args)) or {"state": "running"})
    env.post("match", match_set_id="m1", evaluation_range=80)
    env.post("match", match_set_id="m1")
    assert "--evaluation-range=80.0" in seen[0] and not [a for a in seen[1] if "evaluation-range" in a]
    for bad in (0, -1, 1001, "80", "80 --store=x", True, [80], float("nan")):
        with pytest.raises(StoreError):
            env.post("match", match_set_id="m1", evaluation_range=bad)
    assert len(seen) == 2


def test_match_again_only_to_compare_carries_the_ranges_per_class_and_nothing_else(env, monkeypatch):
    seen: list[tuple[list[str], str]] = []
    monkeypatch.setattr(M.MatchJob, "start", lambda self, args, rules, limit: seen.append((list(args), rules)) or {"state": "running"})
    env.post("match", match_set_id="m1", to_compare=True, evaluation_range={"all_m": 40, "by_class": {"Pedestrian": 25.5}})
    args, rules = seen[0]
    assert rules == "" and args[-4:] == ["--to-compare=m1", "--json", "--evaluation-range=40.0", "--evaluation-range=Pedestrian=25.5"]
    for bad in (None, 40, {}, {"all_m": 0}, {"all_m": 40, "by_class": []}, {"all_m": 40, "by_class": {"A": "x"}}, {"all_m": 40, "by_class": {"a\nb": 5}}, {"all_m": True}):
        with pytest.raises(StoreError):
            env.post("match", match_set_id="m1", to_compare=True, evaluation_range=bad)
    for ident in ("nope", "../m1", None):
        with pytest.raises(StoreError):
            env.post("match", match_set_id=ident, to_compare=True, evaluation_range={"all_m": 40})
    assert len(seen) == 1


def test_a_refused_comparison_keeps_what_to_match_first():
    details = {"range": {"all_m": 40.0, "by_class": {}}, "range_text": "40 m", "ranges": ["100 m", "40 m"], "match": [{"index": 0, "match_set_id": "m1", "command": "match ..."}]}
    doc = {"exit_code": 2, "result": details, "problems": [{"code": "RANGES_DIFFER", "where": "", "text": "different evaluation ranges"}]}
    with pytest.raises(RUN.RangesDiffer) as e:
        RUN.parse(2, json.dumps(doc).encode(), b"")
    assert (e.value.status, e.value.code, e.value.details) == (409, "ranges_differ", details)


def test_a_run_from_before_ignore_areas_were_left_out_is_named():
    details = {"match": [{"index": 1, "match_set_id": "m2"}]}
    doc = {"exit_code": 2, "result": details, "problems": [{"code": "AREAS_DIFFER", "where": "", "text": "run B was matched before"}]}
    with pytest.raises(RUN.AreasDiffer) as e:
        RUN.parse(2, json.dumps(doc).encode(), b"")
    assert (e.value.status, e.value.code, e.value.details) == (409, "areas_differ", details)


def test_match_again_to_compare_carries_the_grid(env, monkeypatch):
    seen: list[list[str]] = []
    monkeypatch.setattr(M.MatchJob, "start", lambda self, args, *a: seen.append(list(args)) or {"state": "running"})
    grid = {"x_min": -96, "x_max": 192.0, "y_min": -48.125, "y_max": 48}
    env.post("match", match_set_id="m1", to_compare=True, evaluation_range={"all_m": 100, "by_class": {}, "grid": {**grid, "boxes": True}})
    assert seen[0][-6:] == ["--evaluation-grid", "-96.0", "192.0", "-48.125", "48.0", "--grid-cuts-boxes"]
    env.post("match", match_set_id="m1", to_compare=True, evaluation_range={"all_m": 100, "by_class": {}, "grid": grid})
    assert "--grid-cuts-boxes" not in seen[1]
    for bad in (5, {"x_min": 1}, {**grid, "y_max": "--run=x"}):
        with pytest.raises(StoreError):
            env.post("match", match_set_id="m1", to_compare=True, evaluation_range={"all_m": 100, "grid": bad})


def test_a_match_set_made_only_to_compare_is_not_offered(env):
    entry = {"kind": "match", "id": "m3", "run_id": "r1", "manifest": "matches/m1/manifest.json", "to_compare": True}
    before = [m["match_set_id"] for m in env.get()["match_sets"]]
    (env.store / "catalog" / "98.json").write_text(json.dumps(entry))
    assert [m["match_set_id"] for m in env.get()["match_sets"]] == before
    (env.store / "catalog" / "99.json").write_text(json.dumps({k: v for k, v in entry.items() if k != "to_compare"}))
    assert env.get()["match_sets"][0]["match_set_id"] == "m3", "its range was set for the run: now it stands for it"


def test_a_match_set_that_was_entered_again_is_listed_once_and_as_the_newest(env):
    first = env.store / "catalog" / "02.json"
    (env.store / "catalog" / "99.json").write_text(first.read_text())
    assert [e["id"] for e in R._entries(env.store, "match")] == ["m2", "m1"]


def test_a_box_of_a_run_is_read_from_the_store_only(env):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    cols = ", ".join(f"{'7' if c == 'prediction_key' else 'NULL' if c == 'pred_vx' else '1.5'} AS {c}" for c in R.BOX.values())
    con.execute(f"COPY (SELECT {cols}) TO '{(env.store / 'p.parquet').as_posix()}' (FORMAT parquet)")
    man = env.store / "runs" / "r1" / "manifest.json"

    def files(path: str) -> None:
        man.write_text(json.dumps({"files": {"prediction": {"recordings": {"rec": {"file": path, "rows": 1}}}}}))
    files("p.parquet")
    assert env.get("box", run_id="r1", recording_key="rec", prediction_key="7")["score"] == 1.5
    for q in ({"prediction_key": "8"}, {"recording_key": "other"}, {"run_id": "nope"}):
        with pytest.raises(NotFound):
            env.get("box", **{"run_id": "r1", "recording_key": "rec", "prediction_key": "7", **q})
    with pytest.raises(BadRequest):
        env.get("box", run_id="r1", recording_key="rec")
    files("../p.parquet")
    with pytest.raises(BadRequest):
        env.get("box", run_id="r1", recording_key="rec", prediction_key="7")


# ------------------------------------------------------------------------------------------------ over HTTP


def test_who_may_start_and_write():
    ok = {"Host": "127.0.0.1:1", "Content-Type": "application/json"}
    app = types.SimpleNamespace(bind_host="127.0.0.1")
    ROUTES.route_guard(app, "POST", ["metrics", "run"], ok)
    ROUTES.route_guard(types.SimpleNamespace(bind_host="0.0.0.0"), "GET", ["metrics"], {})
    with pytest.raises(Forbidden):
        ROUTES.route_guard(app, "POST", ["metrics", "queries"], {**ok, "Content-Type": "text/plain"})
    with pytest.raises(Forbidden):
        ROUTES.route_guard(types.SimpleNamespace(bind_host="0.0.0.0"), "POST", ["metrics", "queries"], ok)


def test_over_http(env, tmp_path):
    from gtdebug_backend.server import App, make_server
    for d in ("runs", "sessions", "frontend"):
        (tmp_path / d).mkdir()
    srv = make_server(App(str(tmp_path / "runs"), str(tmp_path / "sessions"), str(tmp_path / "frontend"), workspace_root=str(tmp_path)), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method: str, route: str, doc=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, f"/api/x/sensor_state/{route}", None if doc is None else json.dumps(doc), {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        return r.status, body
    try:
        assert call("GET", "metrics")[0] == 200
        assert call("POST", "metrics/run", {"text": "x_m > 1", "runs": ["m1"], "client": "t"})[1]["answer"]["kind"] == "metrics"
        status, body = call("POST", "metrics/run", {"text": "refuse", "runs": ["m1"], "client": "t"})
        assert status == 400 and body["error"]["message"].endswith("closest: class")
        assert call("POST", "metrics/queries", {"name": "../x", "text": "a"})[0] == 400
        assert call("POST", "metrics/queries", {"name": "x", "text": "a"}, Origin="http://other.example")[0] == 403
        assert call("POST", "metrics/queries", {"name": "x", "text": "a"}, **{"Content-Type": "text/plain"})[0] == 403
        assert call("POST", "metrics/nothing", {})[0] == 404 and call("POST", "rows", {})[0] == 404
        assert not list(env.queries.iterdir())
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_shipped_query_files_are_readable_examples():
    if not (Path(WS) / "commands" / "queries").is_dir():
        pytest.skip("no commands folder in this copy")
    got = FILES.listing()
    assert got["problems"] == [] and len(got["queries"]) >= 10
    assert all(q["title"] and q["purpose"] for q in got["queries"] if not q["own"])


def test_the_real_module_is_started_and_understood():
    try:
        CLI.module_source()
    except CLI.ModuleMissing:
        pytest.skip("the module is not in this copy")
    pytest.importorskip("duckdb")
    with pytest.raises(StoreError) as e:
        RUN.Runner().run("t", CLI.command(CLI.METRICS, f"--store={Path(WS) / 'no_such_store'}", "--json"), 60)
    assert "Traceback" not in e.value.message and "no_such_store" in e.value.message
