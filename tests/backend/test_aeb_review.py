"""AEB review store (aeb/review_store.py, batch_report.py) and the 'aeb_review' extension: upsert / migration / verdict
persistence, filters / facets / paging / CSV, clip file serving without path traversal, the AEB-disabled workbench."""
from __future__ import annotations

import csv
import http.client
import importlib
import io
import json
import os
import socket
import sqlite3
import threading
import time
from typing import Any

import helpers
import pytest
from gtdebug_backend.aeb import batch_report as BR
from gtdebug_backend.aeb import review_store as RS
from gtdebug_backend.server import App, make_server

WS = helpers.WS


def ev(i: int, **kw: Any) -> dict:
    base = {"batch": "b1", "night": "2026-01-01", "run": f"run{i % 2}", "recording": f"rec{i % 2}", "seq": "seq_0001",
            "event_id": f"seq_0001:{i}", "profile": "default", "profile_key8": "abcd1234", "t_start_s": float(i), "stage": "partial",
            "ego_speed_m_s": 12.5, "ttc_s": 1.0 + i / 10, "triage": "prediction_error", "suppressor": "radar_support",
            "mi_hint": "MI-02", "target_class": "car", "target_range_m": 20.0 + i, "expectation": "none",
            "clip_path": f"run{i % 2}/abcd1234_ev{i}/clip.html", "thumb_path": f"run{i % 2}/abcd1234_ev{i}/thumb.jpg"}
    return {**base, **kw}


@pytest.fixture()
def store(tmp_path):
    s = RS.ReviewStore(str(tmp_path / "review.sqlite"))
    yield s
    s.close()


# ------------------------------------------------------------------------------------------------ the store
def test_schema_is_versioned_and_reopening_is_a_no_op(tmp_path):
    p = str(tmp_path / "r.sqlite")
    with RS.open_store(p) as s:
        assert s.version() == RS.SCHEMA_VERSION == len(RS.MIGRATIONS)
        s.upsert_event(ev(1))
    with RS.open_store(p) as s:
        assert s.version() == RS.SCHEMA_VERSION and s.query()["total"] == 1


def test_a_newer_database_is_refused_and_left_alone(tmp_path):
    p = str(tmp_path / "r.sqlite")
    db = sqlite3.connect(p)
    db.execute("PRAGMA user_version = 99")
    db.execute("CREATE TABLE keep(x)")
    db.commit()
    db.close()
    with pytest.raises(RS.StoreError, match="refusing"):
        RS.ReviewStore(p)
    db = sqlite3.connect(p)
    assert db.execute("PRAGMA user_version").fetchone()[0] == 99
    assert [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")] == ["keep"]


def _v1_database(p: str) -> None:
    """A database as the first release wrote it (schema 1) with one reviewed event."""
    db = sqlite3.connect(p)
    for stmt in filter(None, (x.strip() for x in RS.MIGRATIONS[0].split(";"))):
        db.execute(stmt)
    db.execute("PRAGMA user_version = 1")
    db.execute("INSERT INTO events (ukey, run, seq, event_id, verdict, note) VALUES ('run1|abcd1234|e1', 'run1', 's', 'e1', 'real', 'keep me')")
    db.commit()
    db.close()


def test_migration_runs_the_missing_steps_in_order(tmp_path, monkeypatch):
    p = str(tmp_path / "r.sqlite")
    _v1_database(p)
    monkeypatch.setattr(RS, "MIGRATIONS", (*RS.MIGRATIONS, "ALTER TABLE events ADD COLUMN extra TEXT"))
    newest = RS.SCHEMA_VERSION + 1
    monkeypatch.setattr(RS, "SCHEMA_VERSION", newest)
    with RS.open_store(p) as s:
        assert s.version() == newest
        r = s.query()["rows"][0]
        assert r["verdict"] == "real" and r["note"] == "keep me" and "extra" in r
        assert "profile_key8" in [c[0] for c in s.db.execute("SELECT * FROM recordings").description]     # step 1 -> 2 ran too


def test_an_interrupted_migration_leaves_no_half_schema_and_can_be_reopened(tmp_path, monkeypatch):
    """DDL is not transactional by default in sqlite3: a failure in step 1's third statement used to leave two tables and version 0."""
    p = str(tmp_path / "r.sqlite")
    monkeypatch.setattr(RS, "MIGRATIONS", ("CREATE TABLE a (x); CREATE TABLE b (x); CREATE TABLE c (", "unused"))
    with pytest.raises(sqlite3.Error):
        RS.ReviewStore(p)
    db = sqlite3.connect(p)
    assert db.execute("PRAGMA user_version").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0] == 0     # rolled back, not half done
    db.close()
    monkeypatch.undo()
    with RS.open_store(p) as s:                                                                             # reopening just works
        assert s.version() == RS.SCHEMA_VERSION


def test_a_version_1_database_is_upgraded_with_its_verdicts(tmp_path):
    p = str(tmp_path / "r.sqlite")
    _v1_database(p)
    with RS.open_store(p) as s:
        assert s.version() == RS.SCHEMA_VERSION
        row = s.event("run1|abcd1234|e1")
        assert row is not None and row["note"] == "keep me"


def test_upsert_is_idempotent_and_never_touches_the_review(store):
    k = store.upsert_event(ev(1))
    store.set_review(k, "false", "spray ghost")
    again = store.upsert_event(ev(1, ttc_s=0.4, triage="surrogate_sensitive", clip_path="x/clip.html"))
    assert again == k and store.query()["total"] == 1
    r = store.event(k)
    assert (r["ttc_s"], r["triage"], r["clip_path"]) == (0.4, "surrogate_sensitive", "x/clip.html")   # machine columns follow
    assert (r["verdict"], r["note"]) == ("false", "spray ghost") and r["reviewed_at"]                  # the review does not
    assert r["created_at"]


def test_verdict_and_note_validation_and_persistence(tmp_path):
    p = str(tmp_path / "r.sqlite")
    with RS.open_store(p) as s:
        k = s.upsert_event(ev(1))
        with pytest.raises(RS.StoreError, match="verdict"):
            s.set_review(k, "maybe")
        with pytest.raises(RS.StoreError, match="note"):
            s.set_review(k, None, "x" * 3000)
        with pytest.raises(KeyError):
            s.set_review("nope", "real")
        assert s.set_review(k, "unsure")["verdict"] == "unsure"
        assert s.set_review(k, None, "check the radar")["verdict"] == "unsure"                # a note alone keeps the verdict
        assert s.set_review(k, "")["reviewed_at"] != ""                                        # note still there
        assert s.set_review(k, "", "")["reviewed_at"] == ""                                    # cleared completely
        s.set_review(k, "real", "x")
    with RS.open_store(p) as s:                                                                # persisted, not session state
        row = s.event(k)
        assert row is not None and (row["verdict"], row["note"]) == ("real", "x")


def test_bad_values_are_bound_not_interpolated(store):
    store.upsert_event(ev(1, target_class="x'; DROP TABLE events; --"))
    assert store.query({"target_class": "x'; DROP TABLE events; --"})["total"] == 1
    assert store.query(text="'; DROP")["total"] == 1
    for bad in ({"nope": "1"}, {"ttc_s__min": "abc"}, {"stage__min": "1"}, {"run__zz": "1"}):
        with pytest.raises((RS.StoreError, ValueError)):
            store.query(bad)
    with pytest.raises(RS.StoreError, match="sort"):
        store.query(sort="ttc_s; DROP TABLE events")
    assert store.query()["total"] == 1


def test_filters_sort_paging_facets(store):
    for i in range(10):
        store.upsert_event(ev(i, night="2026-01-02" if i < 4 else "2026-01-01", stage="full" if i % 5 == 0 else "partial",
                              triage="real_critical" if i == 3 else "prediction_error"))
    assert store.query()["total"] == 10
    r = store.query({"night": "2026-01-02"}, sort="t_start_s", desc=False, limit=3, offset=1)
    assert r["total"] == 4 and [x["event_id"] for x in r["rows"]] == ["seq_0001:1", "seq_0001:2", "seq_0001:3"]
    assert store.query({"stage": ["full"], "ttc_s__max": "1.0"})["total"] == 1                    # i = 0 only (ttc 1.0)
    assert store.query({"ttc_s__min": 1.5, "ttc_s__max": 1.7})["total"] == 3
    assert store.query({"triage": "real_critical", "stage": "partial"})["total"] == 1
    assert store.query(limit=10_000)["rows"].__len__() == 10 and RS.PAGE_MAX == 500
    f = store.facets({"stage": "full"})
    assert {x["value"]: x["n"] for x in f["stage"]} == {"full": 2, "partial": 8}                   # a facet ignores its own filter
    assert {x["value"]: x["n"] for x in f["triage"]} == {"prediction_error": 2}                    # the others follow it
    assert store.keys({"night": "2026-01-02"}, sort="t_start_s", desc=False) == [RS.ukey(f"run{i % 2}", "abcd1234", f"seq_0001:{i}") for i in range(4)]
    assert store.cause_counts()[0] == {"cause": "MI-02", "n": 10}


def test_csv_export_is_the_filtered_table_with_a_formula_guard(store):
    store.upsert_event(ev(1, target_class="=cmd|' /c calc'!A0", night="n1"))
    store.upsert_event(ev(2, night="n2"))
    raw = store.export_csv({"night": "n1"}).decode("utf-8")
    assert raw.count("\r\n") == 2
    rows = list(csv.DictReader(io.StringIO(raw)))
    assert len(rows) == 1 and rows[0]["target_class"].startswith("'=") and "ukey" not in rows[0]
    assert len(list(csv.DictReader(io.StringIO(store.export_csv().decode("utf-8"))))) == 2


def test_per_night_does_not_mix_profiles_and_counts_a_recording_of_two_batches_once(store):
    for batch in ("b1", "b2"):                                                                      # the same recording re-run in a second batch
        store.upsert_recording({"batch": batch, "night": "n1", "recording": "a", "run": f"run_{batch}", "status": "done", "hours": 2.0, "km": 50.0,
                                "known_negative": 1, "profile_key8": "abcd1234"})
    store.upsert_recording({"batch": "b3", "night": "n1", "recording": "a", "run": "run_b3", "status": "done", "hours": 2.0, "km": 50.0,
                            "known_negative": 1, "profile_key8": "other999"})                      # same recording, other profile, ingested LAST
    for i, run in enumerate(("run_b1", "run_b2")):
        store.upsert_event(ev(i, run=run, night="n1"))                                               # 1 event per batch run
    store.upsert_event(ev(7, run="run_b3", night="n1", profile_key8="other999"))
    store.upsert_event(ev(8, run="run_b3", night="n1", profile_key8="other999"))
    mine = store.per_night("abcd1234")[0]
    assert (mine["hours"], mine["km"], mine["recordings"], mine["events"]) == (2.0, 50.0, 1, 1)    # hours counted once; only the latest run's event
    other = store.per_night("other999")[0]
    assert (other["hours"], other["events"]) == (2.0, 2)
    assert store.per_night()[0]["profile_key8"] == "other999"                                       # default: the profile of the latest ingest
    assert store.per_night("nothing") == []


def test_a_stale_event_is_pruned_on_re_report_and_the_verdict_of_a_survivor_stays(store):
    ks = [store.upsert_event(ev(i, run="run0")) for i in (1, 2, 3)]
    store.upsert_event(ev(9, run="run1"))                                                           # another run: untouched
    store.upsert_event(ev(5, run="run0", profile_key8="other999"))                                  # another profile of the same run: untouched
    store.set_review(ks[0], "real", "n")
    assert store.prune_run("run0", "abcd1234", ks[:1]) == {"deleted": 2, "stale": 0}
    assert [r["ukey"] for r in store.query({"run": "run0", "profile_key8": "abcd1234"})["rows"]] == ks[:1]
    assert store.event(ks[0])["verdict"] == "real" and store.query()["total"] == 3
    assert store.prune_run("run0", "abcd1234", []) == {"stale": 1, "deleted": 0} and store.query()["total"] == 2     # reviewed: kept as stale


def _track_ev(i: int, **kw):
    return ev(i, t_end_s=float(i) + 2.0, target_track_id=7, **kw)


def test_a_reviewed_event_that_disappears_is_marked_stale_and_keeps_its_verdict(store):
    a, b = (store.upsert_event(_track_ev(i, run="run0")) for i in (1, 2))
    store.set_review(a, "real", "mine")
    assert store.prune_run("run0", "abcd1234", [b]) == {"deleted": 0, "stale": 1}
    assert [r["ukey"] for r in store.query()["rows"]] == [b]                                          # hidden from the default view
    row = store.event(a)
    assert row is not None and row["stale"] == 1 and row["verdict"] == "real" and row["note"] == "mine"
    assert [r["ukey"] for r in store.query({"stale": "1"})["rows"]] == [a]
    assert {f["value"]: f["n"] for f in store.facets()["stale"]} == {0: 1, 1: 1}
    assert store.cause_counts() and sum(c["n"] for c in store.cause_counts()) == 1
    assert store.prune_run("run0", "abcd1234", [a, b])["stale"] == 0 and store.event(a)["stale"] == 0   # found again: back to normal


def test_prune_only_touches_the_covered_sequences(store):
    k1 = store.upsert_event(ev(1, run="run0", seq="seq_0001"))
    k3 = store.upsert_event(ev(3, run="run0", seq="seq_0003"))
    store.set_review(k1, "real")
    assert store.prune_run("run0", "abcd1234", [k3], ["seq_0003"]) == {"deleted": 0, "stale": 0}
    assert store.event(k1)["stale"] == 0 and store.query()["total"] == 2
    assert store.prune_run("run0", "abcd1234", [], ["seq_0001"]) == {"deleted": 0, "stale": 1}
    assert store.prune_run("run0", "abcd1234", [], []) == {"deleted": 0, "stale": 0}


def test_a_verdict_is_carried_to_the_new_event_of_the_same_track_and_window(store):
    old = store.upsert_event(_track_ev(1, run="run0"))
    store.set_review(old, "false", "ghost")
    store.prune_run("run0", "abcd1234", [])                                                           # the timing shifted: old id is gone
    new = store.upsert_event({**_track_ev(5, run="run0"), "t_start_s": 2.0, "t_end_s": 4.0})          # overlaps [1, 3], same track
    other = store.upsert_event({**_track_ev(6, run="run0"), "target_track_id": 99, "t_start_s": 2.0})
    assert store.carry_over("run0", "abcd1234", [new, other]) == 1
    got = store.event(new)
    assert got is not None and (got["verdict"], got["note"]) == ("false", "ghost")
    assert store.event(other)["verdict"] == "" and store.event(old)["superseded_by"] == new
    assert store.carry_over("run0", "abcd1234", [new, other]) == 0                                    # once


def test_migration_from_v3_adds_the_stale_columns_in_one_step(tmp_path):
    p = str(tmp_path / "v3.sqlite")
    db = sqlite3.connect(p)
    for step in RS.MIGRATIONS[:3]:
        for stmt in filter(None, (x.strip() for x in step.split(";"))):
            db.execute(stmt)
    db.execute("PRAGMA user_version = 3")
    db.execute("INSERT INTO events (ukey, run, seq, event_id, verdict) VALUES ('k', 'r', 's', 'e', 'real')")
    db.commit()
    db.close()
    with RS.open_store(p) as s:
        assert s.version() == RS.SCHEMA_VERSION == 4
        row = s.event("k")
        assert row is not None and row["stale"] == 0 and row["superseded_by"] == "" and row["verdict"] == "real" and row["target_track_id"] is None


def test_profiles_lists_name_and_key(store):
    store.upsert_event(ev(1, run="run0"))
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "a", "run": "run0", "status": "done", "known_negative": 1, "profile_key8": "abcd1234"})
    assert store.profiles() == [{"key8": "abcd1234", "name": "default", "recordings": 1, "last": store.profiles()[0]["last"]}]


def test_non_numeric_range_filters_are_store_errors_not_value_errors(store):
    for bad in ("abc", "nan", "1e999x"):
        with pytest.raises(RS.StoreError):
            store.query({"ttc_s__max": bad})
    assert store.query({"ttc_s__max": "5"})["total"] == 0


def test_per_night_rates_only_use_known_negative_recordings(store):
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "a", "run": "run0", "status": "done", "hours": 2.0, "km": 100.0, "known_negative": 1, "events": 2, "profile_key8": "abcd1234"})
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "b", "run": "run1", "status": "done", "hours": 8.0, "km": 1.0, "known_negative": 0, "events": 5, "profile_key8": "abcd1234"})
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "c", "status": "failed", "error": "boom"})
    k = store.upsert_event(ev(0, run="run0", night="n1"))
    store.upsert_event(ev(2, run="run0", night="n1"))
    store.upsert_event(ev(1, run="run1", night="n1"))                                              # not a known-negative recording
    n = store.per_night()[0]
    assert (n["hours"], n["events"], n["per_hour"], n["per_km"]) == (2.0, 2, 1.0, 0.02)
    store.set_review(k, "real")                                                                    # a real event is not a false activation
    assert store.per_night()[0]["per_hour"] == 0.5
    assert store.batches()[0]["failed"] == 1


# ------------------------------------------------------------------------------------------------ batch report
def test_batch_report_lists_failures_rates_and_escapes(store, tmp_path):
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "good", "run": "r", "status": "done", "hours": 1.0, "km": 40.0, "known_negative": 1, "events": 1})
    store.upsert_recording({"batch": "b1", "night": "n1", "recording": "<b>bad</b>", "status": "failed", "error": "<script>x</script> exit 3"})
    store.upsert_event(ev(1, target_class="<img src=x onerror=1>", note=None))
    doc = BR.batch_document(store, "b1")
    assert doc["recordings"] == {"total": 2, "done": 1, "failed": 1, "known_negative": 1, "not_tested": 0}
    assert doc["known_negative_exposure"]["per_hour"]["rate"] == 1.0 and doc["known_negative_exposure"]["per_hour"]["hi"] > 1.0
    assert doc["failed_recordings"][0]["error"].startswith("<script>")
    html = BR.render_html(doc)
    assert "<script>" not in html and "&lt;script&gt;" in html and "<img src=x" not in html
    assert "surrogate AEB (gtdebug), not the production AEB" in html
    paths = BR.write_batch_report(store, "b1", str(tmp_path))
    assert set(paths) == {"batch.html", "batch.csv", "batch.json"} and all(os.path.isfile(p) for p in paths.values())
    with pytest.raises(KeyError):
        BR.batch_document(store, "nope")


# ------------------------------------------------------------------------------------------------ the extension
class Srv:
    def __init__(self, tmp_path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir(exist_ok=True)
        self.root = tmp_path / "aeb"
        self.srv = make_server(App(str(runs), str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def call(self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, str]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        ct = r.getheader("Content-Type") or ""
        c.close()
        return r.status, (json.loads(raw) if "json" in ct and raw else raw), ct

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def srv(tmp_path):
    s = Srv(tmp_path)
    yield s
    s.close()


def _fill(srv: Srv, n: int = 5) -> None:
    with RS.open_store(str(srv.root / "review.sqlite")) as st:
        for i in range(n):
            st.upsert_event(ev(i))
    d = srv.root / "clips" / "run0" / "abcd1234_ev0"
    d.mkdir(parents=True)
    (d / "clip.html").write_bytes(b"<html>clip</html>")
    (d / "thumb.jpg").write_bytes(b"\xff\xd8thumb")
    (srv.root / "secret.txt").write_text("secret")
    (srv.root / "clips" / "run0" / "notes.txt").write_text("not a clip file")


def test_without_a_store_every_get_is_empty_and_nothing_is_created(srv):
    for path in ("events", "keys", "facets", "nights"):
        st, doc, _ = srv.call("GET", f"/api/x/aeb_review/{path}")
        assert st == 200 and doc["store"] is False
    assert srv.call("GET", "/api/x/aeb_review/export")[0] == 200
    assert not (srv.root / "review.sqlite").exists()
    assert srv.call("POST", "/api/x/aeb_review/verdict", {"key": "x", "verdict": "real"})[0] == 404


def test_events_facets_keys_nights_and_export(srv):
    _fill(srv)
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/events?stage=partial&sort=t_start_s&desc=0&limit=2&offset=1")
    assert st == 200 and doc["total"] == 5 and [r["event_id"] for r in doc["rows"]] == ["seq_0001:1", "seq_0001:2"]
    assert doc["label"].startswith("surrogate AEB")
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/events?verdict=unreviewed&ttc_s__max=1.2")
    assert doc["total"] == 3
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/keys?sort=t_start_s&desc=0")
    assert len(doc["keys"]) == 5 and doc["keys"][0].endswith("|seq_0001:0")
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/facets?triage=prediction_error")
    assert {x["value"] for x in doc["facets"]["night"]} == {"2026-01-01"} and doc["causes"][0]["cause"] == "MI-02"
    assert srv.call("GET", "/api/x/aeb_review/nights")[0] == 200
    st, raw, ct = srv.call("GET", "/api/x/aeb_review/export?run=run0")
    assert st == 200 and ct.startswith("text/csv") and raw.decode().count("\r\n") == 4          # header + 3 rows of run0
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/events?nope=1")
    assert st == 400 and doc["error"]["code"]
    assert srv.call("GET", "/api/x/aeb_review/events?limit=abc")[0] == 400
    assert srv.call("GET", "/api/x/aeb_review/events?sort=x;drop")[0] == 400


def test_verdict_is_persisted_by_the_post(srv):
    _fill(srv, 2)
    key = srv.call("GET", "/api/x/aeb_review/keys")[1]["keys"][0]
    st, doc, _ = srv.call("POST", "/api/x/aeb_review/verdict", {"key": key, "verdict": "false", "note": "ghost car"})
    assert st == 200 and doc["row"]["verdict"] == "false" and doc["row"]["reviewed_at"]
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/events?verdict=false")
    assert doc["total"] == 1 and doc["rows"][0]["note"] == "ghost car"
    for bad in ({"key": key, "verdict": "perhaps"}, {"verdict": "real"}, {"key": key, "note": 5}, {"key": key, "note": "x" * 5000}):
        assert srv.call("POST", "/api/x/aeb_review/verdict", bad)[0] == 400
    assert srv.call("POST", "/api/x/aeb_review/verdict", {"key": "no|such|key", "verdict": "real"})[0] == 404
    assert srv.call("POST", "/api/x/aeb_review/nothing", {})[0] == 404


def test_post_routes_refuse_another_origin_but_not_the_own_one_or_none(srv):
    """A page of another site in the same browser must not post verdicts (Origin check local to the aeb extensions)."""
    _fill(srv, 2)
    key = srv.call("GET", "/api/x/aeb_review/keys")[1]["keys"][0]
    own = f"http://127.0.0.1:{srv.port}"
    post = {"key": key, "verdict": "real"}
    for bad in ({"Origin": "http://attacker.example"}, {"Origin": "null"}, {"Origin": f"http://localhost:{srv.port}x"}, {"Origin": own, "Sec-Fetch-Site": "cross-site"},
                {"Host": "attacker.example"}):
        st, _doc, _ = srv.call("POST", "/api/x/aeb_review/verdict", post, bad)
        assert st == 403, bad
    assert srv.call("GET", "/api/x/aeb_review/events")[1]["rows"][0]["verdict"] == ""             # nothing was written
    assert srv.call("POST", "/api/x/aeb_review/verdict", post, {"Origin": own})[0] == 200
    assert srv.call("POST", "/api/x/aeb_review/verdict", {**post, "verdict": "false"})[0] == 200  # no Origin: curl, scripts
    assert srv.call("GET", "/api/x/aeb_review/events", None, {"Origin": "http://attacker.example"})[0] == 200      # reads are not affected here


@pytest.mark.parametrize("sent", [11, 5], ids=["late_body", "body_never_complete"])
def test_a_refusal_reaches_the_client_when_the_body_comes_late(srv, sent):
    """The server answers 403 before it reads the body; closing with unread bytes would reset the connection and hide the answer."""
    body = b'{"key":"x"}'
    with socket.create_connection(("127.0.0.1", srv.port), timeout=10) as s:
        s.sendall(b"POST /api/x/aeb_review/verdict HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nOrigin: http://attacker.example\r\nContent-Length: %d\r\n\r\n"
                  % (srv.port, len(body)))
        time.sleep(0.2)
        s.sendall(body[:sent])
        t0 = time.monotonic()
        got = b""
        while part := s.recv(4096):
            got += part
        assert got.startswith(b"HTTP/1.1 403") and time.monotonic() - t0 < 5.0        # an incomplete body holds the connection about 1 s, not longer


def test_the_aeb_screen_post_has_the_same_origin_check(srv):
    st, _doc, _ = srv.call("POST", "/api/x/aeb/screen", {"runs": ["x"]}, {"Origin": "http://attacker.example"})
    assert st == 403
    st, _doc, _ = srv.call("POST", "/api/x/aeb/screen", {"runs": ["no_such_run"]}, {"Origin": f"http://127.0.0.1:{srv.port}"})
    assert st in (400, 404)                                                                       # past the guard: the normal "no such run"


def test_clip_files_are_served_only_from_the_clip_folder(srv):
    _fill(srv)
    st, body, ct = srv.call("GET", "/api/x/aeb_review/clips/run0/abcd1234_ev0/clip.html")
    assert (st, body) == (200, b"<html>clip</html>") and ct.startswith("text/html")
    st, body, ct = srv.call("GET", "/api/x/aeb_review/clips/run0/abcd1234_ev0/thumb.jpg")
    assert st == 200 and ct == "image/jpeg"
    assert srv.call("GET", "/api/x/aeb_review/clips/run0/notes.txt")[0] == 404                   # not one of the clip file names
    assert srv.call("GET", "/api/x/aeb_review/clips/run0/abcd1234_ev0/missing.html")[0] == 404
    for evil in ("../secret.txt", "run0/../../secret.txt", "run0/%2e%2e/%2e%2e/secret.txt", "run0/abcd1234_ev0/..%2f..%2f..%2fsecret.txt",
                 "%2e%2e%2f%2e%2e%2fsecret.txt", "..%5c..%5csecret.txt", "C:/Windows/win.ini", "/etc/passwd"):
        st, body, _ = srv.call("GET", f"/api/x/aeb_review/clips/{evil}")
        assert st in (400, 403, 404) and body != b"secret", evil
    assert srv.call("GET", "/api/x/aeb_review/clips/run0/abcd1234_ev0/clip.json")[0] == 404     # allowed name, no such file


def test_the_workbench_works_with_aeb_review_off_or_broken(monkeypatch, clean_ext, tmp_path):
    helpers.switch_off_plugins(monkeypatch, "app.aeb_review")
    s = Srv(tmp_path)
    try:
        st, doc, _ = s.call("GET", "/api/x")
        assert st == 200 and "aeb_review" not in {e["name"] for e in doc["extensions"]}
        assert s.call("GET", "/api/x/aeb_review/events")[0] == 404
        assert s.call("GET", "/api/x/aeb/profiles")[0] == 200                                    # the AEB report extension is independent
    finally:
        s.close()


def test_a_broken_aeb_review_module_breaks_nothing_else(monkeypatch, clean_ext, tmp_path):
    real = importlib.import_module

    def boom(name, *a, **k):
        if name.endswith(".aeb_review"):
            raise RuntimeError("simulated broken review module")
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", boom)
    s = Srv(tmp_path)
    try:
        _st, doc, _ = s.call("GET", "/api/x")
        by = {e["name"]: e for e in doc["extensions"]}
        assert by["aeb_review"]["loaded"] is False and by["aeb"]["loaded"] and by["launcher"]["loaded"]
        assert s.call("GET", "/api/x/aeb_review/events")[0] == 404
        assert s.call("GET", "/api/x/aeb/profiles")[0] == 200
    finally:
        s.close()


def test_a_corrupt_database_is_a_json_error_not_a_crash(srv):
    srv.root.mkdir(parents=True, exist_ok=True)
    (srv.root / "review.sqlite").write_bytes(b"this is not sqlite" * 50)
    st, doc, _ = srv.call("GET", "/api/x/aeb_review/events")
    assert 400 <= st < 500 and "error" in doc
    assert srv.call("GET", "/api/x/launcher/configs")[0] == 200
