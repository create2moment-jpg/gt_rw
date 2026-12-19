"""AEB surrogate, screening layer: per-sequence merge, background jobs (AebSpec / AebScreenSpec), screening aggregate with
Poisson intervals, review queue (CSV + workbench session), BEV overlay / timeline, the HTTP extension (/api/x/aeb) and the CLI
tools/aeb/aeb_screen.py. Runs are the synthetic scenarios of tools/synth/aeb_scenarios.py (no ground truth) and a two-sequence
GT fixture; the bundles are never written."""
from __future__ import annotations

import csv
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import aeb_helpers as H
import aeb_scenarios as AS
import helpers
import pytest
from fixture_cache import fixture_runs
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import overlay as OV
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb import screen as SC
from gtdebug_backend.jobs import JobManager, manager, set_manager
from gtdebug_backend.jobs import kinds as K
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import NotFound, Store

WS = helpers.WS
DEF = PM.load_profile("default")
NONE = EX.parse_setting("none")
TWO_SEQ = dict(seed=7, variant="b", n_seq=2, n_frames=16, images=False, quiet=True)


@pytest.fixture(scope="module")
def scen_dir() -> str:
    return fixture_runs({}, extra=H.build_scenarios, tag="aeb_scenarios_v1")


@pytest.fixture(scope="module")
def two_seq_dir() -> str:
    return fixture_runs({"jobs_a": TWO_SEQ})


@pytest.fixture()
def tier(tmp_path):
    PS.reset()
    PS.configure(str(tmp_path / "cache"))
    prev = set_manager(JobManager(concurrent=2, register=False))
    yield
    set_manager(prev)
    PS.reset()


def _dump(d) -> str:
    return json.dumps(d, sort_keys=True)


# ------------------------------------------------------------------------------------------------ merge
def test_merge_parts_equals_the_direct_report(two_seq_dir):
    run = Store(two_seq_dir).get("jobs_a")
    seqs = list(run.seq_frames)
    assert len(seqs) == 2
    direct = RP.run_report(run, DEF, run_setting=NONE, gt="off")
    parts = [RP.run_report(run, DEF, run_setting=NONE, gt="off", seqs=[q]) for q in seqs]
    assert _dump(RP.merge_parts(run, DEF, parts, seqs, "off", None)) == _dump(direct)
    with pytest.raises(ValueError):
        RP.merge_parts(run, DEF, parts[:1], seqs, "off", None)


# ------------------------------------------------------------------------------------------------ jobs
def test_aeb_job_equals_report_and_is_cached(scen_dir, tier):
    run = Store(scen_dir).get("aeb_known_negative_vegetation_ped")
    sig = K.run_signature(run)
    spec = K.AebSpec(run, DEF, NONE, [], None, "auto")
    out = manager().serve(spec, wait_s=60.0)
    assert out.done
    direct = RP.run_report(run, DEF, run_setting=NONE, rules=[], run_signature=sig)
    assert _dump(out.value) == _dump(direct) and out.value["summary"]["known_negative"]["false_activations"] == 1
    again = K.AebSpec(run, DEF, NONE, [], None, "auto")
    assert again.key == spec.key and again.units[0].id == "seq_0001"
    # the key depends on the profile, the expectation and the GT mode
    assert K.AebSpec(run, PM.load_profile("gated"), NONE, [], None, "auto").key != spec.key
    assert K.AebSpec(run, DEF, EX.parse_setting("unknown"), [], None, "auto").key != spec.key
    assert K.AebSpec(run, DEF, NONE, [], None, "off").key != spec.key
    assert K.run_signature(run) == sig            # the bundle was not touched


def test_screen_job_aggregates_and_reports_runs(scen_dir, tier):
    names = ["aeb_known_negative_clean", "aeb_known_negative_spray_ghost", "aeb_known_negative_vegetation_ped",
             "aeb_known_negative_yaw_flip"]
    store = Store(scen_dir)
    spec = K.AebScreenSpec(store, names, DEF, NONE, [], "auto", "none")
    out = manager().serve(spec, wait_s=120.0)
    assert out.done
    doc = out.value
    assert doc["schema"] == SC.SCREEN_SCHEMA and doc["runs"] == 4 and doc["errors"] == []
    kn = doc["summary"]["known_negative"]
    assert kn["sequences"] == 4 and kn["false_activations"] == 3
    assert kn["per_hour"]["rate"] > 0 and kn["per_hour"]["lo"] < kn["per_hour"]["rate"] < kn["per_hour"]["hi"]
    assert doc["summary"]["by_category"] and doc["queue_total"] == 3
    assert "surrogate" in doc["label"]
    with pytest.raises(NotFound):
        K.AebScreenSpec(store, ["nope"], DEF, NONE, [], "auto", "none")


def _runs_with_a_malformed_bundle(scen_dir: str, tmp_path) -> str:
    """A runs dir with one good scenario and a copy whose frames hold ``"velocity": [null, null]`` (a TypeError deep in the run input)."""
    dst = tmp_path / "runs"
    shutil.copytree(os.path.join(scen_dir, "aeb_known_negative_clean"), dst / "good")
    shutil.copytree(os.path.join(scen_dir, "aeb_known_negative_clean"), dst / "broken")
    for f in (dst / "broken" / "frames").rglob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr["ego_motion"] = {"velocity": [None, None], "yaw_rate": 0.0}      # schema-valid, but float(None) is a TypeError in the run input
        f.write_text(json.dumps(fr), encoding="utf-8")
    return str(dst)


def test_screen_job_isolates_any_exception_of_a_run(scen_dir, tier, tmp_path):
    runs = _runs_with_a_malformed_bundle(scen_dir, tmp_path)
    spec = K.AebScreenSpec(Store(runs), ["broken", "good"], DEF, NONE, [], "auto", "none")
    out = manager().serve(spec, wait_s=120.0)
    assert out.done, out
    assert [e["run"] for e in out.value["errors"]] == ["broken"] and "TypeError" in out.value["errors"][0]["error"]
    assert out.value["runs"] == 1                                              # the good run was still screened


def test_cli_screening_a_malformed_run_reports_it_and_continues(scen_dir, tmp_path):
    runs = _runs_with_a_malformed_bundle(scen_dir, tmp_path)
    r = _cli("broken", "good", "--runs-dir", runs, "--expect", "none", "--out", str(tmp_path / "out"), "--name", "t")
    assert "Traceback" not in r.stderr, r.stderr
    line = next((x for x in r.stdout.splitlines() if x.startswith("GTDEBUG_AEB_SCREEN ")), "")
    assert line and json.loads(line.split(" ", 1)[1])["runs"] == 1


def test_screen_zero_events_uses_the_rule_of_three(scen_dir):
    run = Store(scen_dir).get("aeb_known_negative_clean")
    doc = SC.screen_document([RP.run_report(run, DEF, run_setting=NONE)], expect="none")
    kn = doc["summary"]["known_negative"]
    assert kn["false_activations"] == 0 and kn["per_hour"]["rate"] == 0.0
    assert kn["per_hour"]["hi"] == pytest.approx(3.0 / kn["hours"], rel=0.05)
    assert kn["per_km"]["hi"] == pytest.approx(3.0 / kn["km"], rel=0.05)
    assert doc["queue"] == [] and "None." in SC.render_markdown(doc)
    assert SC.session_document(doc, "t")["bookmarks"] == []


# ------------------------------------------------------------------------------------------------ queue and exports
def _screen_all(scen_dir) -> dict:
    store = Store(scen_dir)
    reps = [RP.run_report(store.get(f"aeb_{n}"), DEF, run_setting=EX.Expectation(
        AS.SCENARIOS[n]["expect"]["kind"], AS.SCENARIOS[n]["expect"].get("t0_s"), AS.SCENARIOS[n]["expect"].get("t1_s"),
        source="run")) for n in sorted(AS.SCENARIOS)]
    return SC.screen_document(reps, [{"run": "broken", "error": "ValueError: x"}], expect="scenario expectations")


def test_review_queue_order_exports_and_label(scen_dir):
    doc = _screen_all(scen_dir)
    q = doc["queue"]
    assert q and [r["rank"] for r in q] == list(range(1, len(q) + 1))
    rank = ["none", "fcw", "partial", "full"]
    keys = [(-rank.index(r["peak_stage"]), r["min_ttc_s"] is None, r["min_ttc_s"] or 0.0) for r in q]
    assert keys == sorted(keys)
    # matched activations of positive scenarios are not review items; unexpected ones are
    assert all(r["run"] != "aeb_cut_in" for r in q)
    assert doc["errors"] == [{"run": "broken", "error": "ValueError: x"}]
    md = SC.render_markdown(doc)
    assert "surrogate AEB (gtdebug), not the production AEB" in md and "ERROR: ValueError" in md
    rows = list(csv.reader(io.StringIO(SC.queue_csv(doc).decode("utf-8"))))
    assert rows[0] == SC.QUEUE_COLUMNS and len(rows) == len(q) + 1
    ses = SC.session_document(doc, "2026-12-19T00:00:00Z", limit=2)
    assert ses["schema"] == "gtdebug.session" and ses["schema_version"] == "1.0.0" and len(ses["bookmarks"]) == 2
    b0 = ses["bookmarks"][0]
    assert {"run", "seq", "frame", "det", "query", "track", "tab", "note", "created"} <= set(b0)
    assert b0["run"] == q[0]["run"] and b0["frame"] == q[0]["peak_frame"] and "surrogate" in b0["note"]
    assert json.loads(json.dumps(ses)) == ses


def QUEUE_COL(name: str) -> int:
    return SC.QUEUE_COLUMNS.index(name)


def test_csv_formula_guard_and_html_escape(scen_dir):
    doc = _screen_all(scen_dir)
    doc["queue"][0]["class"] = "=cmd|' /C calc'!A0"
    doc["queue"][0]["run"] = "<script>alert(1)</script>"
    rows = list(csv.reader(io.StringIO(SC.queue_csv(doc).decode("utf-8"))))
    assert rows[1][QUEUE_COL("class")].startswith("'=") and rows[1][QUEUE_COL("run")] == "<script>alert(1)</script>"
    page = SC.render_html(doc)
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_screening_is_deterministic(scen_dir):
    assert _dump(_screen_all(scen_dir)) == _dump(_screen_all(scen_dir))


# ------------------------------------------------------------------------------------------------ overlay / timeline
def test_overlay_and_timeline_of_an_activation(scen_dir):
    run = Store(scen_dir).get("aeb_stationary_lead")
    sim = OV.simulate(run, "seq_0001", DEF)
    ev = sim.res.events[0]
    ov = OV.frame_overlay(sim, ev.peak_index, DEF, run.key)
    assert ov["decision"]["stage"] in ("partial", "full") and ov["label"].startswith("surrogate")
    poly = ov["corridor"]["polygon"]
    assert len(poly) > 10 and all(len(p) == 2 for p in poly)
    tgt = [o for o in ov["objects"] if o["is_target"]]
    assert len(tgt) == 1 and tgt[0]["ttc_s"] is not None and len(tgt[0]["predicted_path"]) == len(ov["ego_path"])
    assert ov["ego_path"][0] == [0.0, 0.0] and ov["ego_path"][-1][0] > 0
    json.dumps(ov)
    with pytest.raises(KeyError):
        OV.frame_overlay(sim, 10 ** 6, DEF)
    tl = OV.timeline(sim, DEF)
    n = len(tl["index"])
    assert n == len(sim.si.frames) and all(len(tl[k]) == n for k in ("t_s", "stage", "ttc_s", "ego_speed_m_s", "ax_m_s2"))
    assert tl["events"][0]["event_id"] == ev.event_id
    hb = OV.timeline(OV.simulate(Store(scen_dir).get("aeb_hard_brake_no_object"), "seq_0001", DEF), DEF)
    assert hb["hard_braking"] and hb["events"] == []


def test_arc_corridor_overlay_curves():
    ego = H.ego(10.0, 0.2)
    from gtdebug_backend.aeb import corridor as C
    poly = C.polygon(C.make_path(ego.speed_m_s, ego.yaw_rate_rad_s, DEF.corridor), DEF.corridor, DEF.ego)
    assert max(p[1] for p in poly) > 3.0         # bends to the left


# ------------------------------------------------------------------------------------------------ HTTP extension
class Api:
    def __init__(self, runs_dir: str, sessions: str) -> None:
        self.app = App(runs_dir, sessions, os.path.join(WS, "frontend"))
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method: str, path: str, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers={"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        data = r.read()
        ct = r.getheader("Content-Type") or ""
        c.close()
        return r.status, (json.loads(data or b"null") if "json" in ct else data.decode("utf-8")), ct

    def get_done(self, path: str, timeout: float = 120.0):
        """GET until the job answers 200 (a 202 carries the job to poll)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st, doc, ct = self.req("GET", path)
            if st != 202:
                return st, doc, ct
            time.sleep(0.1)
        raise AssertionError("job did not finish")

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def api(scen_dir, tier, tmp_path):
    a = Api(scen_dir, str(tmp_path / "sessions"))
    yield a
    a.close()


def test_http_profiles_and_report_formats(api):
    st, doc, _ = api.req("GET", "/api/x/aeb/profiles")
    assert st == 200 and {p["name"] for p in doc["profiles"]} >= {"default", "gated", "evaluator_corridor"}
    assert "surrogate" in doc["label"] and doc["expect"][0]["value"] == ""
    base = "/api/x/aeb/runs/aeb_known_negative_vegetation_ped/report?expect=none"
    st, first, _ = api.req("GET", base + "&wait=0&force=1")
    assert st in (200, 202)
    if st == 202:
        assert first["status"] == "pending" and first["job"]["kind"] == "aeb"
    st, rep, _ = api.get_done(base)
    assert st == 200 and rep["summary"]["known_negative"]["false_activations"] == 1 and "surrogate" in rep["label"]
    st, md, ct = api.req("GET", base + "&format=md")
    assert st == 200 and "text/markdown" in ct and "FALSE_ACTIVATION" in md
    st, csv_text, ct = api.req("GET", base + "&format=csv")
    assert st == 200 and "text/csv" in ct and csv_text.startswith("run,seq,")
    st, html_text, ct = api.req("GET", base + "&format=html")
    assert st == 200 and "text/html" in ct and "<script" not in html_text
    st, e, _ = api.req("GET", "/api/x/aeb/runs/aeb_known_negative_vegetation_ped/events/"
                              + rep["sequences"][0]["events"][0]["event_id"] + "?expect=none")
    assert st == 200 and e["event"]["card"]["links"]["queries"].startswith("#/queries?") and e["sequence"]["seq"] == "seq_0001"
    assert api.req("GET", "/api/x/aeb/runs/aeb_known_negative_vegetation_ped/events/seq_0001:99999?expect=none")[0] == 404


def test_http_errors(api):
    for path, code in (("/api/x/aeb/runs/aeb_cut_in/report?profile=../x", 400), ("/api/x/aeb/runs/aeb_cut_in/report?profile=nope", 400),
                       ("/api/x/aeb/runs/aeb_cut_in/report?expect=maybe", 400), ("/api/x/aeb/runs/aeb_cut_in/report?format=pdf", 400),
                       ("/api/x/aeb/runs/aeb_cut_in/report?gt=2", 400), ("/api/x/aeb/runs/nope/report", 404),
                       ("/api/x/aeb/runs/aeb_cut_in/frames/seq_0001/xx", 400), ("/api/x/aeb/runs/aeb_cut_in/frames/seq_0001/99999", 404),
                       ("/api/x/aeb/runs/aeb_cut_in/frames/nope/1", 404), ("/api/x/aeb/nothing", 404)):
        assert api.req("GET", path)[0] == code, path
    assert api.req("POST", "/api/x/aeb/screen", {"runs": []})[0] == 400
    assert api.req("POST", "/api/x/aeb/screen", {"runs": ["aeb_cut_in"], "format": "pdf"})[0] == 400
    assert api.req("POST", "/api/x/aeb/screen", {"runs": ["nope"]})[0] == 404
    assert api.req("POST", "/api/x/aeb/other", {})[0] == 404


def test_http_frames_timeline_and_screen(api):
    st, tl, _ = api.req("GET", "/api/x/aeb/runs/aeb_stationary_lead/timeline/seq_0001")
    assert st == 200 and tl["events"] and tl["label"].startswith("surrogate")
    idx = tl["events"][0]["peak_index"]
    st, ov, _ = api.req("GET", f"/api/x/aeb/runs/aeb_stationary_lead/frames/seq_0001/{idx}")
    assert st == 200 and ov["decision"]["stage"] != "none" and ov["corridor"]["polygon"] and ov["objects"]
    body = {"runs": ["aeb_known_negative_clean", "aeb_known_negative_spray_ghost", "aeb_cut_in"], "expect": "none"}
    end = time.monotonic() + 120
    while True:
        st, doc, _ = api.req("POST", "/api/x/aeb/screen", {**body, "wait": 5})
        if st != 202 or time.monotonic() > end:
            break
        time.sleep(0.1)
    assert st == 200 and doc["runs"] == 3 and doc["summary"]["known_negative"]["false_activations"] >= 2
    assert doc["queue"][0]["peak_stage"] in ("partial", "full")
    st, csv_text, ct = api.req("POST", "/api/x/aeb/screen", {**body, "format": "csv"})
    assert st == 200 and "text/csv" in ct and csv_text.startswith("rank,run,")
    st, ses, _ = api.req("POST", "/api/x/aeb/screen", {**body, "format": "session"})
    assert st == 200 and ses["schema"] == "gtdebug.session" and ses["bookmarks"]


# ------------------------------------------------------------------------------------------------ CLI
def _cli(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-I", "-B", os.path.join(WS, "tools", "aeb", "aeb_screen.py"), *args],
                          capture_output=True, text=True, env=env, timeout=600, check=False)


def test_cli_screens_a_folder_and_writes_outputs(scen_dir, tmp_path):
    r = _cli("--folder", scen_dir, "--runs-dir", scen_dir, "--expect", "none", "--out", str(tmp_path), "--name", "t",
             "--fail-on-false")
    assert r.returncode == 1, r.stderr
    line = next(x for x in r.stdout.splitlines() if x.startswith("GTDEBUG_AEB_SCREEN "))
    info = json.loads(line.split(" ", 1)[1])
    assert info["runs"] == len(AS.SCENARIOS) and info["false_activations"] >= 3 and "surrogate" in info["label"]
    d = info["dir"]
    assert os.path.realpath(d).startswith(os.path.realpath(str(tmp_path)))
    for f in ("screen.json", "screen.md", "review_queue.csv", "review_session.json", "screen.html"):
        assert os.path.isfile(os.path.join(d, f)), f
    with open(os.path.join(d, "review_session.json"), encoding="utf-8") as fh:
        assert json.load(fh)["schema"] == "gtdebug.session"
    one = _cli("aeb_known_negative_clean", "aeb_cut_in", "--runs-dir", scen_dir, "--expect", "none", "--out", str(tmp_path),
               "--name", "t2")
    assert one.returncode in (0, 1), one.stderr


def test_cli_errors_and_bundle_protection(scen_dir, tmp_path):
    for args in ([], ["nope", "--runs-dir", scen_dir], ["aeb_cut_in", "--runs-dir", scen_dir, "--profile", "../x"],
                 ["aeb_cut_in", "--runs-dir", scen_dir, "--expect", "maybe"], ["--folder", str(tmp_path / "missing")]):
        r = _cli(*args, "--out", str(tmp_path))
        assert r.returncode == 2 and "aeb_screen:" in r.stderr and "Traceback" not in r.stderr, (args, r.stderr)
    inside = os.path.join(scen_dir, "aeb_cut_in", "x")
    r = _cli("aeb_cut_in", "--runs-dir", scen_dir, "--out", inside)
    assert r.returncode == 2 and not os.path.exists(inside)
