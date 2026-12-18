"""Flight recorder (W22, schema 1.4): synthetic recorder runs, events / windows / stats, the live tail of a run that
is being appended by the test, change detection of /api/runs without restart, graceful absence, the HTTP routes."""
import http.client
import itertools
import json
import os
import threading
import unittest

import recorder_synth as rs
from append_live import LiveReplay
from gtdebug_backend import recorder as R
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store
from helpers import WS, BundleBuilder, det, fixture_runs, gt, tmpdir

_runs: dict = {}


def recorder_runs() -> dict:
    """runs/rec (online profile, no GT, background standard), runs/rec_none (background none), runs/plain (no recorder);
    shared fixture cache (READ-ONLY)."""
    if not _runs:
        _runs["runs_dir"] = fixture_runs({
            "rec": dict(seed=31, variant="c", n_seq=1, n_frames=90, images=True, quiet=True, profile="online",
                        sensors=True, no_gt=True, recorder=True, recorder_opts={"pre": 6, "post": 6}),
            "rec_none": dict(seed=32, variant="c", n_seq=1, n_frames=70, images=False, quiet=True, profile="online",
                             sensors=True, no_gt=True, recorder=True,
                             recorder_opts={"pre": 5, "post": 5, "background": "none"})}, extra=_plain)
    return _runs


def _plain(runs: str) -> None:
    b = BundleBuilder(runs, "plain")
    for i in range(3):
        b.add_frame("s1", i, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)])
    b.write()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class SyntheticRecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = recorder_runs()["runs_dir"]
        cls.store = Store(cls.runs)
        cls.rn = cls.store.get("rec")

    def test_manifest_block_and_events(self):
        m = self.rn.manifest
        self.assertEqual(m["schema_version"], "1.4.0")
        rec = m["source"]["recorder"]
        for k in ("enabled", "pre", "post", "background", "max_mb", "triggers", "dropped_frames", "windows"):
            self.assertIn(k, rec)
        self.assertEqual([t["id"] for t in rec["triggers"]], rs.TRIGGER_IDS)
        ev = R.load_events(self.rn)
        self.assertTrue(ev["present"])
        self.assertGreater(len(ev["events"]), 3)
        self.assertEqual(rec["num_events"], len(ev["events"]))
        for e in ev["events"]:
            for k in ("event_id", "trigger", "seq_id", "index", "value", "threshold", "summary"):
                self.assertIn(k, e)
        self.assertEqual(rec["frames_simulated"], 90)
        self.assertEqual(self.rn.num_frames(), 90)   # background standard: every frame written

    def test_event_frames_full_and_windows_cover_events(self):
        ev = R.load_events(self.rn)["events"]
        wins = self.rn.manifest["source"]["recorder"]["windows"]
        for e in ev:
            fr = self.rn.frame(e["seq_id"], e["index"])
            self.assertEqual(fr["recorder"]["level"], "full")
            self.assertIn(e["event_id"], fr["recorder"]["events"])
            w = [w for w in wins if w["seq_id"] == e["seq_id"] and w["start"] <= e["index"] <= w["end"]]
            self.assertEqual(len(w), 1)
            self.assertIn(e["event_id"], w[0]["events"])
        # windows are merged: disjoint, not touching
        ws = sorted((w["start"], w["end"]) for w in wins)
        for (_a0, b0), (a1, _b1) in itertools.pairwise(ws):
            self.assertGreater(a1, b0 + 1)

    def test_background_frames_are_standard_level(self):
        lv = R.frame_levels(self.rn, R.windows(self.rn)["windows"])["seq_0001"]
        bg = [i for i, lvl in lv if lvl == "background"]
        full = [i for i, lvl in lv if lvl == "full"]
        self.assertTrue(bg and full)
        fr = self.rn.frame("seq_0001", bg[0])
        self.assertEqual(fr["recorder"]["level"], "background")
        self.assertTrue(all(c["image"] is None for c in fr["cameras"]))
        names = set(self.rn.idx("seq_0001", bg[0])["tensors"])
        self.assertTrue(names <= set(rs.STANDARD_TENSORS), names - set(rs.STANDARD_TENSORS))
        names_full = set(self.rn.idx("seq_0001", full[0])["tensors"])
        self.assertIn("q.layer.sample_point", names_full)
        self.assertIn("s0.radar.points", names_full)
        # frames.jsonl agrees with the windows and has counters 0..n-1; progress says finished
        rows = R.live_frames(self.rn)["rows"]
        self.assertEqual([r["n"] for r in rows], list(range(90)))
        by = {r["index"]: r["level"] for r in rows}
        self.assertEqual(dict(lv), by)
        self.assertEqual(R.progress(self.rn)["state"], "finished")

    def test_online_profile(self):
        p = self.rn.profile
        self.assertEqual([g["kind"] for g in p["slot_groups"]], ["radar", "learned", "memory"])
        self.assertEqual(self.rn.camera_ids, ["camera_fc1_0"])
        self.assertEqual([f["id"] for f in self.rn.model["feature_maps"]], ["camera_fc1_0_s8", "radar_bev_s8"])
        self.assertTrue(all(g == [] for g in (self.rn.frame("seq_0001", i)["gt"] for i in (0, 40))))
        ts = [f["timestamp_ns"] for f in self.rn.manifest["sequences"][0]["frames"][:3]]
        self.assertEqual(ts[1] - ts[0], round(1e9 / 15))   # 15 Hz

    def test_stats_and_derived_windows(self):
        st = R.stats(self.rn)
        self.assertTrue(st["available"])
        self.assertEqual(sum(t["count"] for t in st["triggers"]), st["num_events"])
        self.assertEqual(st["frames"]["full"] + st["frames"]["background"], 90)
        self.assertEqual(st["window_source"], "manifest")
        self.assertEqual({t["trigger"] for t in st["triggers"]}, set(rs.TRIGGER_IDS))   # all configured
        ev = R.load_events(self.rn)["events"]
        pre, post = self.rn.manifest["source"]["recorder"]["pre"], self.rn.manifest["source"]["recorder"]["post"]
        der = R.derive_windows(ev, pre, post, {"seq_0001": 89})
        man = self.rn.manifest["source"]["recorder"]["windows"]
        self.assertEqual([(w["seq_id"], w["start"], w["end"], w["events"]) for w in der],
                         [(w["seq_id"], w["start"], w["end"], w["events"]) for w in man])

    def test_background_none_drops_frames(self):
        run = self.store.get("rec_none")
        rec = run.manifest["source"]["recorder"]
        self.assertEqual(rec["background"], "none")
        self.assertGreater(rec["dropped_frames"], 0)
        self.assertEqual(run.num_frames() + rec["dropped_frames"], 70)
        lv = R.frame_levels(run, R.windows(run)["windows"])["seq_0001"]
        self.assertTrue(all(lvl == "full" for _, lvl in lv))
        st = R.stats(run)
        self.assertEqual(st["frames"]["dropped"], rec["dropped_frames"])

    def test_committed_run_has_every_trigger(self):
        path = os.path.join(WS, "artifacts", "runs", "synthetic_recorder")
        if not os.path.isfile(os.path.join(path, "manifest.json")):
            self.skipTest("artifacts/runs/synthetic_recorder not generated")
        run = Store(os.path.dirname(path)).get("synthetic_recorder")
        trig = {e["trigger"] for e in R.load_events(run)["events"]}
        self.assertEqual(trig, set(rs.TRIGGER_IDS))
        self.assertTrue(all(not s["gt"] for s in (run.frame("seq_0001", 0),)))
        planted = run.manifest["synthetic"]["recorder"]["planted"]
        ev = R.load_events(run)["events"]
        for p in planted:   # every planted anomaly is found by its trigger within a few frames
            hit = [e for e in ev if e["trigger"] == p["expected_trigger"] and e["seq_id"] == p["seq_id"]
                   and p["index"] <= e["index"] <= p["index"] + 12]
            self.assertTrue(hit, p)


class EventsFileTests(unittest.TestCase):
    def test_partial_and_invalid_lines(self):
        runs = os.path.join(tmpdir(), "runs")
        b = BundleBuilder(runs, "ev")
        for i in range(4):
            b.add_frame("s1", i, [], [det(0, 0, 0, 0.9, 10.0, 0.0)])
        b.write()
        with open(os.path.join(runs, "ev", "events.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"event_id": "e1", "trigger": "fp_burst", "seq_id": "s1", "index": 1, "value": 5,
                                "threshold": 4, "summary": "x"}) + "\n")
            f.write("not json\n")
            f.write(json.dumps({"trigger": "custom", "seq_id": "s1", "index": "2"}) + "\n")
            f.write(json.dumps({"event_id": "e1", "trigger": "custom", "seq_id": "s1", "index": 2}) + "\n")
            f.write(json.dumps({"event_id": "e9", "trigger": "custom", "seq_id": "s1", "index": 3})[:-5])   # partial
        run = Store(runs).get("ev")
        ev = R.load_events(run)
        self.assertEqual([e["event_id"] for e in ev["events"]], ["e1"])
        self.assertTrue(ev["partial_tail"])
        self.assertEqual(len(ev["problems"]), 3)
        W = R.windows(run, ev)
        self.assertEqual(W["source"], "derived")      # no recorder block: windows derived (pre = post = 15)
        self.assertEqual((W["windows"][0]["start"], W["windows"][0]["end"]), (0, 3))
        st = R.stats(run)
        self.assertTrue(st["available"])
        self.assertFalse(st["enabled"])
        self.assertEqual([t["trigger"] for t in st["triggers"]], ["fp_burst"])


class LiveTailTests(unittest.TestCase):
    """A run appended by the test (append_live.LiveReplay, manifest flushed every 10 frames) is followed via tail."""

    @classmethod
    def setUpClass(cls):
        src = os.path.join(recorder_runs()["runs_dir"], "rec")
        cls.runs = os.path.join(tmpdir(), "runs")
        cls.replay = LiveReplay(src, os.path.join(cls.runs, "live"), flush_every=10)
        cls.app = App(cls.runs, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_follow_a_run_being_written(self):
        rows0 = {r["run_id"] for r in self.get("/api/runs")}
        self.assertNotIn("live", rows0)
        self.replay.start()                         # new run directory: listed without a restart
        rows = {r["run_id"]: r for r in self.get("/api/runs")}
        self.assertEqual(rows["live"]["num_frames"], 0)
        for _ in range(7):
            self.replay.step()
        # manifest not flushed yet (every 10 frames): the tail finds the frame files on disk
        t = self.get("/api/x/recorder/runs/live/tail?since=0&events_since=0")
        self.assertEqual(t["frame_count"], 7)
        self.assertEqual(t["cursor_source"], "frames.jsonl")
        self.assertEqual(t["state"], "running")
        self.assertEqual([(f["seq_id"], f["index"]) for f in t["frames"]], [("seq_0001", i) for i in range(7)])
        fr = self.get("/api/runs/live/frames/seq_0001/6")          # readable through the core routes
        self.assertEqual(fr["index"], 6)
        self.assertEqual(self.get("/api/runs/live/manifest")["sequences"][0]["frames"][-1]["index"], 6)
        n_ev = t["event_count"]
        for _ in range(30):
            self.replay.step()
        t2 = self.get(f"/api/x/recorder/runs/live/tail?since=7&events_since={n_ev}")
        self.assertEqual(t2["frame_count"], 37)
        self.assertEqual([f["index"] for f in t2["frames"]], list(range(7, 37)))
        ev_all = R.load_events(Store(self.runs).get("live"))["events"]
        self.assertEqual(t2["event_count"], len(ev_all))
        self.assertEqual([e["event_id"] for e in t2["events"]], [e["event_id"] for e in ev_all[n_ev:]])
        self.assertGreater(len(ev_all), 0)
        self.assertEqual(t2["window_source"], "derived")           # windows only in the final manifest
        rows = {r["run_id"]: r for r in self.get("/api/runs")}
        self.assertEqual(rows["live"]["num_frames"], 37)           # manifest flush at 30 (new mtime) + frames on disk
        # a partial trailing event line is ignored until it is complete
        with open(os.path.join(self.runs, "live", "events.jsonl"), "a", encoding="utf-8") as f:
            f.write('{"event_id":"zz","trigger":"custom","seq_id":"seq_0001","index":36')
        t3 = self.get(f"/api/x/recorder/runs/live/tail?since=37&events_since={t2['event_count']}")
        self.assertEqual((t3["frames"], t3["events"], t3["partial_tail"]), ([], [], True))
        with open(os.path.join(self.runs, "live", "events.jsonl"), "a", encoding="utf-8") as f:
            f.write(',"value":1,"threshold":0,"summary":"late"}\n')
        t4 = self.get(f"/api/x/recorder/runs/live/tail?since=37&events_since={t2['event_count']}")
        self.assertEqual([e["event_id"] for e in t4["events"]], ["zz"])
        # cursor beyond the end (run rewritten) restarts
        t5 = self.get("/api/x/recorder/runs/live/tail?since=999&events_since=0")
        self.assertTrue(t5["reset"])
        self.assertEqual(len(t5["frames"]), 37)
        # finish: final manifest with windows
        while self.replay.step():
            pass
        self.replay.finish()
        t6 = self.get("/api/x/recorder/runs/live/tail?since=0&events_since=0")
        self.assertEqual(t6["state"], "finished")
        self.assertEqual(t6["frame_count"], 90)
        st = self.get("/api/x/recorder/runs/live/stats")
        self.assertEqual(st["window_source"], "manifest" if st["num_events"] == len(ev_all) else "derived")
        self.assertEqual(self.get("/api/x/recorder/runs")["runs"][-1]["run_id"], "live")


class RecorderRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = recorder_runs()["runs_dir"]
        cls.app = App(cls.runs, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_route_list_and_extension_registered(self):
        names = {e["name"]: e for e in self.get("/api/x")["extensions"]}
        self.assertTrue(names["recorder"]["loaded"], names["recorder"])
        self.assertIn("runs/{run}/tail", " ".join(self.get("/api/x/recorder")["routes"]))

    def test_events_filters(self):
        allv = self.get("/api/x/recorder/runs/rec/events")
        self.assertTrue(allv["available"])
        self.assertEqual(allv["matched"], allv["total"])
        trig = allv["events"][0]["trigger"]
        one = self.get(f"/api/x/recorder/runs/rec/events?trigger={trig}")
        self.assertEqual(one["matched"], allv["trigger_counts"][trig])
        self.assertTrue(all(e["trigger"] == trig for e in one["events"]))
        rng = self.get("/api/x/recorder/runs/rec/events?from=30&to=60")
        self.assertTrue(all(30 <= e["index"] <= 60 for e in rng["events"]))
        page = self.get("/api/x/recorder/runs/rec/events?limit=1&offset=1")
        self.assertEqual(page["events"], allv["events"][1:2])
        self.assertTrue(all("_n" not in e for e in allv["events"]))
        self.get("/api/x/recorder/runs/rec/events?limit=x", 400)
        self.get("/api/x/recorder/runs/rec/events?seq=nope", 404)

    def test_windows_stats_levels(self):
        w = self.get("/api/x/recorder/runs/rec/windows")
        self.assertEqual(w["source"], "manifest")
        self.assertTrue(all(x["frames_written"] == x["end"] - x["start"] + 1 for x in w["windows"]))
        st = self.get("/api/x/recorder/runs/rec/stats")
        self.assertEqual(st["num_windows"], len(w["windows"]))
        lv = self.get("/api/x/recorder/runs/rec/levels")["levels"]["seq_0001"]
        self.assertEqual(len(lv), 90)
        info = self.get("/api/x/recorder/runs/rec")
        self.assertNotIn("windows", info["recorder"])
        self.assertEqual(info["progress"]["state"], "finished")

    def test_absent_recorder_data(self):
        info = self.get("/api/x/recorder/runs/plain")
        self.assertFalse(info["available"])
        self.assertEqual(self.get("/api/x/recorder/runs/plain/events")["events"], [])
        w = self.get("/api/x/recorder/runs/plain/windows")
        self.assertEqual((w["source"], w["windows"], w["available"]), ("none", [], False))
        st = self.get("/api/x/recorder/runs/plain/stats")
        self.assertFalse(st["available"])
        self.assertEqual(st["triggers"], [])
        t = self.get("/api/x/recorder/runs/plain/tail?since=0")
        self.assertEqual((t["frame_count"], t["cursor_source"], t["frames"][0]["level"]), (3, "frame_order", None))
        self.assertEqual(self.get("/api/x/recorder/runs/plain/tail?since=3")["frames"], [])
        self.get("/api/x/recorder/runs/nope/events", 404)
        self.get("/api/x/recorder/runs/plain/unknown", 404)


if __name__ == "__main__":
    unittest.main()
