"""Label review (W8 step 1): planted label defects (synthetic --label-defects) are found by the label studies and the
review table on several seeds (recall, precision against the clean twin run), the studies skip with a reason on runs
without tracks or usable sensors, the refactored studies still return what they returned before, and the route returns
JSON / CSV."""
import csv
import http.client
import io
import json
import math
import os
import threading
import unittest
from itertools import pairwise

from gtdebug_backend.ext.insights import labels_csv
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store
from gtdebug_backend.studies import REGISTRY, RunContext, labels, run_one
from gtdebug_backend.studies.labels import REASONS, suspicious_labels
from helpers import WS, BundleBuilder, det, fixture_runs, gt, tmpdir

SEEDS = (11, 4, 5)       # seeds 4 and 5 make overlapping same-class trucks (and boxes without points) on their own
LONG_SEED = 2            # one longer case: 2 sequences x 40 frames
KW = dict(variant="a", n_seq=1, n_frames=16, images=False, quiet=True, sensors=True)
LONG_KW = dict(KW, n_seq=2, n_frames=40)
EXPECT = {"class_flip": "class_flip", "size_jump": "size_jump", "duplicate_label": "duplicate_gt",
          "ghost_label": "no_sensor_evidence", "track_break": "track_break"}
STUDIES = ("ds.track_class_flips", "ds.track_size_jumps", "ds.gt_track_breaks")
_runs: dict = {}


def _crafted(runs: str) -> None:
    b = BundleBuilder(runs, "crafted_notracks")      # GT without track ids (track_id -1)
    for i in range(3):
        b.add_frame("s1", i, [gt(0, 0, 10.0, 0.0, track_id=-1), gt(1, 2, 30.0, 5.0, track_id=-1)],
                    [det(0, 0, 0, 0.9, 10.2, 0.0)])
    b.write()
    b = BundleBuilder(runs, "crafted_tracks")        # an id shared by two boxes; a 2-frame track that shrinks
    for i in range(6):
        gts = [gt(0, 0, 10.0 + i, 0.0, track_id=1), gt(1, 0, 30.0, 5.0, track_id=7),
               gt(2, 2 if i == 5 else 0, 50.0, -8.0, track_id=7)]
        if i in (0, 1):   # a pedestrian growing 0.5 -> 0.7 m: 40 % but only 0.2 m, not a size jump
            gts.append(gt(4, 2, 90.0, -10.0, track_id=11, size=(0.5, 0.5, 1.7) if i == 0 else (0.7, 0.7, 1.7)))
        if i in (2, 3):
            gts.append(gt(3, 0, 70.0, 12.0, track_id=9, size=(4.0, 2.0, 1.5) if i == 2 else (2.9, 2.0, 1.5)))
        b.add_frame("s1", i, gts, [det(0, 0, 0, 0.9, 10.2 + i, 0.0)])
    b.write()
    b = BundleBuilder(runs, "crafted_world_sensor")  # the only sensor is in the world frame
    b.manifest_overrides = {"sensors": [{"id": "lidar", "kind": "lidar", "fields": ["x", "y", "z", "intensity"],
                                         "frame": "world"}]}
    for i in range(3):
        b.add_frame("s1", i, [gt(0, 0, 10.0, 0.0, track_id=0)], [det(0, 0, 0, 0.9, 10.2, 0.0)],
                    tensors=[("s0.lidar.points", "f32", [2, 4], [10.0, 0.0, 0.5, 20.0, 11.0, 1.0, 0.5, 20.0])])
    b.write()


def label_runs() -> dict:
    if not _runs:
        runs = {}
        for sd in SEEDS:
            runs[f"labels_s{sd}"] = dict(KW, seed=sd, label_defects=True)
            runs[f"clean_s{sd}"] = dict(KW, seed=sd)
        runs[f"labels_s{LONG_SEED}"] = dict(LONG_KW, seed=LONG_SEED, label_defects=True)
        runs[f"clean_s{LONG_SEED}"] = dict(LONG_KW, seed=LONG_SEED)
        _runs["runs_dir"] = fixture_runs(runs, extra=_crafted)
    return _runs


def _key(r):
    return r["seq"], r["index"], r["gt_id"]


def _codes(row):
    return [x["code"] for x in row["reasons"]]


class PlantedDefectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(label_runs()["runs_dir"])
        cls.cases = {}
        for sd in (*SEEDS, LONG_SEED):
            run = cls.store.get(f"labels_s{sd}")
            clean = cls.store.get(f"clean_s{sd}")
            cls.cases[sd] = {
                "run": run, "planted": run.manifest["synthetic"]["label_defects"],
                "doc": suspicious_labels(RunContext(run, Params())),
                "clean": suspicious_labels(RunContext(clean, Params())),
            }

    def test_every_kind_planted_and_ids_exist(self):
        for sd, c in self.cases.items():
            with self.subTest(seed=sd):
                self.assertEqual({d["kind"] for d in c["planted"]}, set(EXPECT))
                n_seq = len(c["run"].seq_frames)
                for kind in EXPECT:
                    self.assertEqual(sum(1 for d in c["planted"] if d["kind"] == kind), n_seq, kind)
                for d in c["planted"]:
                    self.assertEqual(len(d["indices"]), len(d["gt_ids"]))
                    self.assertEqual(d["gt_id"], d["gt_ids"][0])
                    for i, gid in zip(d["indices"], d["gt_ids"], strict=True):
                        boxes = {g["id"]: g for g in c["run"].frame(d["seq"], i)["gt"]}
                        self.assertIn(gid, boxes, d)
                        self.assertFalse(boxes[gid]["ignore"])
                ghosts = [d for d in c["planted"] if d["kind"] == "ghost_label"]
                self.assertEqual([len(d["indices"]) for d in ghosts], [3] * len(ghosts))
                self.assertEqual(len(ghosts), len(c["run"].seq_frames))      # one ghost per sequence

    def test_recall_every_planted_box_has_its_reason_on_every_seed(self):
        """100 % recall incl. the ghost boxes (height-gated point counts over every frame with a box in range)."""
        total = 0
        for sd, c in self.cases.items():
            rows = {_key(r): r for r in c["doc"]["rows"]}
            for d in c["planted"]:
                for i, gid in zip(d["indices"], d["gt_ids"], strict=True):
                    total += 1
                    row = rows.get((d["seq"], i, gid))
                    self.assertIsNotNone(row, f"seed {sd}: {d['kind']} box {gid} in frame {i} not flagged")
                    self.assertIn(EXPECT[d["kind"]], _codes(row), (sd, d, row))
        self.assertGreaterEqual(total, 50)

    def test_precision_against_the_clean_twin(self):
        """Rows that the same scene without the flag already has (the generator's own overlapping trucks, boxes with
        no point, size outliers) are not the planted defects' business: drop them (unless planted), then the top N
        rows (N = planted boxes) must belong to a planted defect (its box or the original it duplicates)."""
        for sd, c in self.cases.items():
            planted = {(d["seq"], i, g) for d in c["planted"] for i, g in zip(d["indices"], d["gt_ids"], strict=True)}
            related: dict = {}
            for d in c["planted"]:
                for i in d["indices"]:
                    related.setdefault((d["seq"], i), set()).update(
                        t for t in (d["track_id"], d["orig_track_id"]) if t is not None)
            noise = {_key(r) for r in c["clean"]["rows"]} - planted
            kept = [r for r in c["doc"]["rows"] if _key(r) not in noise]
            top = kept[:len(planted)]
            hits = sum(1 for r in top if r["track_id"] in related.get((r["seq"], r["index"]), ()))
            self.assertGreaterEqual(hits / len(planted), 0.8, (sd, [(r["index"], r["track_id"], r["score"]) for r in top]))

    def test_clean_twin_has_no_flip_or_jump_and_the_flag_adds_only_planted_strong_rows(self):
        for sd, c in self.cases.items():
            with self.subTest(seed=sd):
                for code in ("class_flip", "size_jump", "track_break"):
                    self.assertNotIn(code, c["clean"]["by_reason"])
                clean_codes = {_key(r): set(_codes(r)) for r in c["clean"]["rows"]}
                planted_frames = {(d["seq"], i) for d in c["planted"] for i in d["indices"]}
                related = {t for d in c["planted"] for t in (d["track_id"], d["orig_track_id"]) if t is not None}
                strong = {"duplicate_gt", "no_sensor_evidence", "class_flip", "size_jump"}
                for r in c["doc"]["rows"]:
                    new = (set(_codes(r)) & strong) - clean_codes.get(_key(r), set())
                    if new:
                        self.assertIn((r["seq"], r["index"]), planted_frames, r)
                        self.assertIn(r["track_id"], related, r)

    def test_table_shape_and_order(self):
        for sd, c in self.cases.items():
            d = c["doc"]
            with self.subTest(seed=sd):
                self.assertEqual(d["n_flagged"], len(d["rows"]))
                self.assertAlmostEqual(d["share"], d["n_flagged"] / d["n_gt"], places=3)
                self.assertEqual(d["frames_affected"], len({(r["seq"], r["index"]) for r in d["rows"]}))
                self.assertEqual(d["n_strong"], sum(1 for r in d["rows"] if any(x["weight"] >= 2 for x in r["reasons"])))
                scores = [r["score"] for r in d["rows"]]
                self.assertEqual(scores, sorted(scores, reverse=True))
                for r in d["rows"]:
                    self.assertEqual(r["score"], sum(x["weight"] for x in r["reasons"]))
                    self.assertTrue(r["link"].startswith("#/") and f"run={c['run'].key}" in r["link"])
                    for x in r["reasons"]:
                        self.assertEqual(x["weight"], REASONS[x["code"]][0])
                for code, n in d["by_reason"].items():
                    self.assertEqual(n, sum(1 for r in d["rows"] if code in _codes(r)))
                self.assertEqual(d["unavailable"], {})

    def test_studies_and_severity(self):
        c = self.cases[11]
        ctx = RunContext(c["run"], Params())
        res = {sid: run_one(ctx, REGISTRY[sid]) for sid in (*STUDIES, "ds.gt_no_sensor_evidence", "ds.suspicious_labels")}
        for sid, r in res.items():
            self.assertEqual(r["status"], "ok", (sid, r.get("reason")))
        self.assertGreaterEqual(res["ds.track_class_flips"]["findings"][0]["metrics"]["tracks"], 1)
        self.assertGreaterEqual(res["ds.track_size_jumps"]["findings"][0]["metrics"]["n"], 2)
        self.assertEqual(res["ds.gt_track_breaks"]["findings"][0]["metrics"]["n"], 1)
        self.assertGreaterEqual(res["ds.gt_no_sensor_evidence"]["findings"][0]["metrics"]["n"], 3)
        f = res["ds.suspicious_labels"]["findings"][0]
        self.assertEqual(f["metrics"]["n_flagged"], c["doc"]["n_flagged"])
        self.assertEqual(f["metrics"]["n_strong"], c["doc"]["n_strong"])
        self.assertEqual(len(f["examples"]), 5)
        self.assertEqual(f["evidence"]["rows"][0]["score"], c["doc"]["rows"][0]["score"])
        self.assertIn(f["severity"], ("high", "medium"))     # planted strong defects
        # the clean twin: weak size outliers only (seed 11) must not be rated high
        clean = RunContext(self.store.get("clean_s11"), Params())
        cf = run_one(clean, REGISTRY["ds.suspicious_labels"])["findings"][0]
        self.assertGreater(cf["metrics"]["n_flagged"], 0)
        self.assertEqual(cf["metrics"]["n_strong"], 0)
        self.assertEqual(cf["severity"], "info")


class CraftedTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext(Store(label_runs()["runs_dir"]).get("crafted_tracks"), Params())

    def test_id_collision_is_reported_and_not_judged_as_a_class_flip(self):
        self.assertEqual(labels.class_flips(self.ctx), [])
        coll = labels.track_id_collisions(self.ctx)
        self.assertEqual([len(shared) for _rows, shared in coll], [12])
        doc = suspicious_labels(self.ctx)
        self.assertNotIn("class_flip", doc["by_reason"])
        self.assertEqual(doc["by_reason"]["track_id_collision"], 12)
        r = run_one(self.ctx, REGISTRY["ds.track_class_flips"])
        self.assertEqual(r["findings"][0]["metrics"]["id_collisions"], 1)

    def test_size_jump_is_symmetric_in_growth_and_shrink(self):
        """4.0 -> 2.9 m is 27.5 % of the first value (below 30 %) but 38 % of the smaller one; a pedestrian growing
        0.5 -> 0.7 m (40 %, 0.2 m) is below the 0.3 m absolute change."""
        jumps = labels.size_jumps(self.ctx, 0.3)
        self.assertEqual([(bad["track_id"], bad["index"]) for _rows, bad, _o in jumps], [(9, 3)])


class DegradedRunTests(unittest.TestCase):
    def test_no_tracks_studies_skip_with_reason_and_table_marks_checks_unavailable(self):
        ctx = RunContext(Store(label_runs()["runs_dir"]).get("crafted_notracks"), Params())
        for sid in STUDIES:
            r = run_one(ctx, REGISTRY[sid])
            self.assertEqual(r["status"], "skipped", sid)
            self.assertIn("track", r["reason"])
        doc = suspicious_labels(ctx)
        needed = {"class_flip", "size_jump", "track_break", "track_gap", "track_id_collision", "velocity_inconsistent"}
        self.assertEqual(needed - set(doc["unavailable"]), set())
        self.assertIn("no raw sensor tensors", doc["unavailable"]["no_sensor_evidence"])
        self.assertEqual(run_one(ctx, REGISTRY["ds.suspicious_labels"])["status"], "ok")

    def test_sensor_in_the_world_frame_gives_a_correct_reason(self):
        ctx = RunContext(Store(label_runs()["runs_dir"]).get("crafted_world_sensor"), Params())
        why = suspicious_labels(ctx)["unavailable"]["no_sensor_evidence"]
        self.assertIn("ego", why)
        self.assertNotIn("no raw sensor tensors", why)
        r = run_one(ctx, REGISTRY["ds.gt_no_sensor_evidence"])
        self.assertEqual(r["status"], "skipped")
        self.assertEqual(r["reason"], why)


# ---- the four studies that were refactored onto labels.py, against copies of their previous bodies

def _ref_duplicate_gt(ctx, iou):
    from gtdebug_backend.geometry import iou_bev
    by = {}
    for g in ctx.real_gt():
        by.setdefault((g["seq"], g["index"]), []).append(g)
    pairs = []
    for gs in by.values():
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a, b = gs[i], gs[j]
                near = a["cls"] == b["cls"] and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 5
                if near and iou_bev((a["x"], a["y"], a["l"], a["w"], a["yaw"]), (b["x"], b["y"], b["l"], b["w"], b["yaw"])) > iou:
                    pairs.append(a)
    return pairs


def _ref_size_outliers(ctx, z):
    by = {}
    for g in ctx.real_gt():
        by.setdefault(g["cls"], []).append(g)
    bad = []
    for _c, gs in by.items():
        for k in ("l", "w", "h"):
            vals = sorted(g[k] for g in gs)
            med = vals[len(vals) // 2]
            mad = sorted(abs(v - med) for v in vals)[len(vals) // 2] or 1e-3
            for g in gs:
                if g[k] <= 0 or abs(g[k] - med) / (1.4826 * mad) > z:
                    bad.append((g, k))
    return list({(g["seq"], g["index"], g["id"]): (g, k) for g, k in bad}.values())


def _ref_track_gaps(ctx):
    gaps = []
    for (_s, _tid), rows in ctx.gt_tracks().items():
        pos = [r["pos"] for r in rows]
        if pos and pos[-1] - pos[0] + 1 > len(set(pos)):
            gaps.append(rows[0])
    return gaps


def _ref_velocity(ctx, tol):
    bad, n = [], 0
    for (s, _tid), rows in ctx.gt_tracks().items():
        for a, b in pairwise(rows):
            if b["pos"] != a["pos"] + 1 or not b.get("speed_known", True):
                continue
            fa, fb = ctx.frame_row(s, a["index"]), ctx.frame_row(s, b["index"])
            if not fa or not fb or fa["ex"] is None or fb["ex"] is None or not fb["dt"]:
                continue

            def world(fr, g):
                c, sn = math.cos(fr["eyaw"]), math.sin(fr["eyaw"])
                return fr["ex"] + c * g["x"] - sn * g["y"], fr["ey"] + sn * g["x"] + c * g["y"]
            (xa, ya), (xb, yb) = world(fa, a), world(fb, b)
            n += 1
            if abs(math.hypot(xb - xa, yb - ya) / fb["dt"] - b["speed"]) > tol:
                bad.append(b)
    return bad, n


class RefactorEquivalenceTests(unittest.TestCase):
    """The shared helpers return exactly what the study bodies computed before (titles, counts, examples)."""

    def test_four_studies_match_their_previous_bodies(self):
        store = Store(label_runs()["runs_dir"])
        for name in ("labels_s4", "labels_s11", "clean_s5", "crafted_tracks"):
            ctx = RunContext(store.get(name), Params())
            with self.subTest(run=name):
                dup = _ref_duplicate_gt(ctx, 0.5)
                f = run_one(ctx, REGISTRY["ds.duplicate_gt"])["findings"][0]
                self.assertEqual(f["title"], f"{len(dup)} same-class GT pairs overlap with IoU > 0.5")
                self.assertEqual([e["link"] for e in f["examples"]], [ctx.gt_example(g)["link"] for g in dup[:5]])
                self.assertEqual(f["severity"], "medium" if dup else "info")

                out = _ref_size_outliers(ctx, 4.0)
                f = run_one(ctx, REGISTRY["ds.box_size_outliers"])["findings"][0]
                self.assertEqual(f["metrics"]["n"], len(out))
                self.assertEqual([e["label"] for e in f["examples"]],
                                 [f"{g['seq']}#{g['index']} GT {g['id']} {ctx.cls_name(g['cls'])} {k}={g[k]:.2f}"
                                  for g, k in out[:5]])

                gaps = _ref_track_gaps(ctx)
                f = run_one(ctx, REGISTRY["ds.track_id_gaps"])["findings"][0]
                self.assertEqual(f["title"], f"{len(gaps)} GT tracks have gaps")
                self.assertEqual([e["link"] for e in f["examples"]], [ctx.gt_example(g, "tracking")["link"] for g in gaps[:5]])

                bad, n = _ref_velocity(ctx, 3.0)
                r = run_one(ctx, REGISTRY["ds.gt_velocity_consistency"])
                if not n:
                    self.assertEqual(r["status"], "skipped")
                    continue
                f = r["findings"][0]
                self.assertEqual(f["title"], f"{len(bad)} of {n} consecutive GT pairs disagree with their labelled speed "
                                             f"by > 3.0 m/s")
                self.assertEqual([e["link"] for e in f["examples"]], [ctx.gt_example(g, "tracking")["link"] for g in bad[:5]])
        # the runs exercise the helpers: natural duplicates (seed 4) and many velocity comparisons
        c4 = RunContext(store.get("labels_s4"), Params())
        self.assertTrue(_ref_duplicate_gt(c4, 0.5))
        self.assertGreater(_ref_velocity(c4, 3.0)[1], 50)


class CsvTests(unittest.TestCase):
    def test_formula_injection_is_defused_and_numbers_are_left_alone(self):
        row = {"score": 3, "seq": "=cmd|' /C calc'!A0", "index": 0, "gt_id": 1, "track_id": -1, "cls_name": "@SUM(1)",
               "range_m": 2.5, "reasons": [{"code": "duplicate_gt"}, {"code": "size_outlier"}]}
        rows = [row, dict(row, seq="-1+2", cls_name="+1"), dict(row, seq="\tx", cls_name="\rx"),
                dict(row, seq="s", cls_name="car")]
        out = list(csv.reader(io.StringIO(labels_csv(rows).decode("utf-8"), newline="")))
        self.assertEqual(out[1][1], "'=cmd|' /C calc'!A0")
        self.assertEqual(out[1][5], "'@SUM(1)")
        self.assertEqual((out[2][1], out[2][5]), ("'-1+2", "'+1"))
        self.assertEqual((out[3][1], out[3][5]), ("'\tx", "'\rx"))
        self.assertEqual((out[4][1], out[4][5]), ("s", "car"))
        self.assertEqual((out[1][4], out[1][7]), ("-1", "duplicate_gt;size_outlier"))


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(label_runs()["runs_dir"], os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def raw(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, r.getheader("Content-Type"), data

    def get(self, path, status=200):
        st, _, data = self.raw(path)
        self.assertEqual(st, status, data[:300])
        return json.loads(data)

    def test_json(self):
        d = self.get("/api/x/insights/labels/labels_s11")
        self.assertEqual(d["run"], "labels_s11")
        self.assertEqual((d["min_score"], d["limit"]), (1.0, 500))
        self.assertEqual(d["n_rows"], d["n_flagged"])
        self.assertFalse(d["truncated"])
        self.assertTrue(d["rows"] and {"seq", "index", "gt_id", "track_id", "cls", "cls_name", "range_m", "score",
                                       "reasons", "link"} <= set(d["rows"][0]))
        top = self.get("/api/x/insights/labels/labels_s11?limit=3&min_score=3")
        self.assertEqual(len(top["rows"]), 3)
        self.assertTrue(top["truncated"])
        self.assertTrue(all(r["score"] >= 3 for r in top["rows"]))
        self.assertTrue(top["n_rows"] > 3)
        self.assertIn("labels/{run}", self.get("/api/x/insights/")["routes"])

    def test_cache_is_per_run_content_and_ignores_matching_thresholds(self):
        a = self.get("/api/x/insights/labels/labels_s11")
        cache = self.app.ext_state["insights"]["labels"]
        n = len(cache)
        b = self.get("/api/x/insights/labels/labels_s11?score_thr=0.9&dist_thr=0.1")
        self.get("/api/x/insights/labels/labels_s11?min_score=2")
        self.assertEqual(a, b)
        self.assertEqual(len(cache), n)

    def test_csv(self):
        st, ct, data = self.raw("/api/x/insights/labels/labels_s11?format=csv&min_score=2")
        self.assertEqual(st, 200)
        self.assertRegex(ct or "", r"^text/csv")
        rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
        self.assertEqual(rows[0], ["score", "seq", "index", "gt_id", "track_id", "cls", "range_m", "reasons"])
        js = self.get("/api/x/insights/labels/labels_s11?min_score=2&limit=0")
        self.assertEqual(len(rows) - 1, len(js["rows"]))
        self.assertEqual(rows[1][1:4], [js["rows"][0]["seq"], str(js["rows"][0]["index"]), str(js["rows"][0]["gt_id"])])
        self.assertIn(rows[1][7].split(";")[0], REASONS)

    def test_errors_are_raised_before_computing(self):
        self.get("/api/x/insights/labels/no_such_run", 404)
        cache = self.app.ext_state["insights"]["labels"]
        cache.clear()
        for q in ("format=xml", "limit=abc", "min_score=-1", "limit=-3"):
            self.get(f"/api/x/insights/labels/labels_s5?{q}", 400)
        self.assertEqual(len(cache), 0, "a rejected request computed nothing")
        d = self.get("/api/x/insights/labels/crafted_notracks")
        self.assertIn("class_flip", d["unavailable"])


if __name__ == "__main__":
    unittest.main()
