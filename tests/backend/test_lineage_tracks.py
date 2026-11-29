"""Lineage and track analytics on a generated synthetic run (eviction / explicit / ID switch)."""
import unittest

from helpers import synth_runs
from gtdebug_backend.analysis import params_from_query
from gtdebug_backend.lineage import back_lineage, forward_lineage, query_record
from gtdebug_backend.store import Store
from gtdebug_backend.tracks import compute_tracks

SEQ = "seq_0001"


class LineageTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = synth_runs()
        cls.R = Store(s["runs_dir"]).get("synth_a")
        cls.frames = cls.R.seq_frames[SEQ]
        cls.tracks = compute_tracks(cls.R, SEQ, params_from_query({}))
        cls.by_id = {t["track_id"]: t for t in cls.tracks}
        cls.inj = [(i, x) for i in cls.frames for x in cls.R.frame(SEQ, i)["synthetic_injections"]]

    def test_memory_carries_track_ids(self):
        r, NL = self.R, self.R.num_learned
        max_seen = -1
        for p, i in enumerate(self.frames):
            tid = r.tensor(SEQ, i, "q.track_id").data
            if p > 0:
                prev = self.frames[p - 1]
                ptid = r.tensor(SEQ, prev, "q.track_id").data
                sel = r.frame(SEQ, prev)["memory_selected_slots"]
                for j, s in enumerate(sel):
                    cur = tid[NL + j]
                    if ptid[s] >= 0:
                        self.assertIn(cur, (ptid[s], -1), f"frame {i} memory slot {j}")
                    elif cur >= 0:
                        self.assertGreater(cur, max_seen, "new id must be fresh")
            max_seen = max(max_seen, max(tid))

    def test_selected_slots_are_top_detections(self):
        for i in self.frames:
            fr = self.R.frame(SEQ, i)
            self.assertEqual(fr["memory_selected_slots"], [d["query"] for d in fr["detections"]])
            scores = [d["score"] for d in fr["detections"]]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertEqual(len(fr["detections"]), 256)

    def test_back_and_forward_lineage_consistent(self):
        r, NL = self.R, self.R.num_learned
        i = self.frames[10]
        checked = 0
        for d in r.frame(SEQ, i)["detections"][:40]:
            back = back_lineage(r, SEQ, i, d["query"])
            if d["query"] < NL:
                self.assertEqual(back, [])
                continue
            cur_i, cur_s = i, d["query"]
            for step in back:
                prev_sel = r.frame(SEQ, step["index"])["memory_selected_slots"]
                self.assertEqual(step["index"], r.prev_index(SEQ, cur_i))
                self.assertEqual(prev_sel[cur_s - NL], step["slot"])
                cur_i, cur_s = step["index"], step["slot"]
            self.assertTrue(cur_s < NL or cur_i == self.frames[0])
            # forward from the origin returns to the start
            fwd = forward_lineage(r, SEQ, cur_i, cur_s)
            self.assertIn({"seq_id": SEQ, "index": i, "slot": d["query"]}, fwd)
            checked += 1
        self.assertGreater(checked, 5)

    def test_query_record(self):
        r = self.R
        i = self.frames[8]
        d = r.frame(SEQ, i)["detections"][0]
        q = query_record(r, SEQ, i, d["query"])
        self.assertEqual(q["detection_id"], d["id"])
        self.assertEqual(len(q["layers"]), 4)
        lay = q["layers"][-1]
        self.assertAlmostEqual(lay["score"], d["score"], places=3)
        self.assertEqual(len(lay["cam_uv"]), 5)
        self.assertEqual(len(lay["cam_valid"]), 5)
        self.assertEqual(len(lay["sensor_norm"]), 7)
        self.assertEqual(len(lay["attn_topk"]), 8)
        self.assertEqual(q["slot_type"], "learned" if d["query"] < 896 else "memory")
        self.assertEqual(q["memory_position"], 0)

    def test_eviction_detected(self):
        ev = [(i, x) for i, x in self.inj if x["kind"] == "eviction"]
        self.assertTrue(ev, "generator must inject evictions")
        for i, x in ev:
            t = self.by_id[x["track_id"]]
            self.assertEqual(t["end_reason"], "evicted")
            self.assertEqual(t["end"], i)
            self.assertLessEqual(t["last_num_misses"], 4)
            self.assertEqual(t["end_reason_source"], "lineage")
            self.assertIsNotNone(t["gt_track_id"])

    def test_eviction_causes_id_switch(self):
        ev = [(i, x) for i, x in self.inj if x["kind"] == "eviction"]
        found = False
        for i, x in ev:
            gid = x["obj_track_id"]
            successors = [t for t in self.tracks if t["gt_track_id"] == gid and t["birth"] > i]
            if any(t["id_switch_frames"] for t in successors):
                found = True
        self.assertTrue(found)

    def test_explicit_death(self):
        ex = [(i, x) for i, x in self.inj if x["kind"] == "explicit_death"]
        self.assertTrue(ex, "generator must produce explicit deaths (carry-over tracks)")
        for i, x in ex:
            t = self.by_id[x["track_id"]]
            self.assertEqual(t["end_reason"], "explicit")
            self.assertEqual(t["end"], self.R.prev_index(SEQ, i))
            self.assertEqual(t["last_num_misses"], 4)

    def test_sequence_end_and_fields(self):
        reasons = {t["end_reason"] for t in self.tracks}
        self.assertEqual(reasons, {"explicit", "evicted", "sequence_end"})
        for t in self.tracks:
            self.assertEqual(len(t["frames"]), len(t["slots"]))
            self.assertEqual(len(t["frames"]), len(t["scores"]))
            self.assertEqual(t["birth"], t["frames"][0])
            if t["end_reason"] == "sequence_end":
                self.assertEqual(t["end"], self.frames[-1])


if __name__ == "__main__":
    unittest.main()
