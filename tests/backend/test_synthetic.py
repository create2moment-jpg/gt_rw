"""The synthetic generator: determinism, schema validity, geometry consistency, coverage of error modes."""
import filecmp
import os
import struct
import unittest
import zlib

import make_synthetic_run as msr
from helpers import WS, synth_runs, tmpdir
from gtdebug_backend.analysis import params_from_query
from gtdebug_backend.geometry import make_projector
from gtdebug_backend.hypotheses import CODES
from gtdebug_backend.store import Store
from gtdebug_backend.summary import run_summary

SEQ = "seq_0001"


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = synth_runs()
        st = Store(s["runs_dir"])
        cls.a, cls.b = st.get("synth_a"), st.get("synth_b")
        cls.p = params_from_query({})

    def test_deterministic(self):
        root = tmpdir()
        d1 = msr.generate(os.path.join(root, "r1"), seed=3, n_seq=1, n_frames=12, images=False, quiet=True)
        d2 = msr.generate(os.path.join(root, "r2"), seed=3, n_seq=1, n_frames=12, images=False, quiet=True,
                          run_id="r1")
        for rel in ("manifest.json", "frames/seq_0001/000007.json", "tensors/seq_0001/000007.bin",
                    "tensors/seq_0001/000007.idx.json"):
            self.assertTrue(filecmp.cmp(os.path.join(d1, rel), os.path.join(d2, rel), shallow=False), rel)

    def test_manifest_contract(self):
        m = self.a.manifest
        self.assertEqual(m["schema_version"], "1.1.0")
        self.assertEqual(m["model"]["num_learned_queries"], 896)
        self.assertEqual(m["model"]["num_memory_tokens"], 256)
        self.assertEqual(m["model"]["slot_groups"], [{"id": "learned", "kind": "learned", "start": 0, "count": 896},
                                                     {"id": "memory", "kind": "memory", "start": 896, "count": 256}])
        self.assertEqual([n["id"] for n in m["model"]["notes"]], ["F-10", "F-12", "F-13", "F-32"])
        self.assertTrue(all(n["ref"].startswith("docs/ground_truth/11_findings.md") for n in m["model"]["notes"]))
        self.assertEqual(m["model"]["config_name"], "sparse_detection_temporal_ground_truth_loomy")
        self.assertEqual(m["source"]["profile"], "synthetic:gt")
        self.assertFalse(m["model"]["capabilities"]["cross_attn_weights"])
        self.assertEqual(len(m["model"]["cameras"]), 5)
        self.assertEqual([f["id"] for f in m["model"]["feature_maps"]][-2:], ["lidar_s4", "lidar_s32"])
        self.assertEqual(m["source"]["capture_level"], "detailed")

    def test_tensor_shapes(self):
        ix = self.a.idx(SEQ, 3)["tensors"]
        exp = {"q.slot_type": [1152], "q.track_id": [1152], "q.num_misses": [1152], "q.ref_point": [1152, 3],
               "q.layer.score": [4, 1152], "q.layer.cls": [4, 1152], "q.layer.center": [4, 1152, 3],
               "q.layer.size": [4, 1152, 3], "q.layer.yaw": [4, 1152], "q.layer.sample_point": [4, 1152, 3],
               "q.layer.cam_uv": [4, 1152, 5, 2], "q.layer.cam_valid": [4, 1152, 5],
               "q.layer.sensor_norm": [4, 1152, 7], "q.layer.attn_topk_idx": [4, 1152, 8],
               "q.layer.attn_topk_w": [4, 1152, 8]}
        for k, shape in exp.items():
            self.assertEqual(ix[k]["shape"], shape, k)
        self.assertEqual(ix["fm.lidar_s32"]["shape"], [72, 24])
        self.assertEqual(ix["fm.tv_front_s16"]["shape"], [17, 30])

    def test_cam_uv_matches_cylindrical_model(self):
        fr = self.a.frame(SEQ, 5)
        projs = [make_projector(c) for c in fr["cameras"]]
        sp = self.a.tensor(SEQ, 5, "q.layer.sample_point")
        uv = self.a.tensor(SEQ, 5, "q.layer.cam_uv")
        val = self.a.tensor(SEQ, 5, "q.layer.cam_valid")
        for li in (0, 3):
            for n in (0, 17, 450, 895, 896, 1000, 1151):
                p = sp.block(li, n)
                for c, pr in enumerate(projs):
                    u, v, ok = pr(*p)
                    su, sv = uv.block(li, n, c)
                    self.assertAlmostEqual(su, u, delta=1e-3 * max(1.0, abs(u)))
                    self.assertAlmostEqual(sv, v, delta=1e-3 * max(1.0, abs(v)))
                    self.assertEqual(val.at(li, n, c), 1 if ok else 0)

    def test_detections_equal_last_layer(self):
        fr = self.a.frame(SEQ, 9)
        sc = self.a.tensor(SEQ, 9, "q.layer.score")
        ce = self.a.tensor(SEQ, 9, "q.layer.center")
        tid = self.a.tensor(SEQ, 9, "q.track_id")
        for d in fr["detections"][:50]:
            self.assertAlmostEqual(sc.at(3, d["query"]), d["score"], places=3)
            self.assertAlmostEqual(ce.at(3, d["query"], 0), d["center"][0], places=2)
            self.assertEqual(tid.at(d["query"]), d["track_id"])

    def test_png_images(self):
        fr = self.a.frame(SEQ, 2)
        c = fr["cameras"][0]
        path = os.path.join(self.a.path, *c["image"].split("/"))
        with open(path, "rb") as f:
            data = f.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        w, h = struct.unpack(">II", data[16:24])
        self.assertEqual([w, h], c["image_size"])
        idat_len = struct.unpack(">I", data[33:37])[0]
        raw = zlib.decompress(data[41:41 + idat_len])
        self.assertEqual(len(raw), h * (1 + 3 * w))

    def test_same_scene_both_variants(self):
        for i in (0, 11, 23):
            self.assertEqual(self.a.frame(SEQ, i)["gt"], self.b.frame(SEQ, i)["gt"])

    def test_all_hypotheses_occur_in_baseline(self):
        s = run_summary(self.a, self.p)
        for code in CODES:
            self.assertGreater(s["fp_hypotheses"][code], 0, code)
        kinds = {x["kind"] for i in self.a.seq_frames[SEQ] for x in self.a.frame(SEQ, i)["synthetic_injections"]}
        for k in ("duplicate", "localization", "class_confusion", "background", "fov_border", "ignore_region",
                  "carryover", "fn", "eviction", "explicit_death"):
            self.assertIn(k, kinds)

    def test_improved_variant_is_better(self):
        sa, sb = run_summary(self.a, self.p), run_summary(self.b, self.p)
        self.assertLess(sb["totals"]["fp"], sa["totals"]["fp"])
        self.assertLess(sb["fp_hypotheses"]["duplicate"], sa["fp_hypotheses"]["duplicate"])
        self.assertGreater(sb["totals"]["precision"], sa["totals"]["precision"])

    def test_injected_fov_border_is_detected(self):
        from gtdebug_backend.analysis import analyze_frame
        hits = total = 0
        for i in self.a.seq_frames[SEQ]:
            fr = self.a.frame(SEQ, i)
            an = analyze_frame(self.a, SEQ, i, self.p)
            for x in fr["synthetic_injections"]:
                if x["kind"] == "fov_border" and x["det_id"] is not None:
                    total += 1
                    codes = [h["code"] for h in an["det"][x["det_id"]]["hypotheses"]]
                    hits += "fov_border" in codes
        self.assertGreater(total, 0)
        self.assertEqual(hits, total)


@unittest.skipUnless(os.path.isfile(os.path.join(WS, "artifacts", "runs", "synthetic_baseline", "manifest.json")),
                     "artifacts/runs/synthetic_baseline not generated")
class GeneratedRunTests(unittest.TestCase):
    def test_generated_runs_cover_all_codes(self):
        st = Store(os.path.join(WS, "artifacts", "runs"))
        s = run_summary(st.get("synthetic_baseline"), params_from_query({}))
        for code in CODES:
            self.assertGreater(s["fp_hypotheses"][code], 0, code)
        if "synthetic_improved" in st.run_keys():
            si = run_summary(st.get("synthetic_improved"), params_from_query({}))
            self.assertLess(si["totals"]["fp"], s["totals"]["fp"])


if __name__ == "__main__":
    unittest.main()
