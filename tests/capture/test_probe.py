"""Training probe (W27), pure parts: config / windows, schedule, index + retention, writer, cost, equivalence helpers,
batch-snapshot formatting, lazy imports. No torch needed."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gtdebug_capture.probe import batch_snapshot as BS
from gtdebug_capture.probe import cost as C
from gtdebug_capture.probe import equivalence as EQ
from gtdebug_capture.probe.config import ProbeConfigError, config_from_mapping, load_probe_config
from gtdebug_capture.probe.index import ProbeIndex, bundle_name, parse_bundle_name, thin_candidate
from gtdebug_capture.probe.schedule import ProbeScheduler
from gtdebug_capture.probe.source import WindowPlanner, nbytes_of
from gtdebug_capture.probe.writer import TrainingBundleWriter, training_block


def need(x):
    assert x is not None
    return x


CAPTURE = Path(__file__).resolve().parents[2] / "adapters" / "capture"


class ConfigTests(unittest.TestCase):
    def test_defaults_off_and_valid(self):
        cfg = config_from_mapping({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.level, "standard")

    def test_fixed_frames_windows_with_warmup_and_explain(self):
        cfg = config_from_mapping({"frames": [{"sequence": "a", "frame": 10}, ("b", 3), ["ds", "a", 14],
                                              {"sequence": "b", "frame": 5}],
                                   "warmup_frames": 4, "explain_frames": 2})
        w = {x.sequence: x for x in cfg.windows()}
        self.assertEqual((w["a"].start, w["a"].end, w["a"].probe), (6, 14, (10, 14)))
        self.assertEqual((w["b"].start, w["b"].end, w["b"].probe), (0, 5, (3, 5)))  # clamped at 0
        self.assertEqual(w["a"].explain, (10,))          # explain = first 2 probe frames in config order: a/10, b/3
        self.assertEqual(w["b"].explain, (3,))
        self.assertEqual(w["a"].role(7), "warmup")
        self.assertEqual(w["a"].role(10), "explain")
        self.assertEqual(w["a"].role(14), "probe")
        self.assertIsNone(w["a"].role(15))
        self.assertEqual(w["a"].n_forward, 9)
        self.assertEqual(cfg.frames[2].dataset, "ds")

    def test_from_sequence_start_and_clip(self):
        cfg = config_from_mapping({"frames": [("a", 10), ("a", 30)], "warmup_frames": -1})
        (w,) = cfg.windows({"a": 20})
        self.assertEqual((w.start, w.end, w.probe), (0, 10, (10,)))

    def test_validation(self):
        bad = [{"level": "full"}, {"explain_flags": ["attrib"]}, {"max_probes": 1}, {"warmup_frames": -2},
               {"frames": [("a", 1), ("a", 1)]}, {"training_run_id": "bad id"}, {"nope": 1},
               {"enabled": True, "every_n_steps": 0, "on_checkpoint": False, "at_train_end": False},
               {"frames": [{"sequence": "a"}]}, {"frames": [{"frame": 1}]}]
        for b in bad:
            with self.assertRaises(ProbeConfigError, msg=str(b)):
                config_from_mapping(b)

    def test_toml_and_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.toml"
            p.write_text('[training_probe]\nenabled = true\nevery_n_steps = 500\nexplain_flags = "logits,contrib"\n'
                         '[[training_probe.frames]]\nsequence = "s1"\nframe = 3\n', encoding="utf-8")
            cfg = load_probe_config(p, every_n_steps=250, max_probes=None)
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.every_n_steps, 250)
            self.assertEqual(cfg.explain_flags, ("logits", "contrib"))
            self.assertEqual(cfg.frames[0].key(), ("s1", 3))
            self.assertEqual(cfg.max_probes, 50)
        with self.assertRaises(ProbeConfigError):
            load_probe_config("does/not/exist.toml")

    def test_split_mode_planner(self):
        cfg = config_from_mapping({"sequences": "2", "frames_per_sequence": 3, "warmup_frames": 2, "explain_frames": 4})
        pl = WindowPlanner(cfg)
        wa = need(pl.window_for("a"))
        self.assertEqual((wa.start, wa.end, wa.probe, wa.explain), (0, 4, (2, 3, 4), (2, 3, 4)))
        wb = need(pl.window_for("b"))
        self.assertEqual(wb.explain, (2,))               # explain budget 4 shared over sequences
        self.assertIsNone(pl.window_for("c"))            # count = 2
        pl.mark("a", 4)
        self.assertFalse(pl.complete())
        pl.mark("b", 4)
        self.assertTrue(pl.complete())
        named = WindowPlanner(config_from_mapping({"sequences": "x,y", "frames_per_sequence": 1}))
        self.assertIsNone(named.window_for("z"))
        self.assertIsNotNone(named.window_for("y"))
        fixed = WindowPlanner(config_from_mapping({"frames": [("s", 5)], "warmup_frames": 1}))
        self.assertIsNone(fixed.window_for("other"))
        fixed.mark("s", 4)
        self.assertFalse(fixed.complete())
        fixed.mark("s", 5)
        self.assertTrue(fixed.complete())

    def test_nbytes(self):
        class T:
            def __init__(self, n):
                self.n = n

            def numel(self):
                return self.n

            def element_size(self):
                return 4

        class Obj:
            def __init__(self):
                self.a = T(3)
                self.b = [T(1), {"c": T(2)}, "x"]
        self.assertEqual(nbytes_of({"k": Obj(), "t": (T(10),)}), (3 + 1 + 2 + 10) * 4)


class ScheduleTests(unittest.TestCase):
    def test_every_n_only_after_optimizer_step(self):
        s = ProbeScheduler(every_n_steps=10)
        s.train_start(0)
        dues = []
        # gradient accumulation 2: global_step advances every second batch
        for b in range(60):
            step = (b + 1) // 2
            d = s.batch_end(step)
            if d:
                dues.append(d.step)
                s.done(d.step)
        self.assertEqual(dues, [10, 20, 30])

    def test_checkpoint_deferred_to_next_batch_start(self):
        s = ProbeScheduler(every_n_steps=0, on_checkpoint=True)
        s.train_start(0)
        s.checkpoint_saved(500)
        d = need(s.batch_start(500))
        self.assertTrue(d.checkpoint and d.step == 500 and d.trigger == "checkpoint")
        self.assertIsNone(s.batch_start(500))
        s.checkpoint_saved(600)
        d = need(s.batch_start(601))  # an optimizer step in between: not the checkpoint weights any more
        self.assertFalse(d.checkpoint)

    def test_start_end(self):
        s = ProbeScheduler(at_train_start=True, at_train_end=True, on_checkpoint=True)
        self.assertEqual(need(s.train_start(0)).trigger, "train_start")
        s.done(0)
        s.checkpoint_saved(90)
        self.assertEqual(need(s.train_end(90)).trigger, "checkpoint")
        self.assertEqual(need(s.train_end(90)).trigger, "train_end")
        s.done(90)
        self.assertIsNone(s.train_end(90))
        self.assertIsNone(ProbeScheduler(on_checkpoint=False).checkpoint_saved(3))


class IndexTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(bundle_name("run_a", 1500), "run_a__s000001500")
        self.assertEqual(parse_bundle_name("run_a__s000001500__sparse_detection"), ("run_a", 1500, "sparse_detection"))
        self.assertEqual(parse_bundle_name("a__s1__s000000002"), ("a__s1", 2, None))
        self.assertIsNone(parse_bundle_name("synthetic_baseline"))
        self.assertIsNone(parse_bundle_name("x__s12"))

    def test_thinning_keeps_first_last_checkpoints(self):
        steps = [0, 10, 20, 25, 40, 80]
        e: list[dict] = [{"step": s} for s in steps]
        self.assertEqual(steps[need(thin_candidate(e))], 20)  # neighbours 10/25 -> merged gap 15 is the smallest
        e[2]["checkpoint_path"] = "/c.ckpt"
        self.assertEqual(steps[need(thin_candidate(e))], 10)  # 20 protected; 10 and 25 tie at 20 -> the earlier
        ck = [{"step": s, "checkpoint_path": "x"} for s in (0, 5, 9)]
        self.assertEqual(thin_candidate(ck), 1)          # only checkpoints left: thinned anyway
        self.assertIsNone(thin_candidate(ck[:2]))

    def test_retention_removes_bundles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ix = ProbeIndex(root, "tr", meta={"k": 1})
            for s in range(0, 100, 10):
                name = bundle_name("tr", s)
                (root / name).mkdir()
                (root / name / "manifest.json").write_text("{}", encoding="utf-8")
                ix.add_probe({"step": s, "status": "ok", "bundles": {"t": name}})
            (root / "unrelated").mkdir()
            rogue = ProbeIndex(root, "tr")
            rogue.add_probe({"step": 1, "status": "ok", "bundles": {"t": "unrelated"}})  # not ours: never deleted
            removed = rogue.enforce_retention(4)
            kept = [p["step"] for p in rogue.ok_probes()]
            self.assertEqual(len(kept), 4)
            self.assertEqual((kept[0], kept[-1]), (0, 90))
            self.assertTrue((root / "unrelated").is_dir())
            for r in removed:
                for b in r["bundles"].values():
                    if b != "unrelated":
                        self.assertFalse((root / b).exists())
            data = json.loads((root / "_trainprobe" / "tr" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "gtdebug.trainprobe_index")
            self.assertEqual(len(data["removed"]), len(removed))
            self.assertEqual(data["meta"]["k"], 1)
            self.assertTrue(rogue.annotate_checkpoint(90, "/x.ckpt"))
            self.assertIn("checkpoint", need(rogue.find(90))["triggers"])
            self.assertFalse(rogue.annotate_checkpoint(12345, None))


class WriterTests(unittest.TestCase):
    def test_manifest_training_block(self):
        with tempfile.TemporaryDirectory() as d:
            tb = training_block("tr", 1200, 3, checkpoint_path=None, trigger="every_n_steps", probe_set=[])
            w = TrainingBundleWriter(Path(d) / "b", run_id="tr__s000001200", training=tb,
                                     model={"num_learned_queries": 4, "num_layers": 1, "num_memory_tokens": 0,
                                            "classes": ["car"]})
            w.write_frame("s", 7, timestamp_ns=1, frame={"gt": [], "detections": []})
            w.finalize()
            m = json.loads((Path(d) / "b" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["training"]["step"], 1200)
            self.assertEqual(m["training"]["training_run_id"], "tr")
            self.assertEqual(m["sequences"][0]["frames"][0]["index"], 7)
        with self.assertRaises(ValueError):
            TrainingBundleWriter(tempfile.mkdtemp(), training={"step": 1})


class CostTests(unittest.TestCase):
    def test_shapes_and_overhead(self):
        d = C.ModelDims(num_slots=10, num_layers=2, num_maps=3, num_cameras=1, detections=0, gt=0, attn_topk=1)
        self.assertEqual(C.tensor_bytes_per_frame(d), 21 * 10 + 33 * 2 * 10)
        self.assertGreater(C.tensor_bytes_per_frame(d, "detailed"), C.tensor_bytes_per_frame(d))
        self.assertEqual(C.explain_bytes_per_frame(d, ()), 0)
        c = C.estimate(C.ModelDims(), probe_frames=40, warmup_frames=40, explain_frames=5)
        self.assertLess(c.bytes, 30e6)
        self.assertGreater(c.seconds_uncached, c.seconds_cached)
        self.assertLess(C.overhead_fraction(c.seconds_cached, 2000, 1.2), 0.02)
        cal = C.calibrate([{"status": "ok", "forwards": 10, "seconds_forward": 2.0, "seconds_write": 1.0,
                            "frames": 5, "bytes": 500}])
        self.assertEqual((cal["forward"], cal["write_standard"], cal["bytes_per_frame"]), (0.2, 0.2, 100))
        self.assertEqual(C.calibrate([]), {})


class EquivalenceHelperTests(unittest.TestCase):
    def test_compare_series(self):
        a = {"train_loss": {1: 1.0, 2: float("nan")}}
        self.assertTrue(EQ.compare_series(a, {"train_loss": {1: 1.0, 2: float("nan")}})["ok"])
        r = EQ.compare_series(a, {"train_loss": {1: 1.0 + 1e-12, 2: float("nan")}})
        self.assertFalse(r["ok"])
        self.assertEqual(r["first_diff_step"], 1)
        self.assertTrue(EQ.compare_series(a, {"train_loss": {1: 1.0 + 1e-12, 2: float("nan")}}, rtol=1e-9)["ok"])
        self.assertFalse(EQ.compare_series(a, {"other": {}})["ok"])

    def test_read_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metrics.csv"
            p.write_text("step,train_total_loss,lr-AdamW\n0,1.5,\n0,,0.1\n10,1.25,\nx,3,\n", encoding="utf-8")
            m = EQ.read_metrics(str(p))
            self.assertEqual(m, {"train_total_loss": {0: 1.5, 10: 1.25}})
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(EQ.main(["compare", "--metrics", str(p), str(p)]), 0)


class SnapshotHelperTests(unittest.TestCase):
    def test_split_and_stability(self):
        pred = [[5, 7, 1], [5, 8, 1]]   # L=2, box_sizes [2, 1]
        tgt = [[0, 1, 0], [0, 1, 0]]
        el = BS.split_assignment(pred, tgt, [2, 1], max_elems=5)
        self.assertEqual(el[0]["assign"], [[[5, 0], [7, 1]], [[5, 0], [8, 1]]])
        self.assertEqual(el[1]["assign"], [[[1, 0]], [[1, 0]]])
        self.assertEqual(BS.assignment_stability(el[0]["assign"])["same_as_last"], [0.5, 1.0])
        self.assertEqual(len(BS.split_assignment(pred, tgt, [2, 1], max_elems=1)), 1)
        self.assertEqual(BS.assignment_stability([])["layers"], 0)
        rec = BS.snapshot_record(step=3, epoch=None, frames=[], losses=[])
        self.assertEqual(rec["schema"], "gtdebug.trainprobe_batch")


class LazyImportTests(unittest.TestCase):
    def test_package_import_does_not_pull_lightning_or_torch(self):
        code = ("import sys; import gtdebug_capture.probe as p; from gtdebug_capture.probe import controller, "
                "runner, source, state, batch_snapshot; "
                "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'pytorch_lightning', 'lightning') "
                "or m == 'gtdebug_capture.probe.lightning'))")
        env = {**os.environ, "PYTHONPATH": str(CAPTURE), "PYTHONDONTWRITEBYTECODE": "1"}
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
