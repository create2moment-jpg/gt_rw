"""Head in training: reading the training ledger on small made-up files (headstats/ledger.py, ledger_checks.py; no torch)."""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, ClassVar

import helpers  # noqa: F401  (puts the backend on the path)
from gtdebug_backend.ext import headstats as X
from gtdebug_backend.headstats import ledger as L
from gtdebug_backend.headstats import ledger_checks as C
from gtdebug_backend.store import BadRequest, NotFound


def frame(rid: str, idx: int = 0, place: int = 1, used: int = 1, n: Any = 4, cm: Any = 2.0, cb: float = 1.0, bq: int = 100, box: Any = 0.5, found: int = 2,
          dist: float = 3.0, lag: tuple = (0, 0.0, 0.0, 0.0, 0.0, 0.0)) -> list:
    return [rid, idx, place, used, n, cm, cb, bq, box, found, dist, *lag]


def batch(b: int, frames: list, cls: Any = 1.0, box: Any = 0.5, **more: Any) -> dict:
    return {"b": b, "s": b, "e": 0, "loss": 1.5, "cls": cls, "box": box, "grad": 1.0, "clip": None, "bad": 0, "bad_out": 0, "zero": 0, "wait": 1.0, "time": 4.0,
            "lr": 1e-4, "f": frames, **more}


def usual(b: int, **more: Any) -> dict:
    """An ordinary batch of four frames of four recordings."""
    return batch(b, [frame(f"r{k}", idx=b) for k in range(4)], **more)


class Ledger(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.ws = Path(t.name)
        self.app = NS(workspace_root=str(self.ws))
        self.count = 0

    def write(self, rows: list, kinds: dict[str, str] | None = None, start: dict | None = None, tail: str = "") -> Path:
        self.count += 1
        folder = self.ws / "artifacts" / "training_records" / f"t{self.count}" / "ledger"
        folder.mkdir(parents=True)
        (folder / "start.json").write_text(json.dumps({"schema": L.SCHEMA, "version": 1, "status": "finished", "problems": [], **(start or {})}), encoding="utf-8")
        (folder / "recordings.json").write_text(json.dumps({rid: {"hash": rid + "-full", "kind": k} for rid, k in (kinds or {}).items()}), encoding="utf-8")
        (folder / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")
        return folder

    def get(self, *parts: str, **q: str) -> Any:
        return X.handle(self.app, "GET", list(parts), {k: [v] for k, v in q.items()}, None)

    def ledger(self, rows: list, **kw: Any) -> dict:
        self.write(rows, **kw)
        answer = self.get("runs", f"t{self.count}", "ledger")
        json.dumps(answer, allow_nan=False)
        return answer["ledger"]

    def test_a_training_without_a_ledger_says_why(self):
        (self.ws / "artifacts" / "training_records" / "old" / "head").mkdir(parents=True)
        answer = self.get("runs", "old", "ledger")
        self.assertIsNone(answer["ledger"])
        self.assertIn("no ledger", answer["why"])
        self.write([], start={"version": 2})
        self.assertIn("newer version", self.get("runs", "t1", "ledger")["why"])
        with self.assertRaises(NotFound):
            self.get("runs", "nope", "ledger")
        with self.assertRaises(BadRequest):
            self.get("runs", "..", "ledger")
        with self.assertRaises(NotFound):
            self.get("runs", "old", "other")

    def test_nothing_recorded_one_batch_and_empty_frames(self):
        led = self.ledger([])
        self.assertEqual((led["seen"]["batches"], led["jumps"], led["recordings"], led["learn"]["kinds"]), (0, [], [], {}))
        self.assertIn("No batch has been recorded yet.", [c["text"] for c in led["start"]["checks"]])
        (self.ws / "artifacts" / "training_records" / "t1" / "ledger" / "steps.jsonl").unlink()
        self.assertEqual(self.get("runs", "t1", "ledger")["ledger"]["seen"]["batches"], 0)
        led = self.ledger([usual(5)])
        self.assertEqual((led["seen"]["batches"], led["seen"]["frames"], led["learn"]["x"]), (1, 4, [5]))
        self.assertEqual(led["learn"]["kinds"]["unknown"]["frames"], 4)                      # one batch is in the last half
        led = self.ledger([batch(b, [frame("a", idx=b, n=0, cm=0.0, found=0, dist=0.0)], cls=0.5, box=0.0) for b in range(6)])
        self.assertEqual((led["seen"]["no_labels"], led["seen"]["labels"], led["recordings"]), (6, 0, []))
        self.assertIsNone(led["learn"]["kinds"]["unknown"]["last"]["obj"])
        self.assertEqual(led["learn"]["kinds"]["unknown"]["last"]["bg"], 0.01)

    def test_counts_kinds_and_a_cut_off_line(self):
        rows = [batch(1, [frame("m", 7), frame("a", 1, used=0)], wait=1.0, time=2.0), batch(2, [frame("m", 7), frame("zz", 2)], wait=0.0, time=2.0)]
        led = self.ledger(rows, kinds={"m": "manual", "a": "auto"}, tail='{"b":3,"s":3,"f":[[', start={"kinds": {"manual_labels": {"planned": 1, "recordings": 3},
                                                                                                           "auto_labels": {"planned": 3, "recordings": 9}}})
        seen = led["seen"]
        self.assertEqual((seen["batches"], seen["frames"], seen["used"], seen["left_out"], seen["recordings"]), (2, 4, 3, 1, 3))
        self.assertEqual((seen["distinct_frames"], seen["repeated"], seen["wait_share"]), (3, 1, 0.2))
        self.assertEqual(seen["kinds"]["manual"], {"frames": 2, "frame_share": 0.5, "recordings": 1, "recording_share": 0.33333})
        self.assertEqual(seen["kinds"]["unknown"]["frames"], 1)                             # an id the index does not know
        self.assertEqual([(p["kind"], p["share"]) for p in led["planned"]], [("manual", 0.25), ("auto", 0.75)])

    def test_filler_frames_are_counted_but_are_no_recording(self):
        led = self.ledger([batch(1, [frame("a", box=None, n=0, found=0), frame("unknown", used=0)])])
        self.assertEqual((led["seen"]["frames"], led["seen"]["recordings"], led["seen"]["used"]), (2, 1, 1))

    def test_learning_is_added_up_per_kind_and_place(self):
        rows = [batch(1, [frame("m", n=1, cm=100.0)]), batch(10, [frame("m", n=1, cm=2.0, place=2, found=1), frame("m", n=3, cm=2.0, place=12, found=0, dist=5.0),
                                                                   frame("a", n=2, cm=None), frame("a", n=2, cm=8.0)])]
        k = self.ledger(rows, kinds={"m": "manual", "a": "auto"})["learn"]["kinds"]
        self.assertEqual(k["manual"]["last"], {"obj": 1.0, "bg": 0.01, "found": 0.25, "dist": 2.0})   # the first batch is not in the last half
        self.assertEqual(k["manual"]["place"]["obj"][1], 2.0)
        self.assertEqual(k["manual"]["place"]["frames"][9], 1)                              # 10 and later are counted together
        self.assertEqual(k["auto"]["last"]["obj"], 4.0)                                     # a broken (null) sum is left out
        self.assertEqual((k["manual"]["recordings"], k["manual"]["few"]), (1, True))

    def test_waiting_is_a_share_of_the_whole_batch_time(self):
        led = self.ledger([usual(1, wait=None, time=50.0), usual(2, wait=9.0, time=1.0), usual(3, wait=9.0, time=1.0)])
        self.assertEqual((led["seen"]["wait_share"], led["seen"]["wait"]), (0.9, [None, 0.9, 0.9]))

    def planted(self, lag: float, offset: float, times: int = 10) -> tuple:
        sums = [0.0] * 6
        for u, r in (((12.0, 0.0), (1.0, 0.0)), ((0.0, 5.0), (0.6, 0.8)), ((-8.0, 3.0), (0.0, 1.0)), ((-20.0, 0.0), (0.8, -0.6))):
            d = [-lag * u[k] + offset * r[k] for k in (0, 1)]

            def dot(a, b):
                return a[0] * b[0] + a[1] * b[1]
            for i, v in enumerate((1, dot(u, u), dot(u, r), dot(r, r), dot(d, u), dot(d, r))):
                sums[i] += v
        return tuple(v * times for v in sums)

    def test_a_planted_lag_and_range_offset_come_back(self):
        ids = {f"m{i}": "manual" for i in range(20)} | {f"a{i}": "auto" for i in range(20)}
        rows = [batch(1, [frame(rid, lag=self.planted(0.2 if k == "manual" else 0.0, 0.5)) for rid, k in ids.items()])]
        learn = self.ledger(rows, kinds=ids)["learn"]
        lag = learn["kinds"]["manual"]["lag"]
        self.assertEqual((lag["lag_s"], lag["offset_m"], lag["labels"], lag["recordings"]), (0.2, 0.5, 800, 20))
        self.assertAlmostEqual(lag["se_s"], 0.0, places=9)
        self.assertAlmostEqual(learn["kinds"]["auto"]["lag"]["lag_s"], 0.0, places=9)
        self.assertTrue(any("0.20 s" in s and "which one is not known" in s for s in learn["compare"]), learn["compare"])
        # all motion along the sight line: lag and offset cannot be told apart
        self.assertIsNone(L.solve_lag(4.0, 2.0, 1.0, -0.8, -0.4))

    def test_a_lag_needs_enough_labels_and_random_boxes_give_none(self):
        ids = {f"{i:012x}": "manual" for i in range(40)}
        few = self.ledger([batch(1, [frame(rid, lag=self.planted(0.2, 0.5, times=1)) for rid in ids])], kinds=ids)["learn"]["kinds"]["manual"]["lag"]
        self.assertEqual((few["lag_s"], few["se_s"], few["labels"]), (None, None, 160))
        rnd = random.Random(3)

        def noise(n: int = 30) -> tuple:
            sums = [float(n), 0.0, 0.0, 0.0, 0.0, 0.0]
            for _ in range(n):
                a, b = rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)
                u, r, d = (10 * math.cos(a), 10 * math.sin(a)), (math.cos(b), math.sin(b)), (rnd.gauss(0, 2), rnd.gauss(0, 2))
                for i, (p, q) in enumerate(((u, u), (u, r), (r, r), (d, u), (d, r)), 1):
                    sums[i] += p[0] * q[0] + p[1] * q[1]
            return tuple(sums)
        lag = self.ledger([batch(1, [frame(rid, lag=noise()) for rid in ids])], kinds=ids)["learn"]["kinds"]["manual"]["lag"]
        self.assertGreater(lag["se_s"], 0)
        self.assertLess(abs(lag["lag_s"]), max(0.02, 2 * lag["se_s"]))

    def test_kinds_are_compared_only_with_enough_recordings_of_both(self):
        ids = {f"m{i}": "manual" for i in range(19)} | {f"a{i}": "auto" for i in range(20)}
        learn = self.ledger([batch(1, [frame(rid) for rid in ids])], kinds=ids)["learn"]
        self.assertEqual((learn["compare"], learn["kinds"]["manual"]["few"], learn["kinds"]["auto"]["few"]), ([], True, False))

    def jumps(self, rows_at: dict[int, dict]) -> list:
        return self.ledger([rows_at.get(b, usual(b)) for b in range(1, 301)])["jumps"]

    def test_jumps_are_named_by_what_they_go_with(self):
        def four(b, **kw):
            return [frame(f"r{k}", idx=b, **kw) for k in range(4)]
        found = self.jumps({
            40: usual(40, cls=5.0, bad=2),
            90: batch(90, [frame(f"r{k}", idx=90, n=0, cm=0.0) for k in range(4)], cls=7.0),
            140: batch(140, [frame("r0", idx=140, cm=60.0), *four(140)[1:]], cls=6.0),
            190: batch(190, four(190, cm=12.0), cls=5.0),
            # the logged loss rose, the frames (a little uneven, as real ones are) did not
            240: batch(240, [frame("r0", idx=240, cm=2.6), *four(240)[1:]], cls=4.0),
        })
        got = {j["step"]: j["goes_with"] for j in found}
        self.assertEqual(got, {40: "broken values", 90: "few labels", 140: "one recording", 190: "all frames", 240: "not clear"})
        self.assertEqual([j["step"] for j in found], [90, 140, 40, 190, 240])                # the largest first
        one = next(j for j in found if j["step"] == 140)
        self.assertEqual(one["recordings"], [{"id": "r0", "frame": 140, "hash": "", "kind": "unknown"}])
        self.assertEqual(one["size"], 4.3333)
        self.assertIn("100 %", one["text"])

    def test_neighbouring_jumps_are_one_and_small_waves_none(self):
        self.assertEqual([j["step"] for j in self.jumps({100: usual(100, cls=5.0), 103: usual(103, cls=9.0), 120: usual(120, cls=5.0)})], [103, 120])
        self.assertEqual(self.jumps({100: usual(100, cls=1.4)}), [])                          # under 6 x the floor of 5 %
        self.assertEqual(L.find_jumps([float("nan")] * 5), [])

    def worth(self, steps: int = 20_000, fall: float = 100.0, start: float = 10.0, odd: dict[int, float] | None = None, spread: float = 0.15,
              kinds: tuple = ("manual",), factor: dict[str, float] | None = None) -> tuple[dict, list]:
        """A made-up run: 4 frames per batch, each place keeps its recording for 10 batches; the loss falls from
        ``start`` to 1; ``odd`` multiplies the loss of the n-th recording."""
        rnd = random.Random(1)
        ids: dict[str, str] = {}
        current: list = [None] * 4
        rows = []
        for s in range(steps):
            level = 1 + (start - 1) * math.exp(-s / fall)
            frames = []
            for place in range(4):
                if s % 10 == 0:
                    no = len(ids)
                    rid = f"{no:012x}"
                    ids[rid] = kinds[no % len(kinds)]
                    current[place] = (rid, math.exp(rnd.gauss(0, spread)) * (odd or {}).get(no, 1.0) * (factor or {}).get(ids[rid], 1.0))
                rid, own = current[place]
                frames.append(frame(rid, idx=s, cm=4 * level * own * math.exp(rnd.gauss(0, 0.1))))
            rows.append(batch(s + 1, frames))
        return self.ledger(rows, kinds=ids), list(ids)

    def test_a_falling_loss_alone_names_no_recording(self):
        led, _ = self.worth()
        self.assertLessEqual(len(led["recordings"]), 1, led["recordings"])
        self.assertIsNone(led["recordings_why"])

    def test_a_recording_far_above_its_own_kind_comes_first(self):
        # manual 1.4 x higher overall; one recording of each kind 2.5 x above its own kind, one of them in the fast fall
        led, ids = self.worth(odd={81: 2.5, 4000: 2.5}, kinds=("auto", "manual"), factor={"manual": 1.4})
        self.assertEqual({r["id"] for r in led["recordings"]}, {ids[81], ids[4000]})
        self.assertTrue(all(2.0 < r["ratio"] < 3.2 and r["frames"] == 10 and r["labels"] == 40 for r in led["recordings"]), led["recordings"])

    def test_a_wide_spread_is_not_a_list(self):
        led, _ = self.worth(steps=750, fall=1.0, start=1.0, spread=0.3)
        self.assertLessEqual(len(led["recordings"]), 2, led["recordings"])

    def test_a_short_run_or_a_rare_kind_says_why_nothing_is_listed(self):
        led, _ = self.worth(steps=20)
        self.assertEqual((led["recordings"], led["recordings_why"]), ([], "Too short to judge recordings: 20 batches, 100 are needed."))
        led = self.ledger([usual(b) for b in range(1, 201)])
        self.assertIn("No kind of label has 20 recordings", led["recordings_why"])

    def test_a_changed_file_is_read_again(self):
        folder = self.write([usual(1)])
        self.assertEqual(self.get("runs", "t1", "ledger")["ledger"]["seen"]["batches"], 1)
        with open(folder / "steps.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(usual(2)) + "\n")
        self.assertEqual(self.get("runs", "t1", "ledger")["ledger"]["seen"]["batches"], 2)
        self.assertLessEqual(len(L._CACHE), 2)

    def test_a_running_training_without_news_has_stopped(self):
        folder = self.write([usual(1)], start={"status": "running"})
        self.assertEqual(self.get("runs", "t1", "ledger")["ledger"]["start"]["status"], "running")
        for name in ("steps.jsonl", "start.json"):
            os.utime(folder / name, (1, 1))
        start = self.get("runs", "t1", "ledger")["ledger"]["start"]
        self.assertEqual(start["status"], "stopped without an end")
        self.assertTrue(any("over 30 minutes" in c["text"] for c in start["checks"]))

    def test_broken_values_are_counted_against_the_limit(self):
        rows = [usual(b, bad=1, bad_out=3, zero=1) for b in range(1, 4)]
        checks = self.ledger(rows, start={"settings": {"nan_limit": 3}})["start"]["checks"]
        texts = {c["text"]: c["level"] for c in checks}
        self.assertEqual(texts["3 of 3 batches had broken gradient values; the most in one epoch: 3, the limit is 3."], "bad")
        self.assertIn("Batches with broken numbers in the raw output of the last layer: 3.", texts)
        self.assertIn("Batches in which the class loss of the last layer was exactly 0: 3.", texts)


class StartCheck(unittest.TestCase):
    COUNTS: ClassVar = {"batches": 10, "bad_unknown": 0, "bad_batches": 0, "bad_epoch_max": 0, "bad_out": 0, "zero": 0}

    def said(self, start: dict, status: str = "finished", **counts: int) -> list[tuple[str, str]]:
        return [(c["level"], c["text"]) for c in C.checks(start, {**self.COUNTS, **counts}, status)]

    def faults(self, start: dict, status: str = "finished") -> str:
        start = {**start, "settings": {"nan_limit": 5, **start.get("settings", {})}}
        return " | ".join(f"{level}: {text}" for level, text in self.said(start, status) if level in ("look", "bad"))

    def weights(self, checkpoint: str | None = "c.ckpt", compared: bool = True, **part: int) -> dict:
        return {"settings": {"checkpoint": checkpoint}, "weights": {"compared": compared, "why": "no file", "parts": {"head": {"weights": 10, **part}}}}

    def test_weights(self):
        self.assertEqual(self.faults(self.weights(same=10)), "")
        self.assertEqual(self.faults(self.weights(None, compared=False)), "")
        self.assertIn("not compared with the checkpoint: no file", self.faults(self.weights(compared=False)))
        self.assertIn("head: of 10 weights, 2 not in the checkpoint, 1 of another shape.", self.faults(self.weights(same=7, missing=2, shape=1)))
        self.assertIn("bad: A checkpoint is named, but not one of 10", self.faults(self.weights(same=0, changed=10)))

    def test_warm_up(self):
        plan = {"planned_steps": 1000, "warmup_steps": 5000}
        self.assertIn("never passes 28 % of the planned rate", self.faults({"settings": plan, "steps": 10}, "running"))
        self.assertEqual(self.faults({"settings": {"planned_steps": 9000, "warmup_steps": 5000}}, "running"), "")
        ended = {"settings": {"planned_steps": 200_000, "warmup_steps": 5000, "time_limit": True}, "steps": 3000}
        self.assertIn("look: The run ended after 3000 steps, the warm-up takes 5000: it never passed 64 %", self.faults(ended))
        self.assertIn(("info", "The warm-up takes 5000 steps. The run has a time limit: where it ends is not known yet."), self.said(ended, "running"))
        self.assertIn(("info", "The length of the warm-up was not recorded."), self.said({"settings": {"warmup_steps": None}}))

    def test_gradients_that_were_not_recorded_are_not_called_clean(self):
        said = self.said({}, bad_unknown=10)
        self.assertIn(("info", "Broken gradient values were not recorded."), said)
        self.assertFalse([t for _, t in said if t.startswith("No broken gradient")])

    def test_protection_frozen_parts_ranks_and_stops(self):
        self.assertIn("is off.", self.faults({"settings": {"nan_limit": -1}}))
        self.assertEqual(self.faults({"settings": {"nan_limit": 0}}), "")
        self.assertIn("No protection against broken gradients was recorded", self.faults({"settings": {"nan_limit": None}}))
        frozen = self.said({"settings": {"nan_limit": 5, "frozen": ["lidar encoder", "start points"]}})
        self.assertIn(("look", "Not trained: start points."), frozen)
        self.assertIn(("info", "Not trained (encoders): lidar encoder."), frozen)
        self.assertIn("ran on 4 GPUs", self.faults({"ranks": 4}))
        self.assertIn("bad: The ledger stopped: disk full.", self.faults({"problems": ["disk full"]}, "ledger stopped"))
        self.assertIn("training stopped before its end", self.faults({}, "training stopped"))

    def test_epochs_and_empty_kinds(self):
        self.assertIn('The kind "manual" has 0 recordings', self.faults({"kinds": {"manual": {"planned": 0.05, "recordings": 0}}}))
        self.assertEqual(self.faults({"kinds": {"manual": {"planned": 0.0, "recordings": 0}}}), "")
        self.assertEqual(self.faults({"kinds": None, "weights": None, "settings": {}}), "")

    def test_the_last_epoch_counts_only_when_nothing_else_can_have_cut_it(self):
        def run(epochs: list, steps: int, planned: int | None = 300, limit: bool | None = None, status: str = "finished") -> str:
            return self.faults({"settings": {"epoch_steps": 100, "planned_steps": planned, "time_limit": limit}, "epochs": epochs, "steps": steps}, status)
        self.assertEqual(run([100, 100, 50], 300, planned=300), "")                          # cut by the planned steps
        self.assertEqual(run([100, 100, 50], 250, limit=True), "")                           # cut by the time limit
        self.assertEqual(run([100, 100, 50], 250, planned=None), "")
        self.assertNotIn("epoch", run([100, 100, 50], 250, status="training stopped"))
        self.assertIn("1 of 3 judged epochs ended early", run([100, 100, 50], 250, status="running"))   # only ended epochs are listed
        self.assertIn("had 100 of 200", self.faults({"settings": {"epoch_steps": 100, "epoch_batches": 200}, "epochs": [100]}, "running"))
        self.assertIn("1 of 3 judged epochs ended early; epoch 3 had 50 of 100", run([100, 100, 50], 250))
        self.assertIn("1 of 2 judged epochs ended early; epoch 1 had 40 of 100", run([40, 100, 100], 300, limit=True))

    def test_numbers_that_are_not_finite_make_no_claim(self):
        self.assertFalse(C.finite(math.nan) or C.finite(True) or C.finite(None))
        self.assertIsNone(C.div(1, 0))


if __name__ == "__main__":
    unittest.main()
