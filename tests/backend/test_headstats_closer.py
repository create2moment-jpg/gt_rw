"""Head in training, the closer looks: class and distance, time and signal, the pair (headstats/slices.py, frames_check.py, pair.py)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, ClassVar

import helpers  # noqa: F401  (puts the backend on the path)
from gtdebug_backend.ext import headstats as X
from gtdebug_backend.headstats import ledger as L
from gtdebug_backend.store import BadRequest, NotFound

EXTRAS = ["slices", "time", "signal", "print"]


def extra(**more: Any) -> dict:
    return {"dt": 0.5, "em": 5.0, "ed": 0.0, "ts": 0.5, "ff": 0, "sw": 0, "sig": {"lidar": 1.0, "camera": 2.0}, "nc": [3, 1], "ign": 1, **more}


def frame(rid: str, idx: int, place: int = 2, **more: Any) -> list:
    return [rid, idx, place, 1, 4, 2.0, 1.0, 100, 0.5, 2, 3.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, extra(**more)]


def batch(b: int, odd: dict | None = None, cls: float = 1.0, loss: float = 1.5, rids: tuple = ("r0", "r1", "r2", "r3")) -> dict:
    frames = [frame(rid, b, **(odd or {}) if k == 0 else {}) for k, rid in enumerate(rids)]
    return {"b": b, "s": b, "e": 0, "loss": loss, "cls": cls, "box": 0.5, "grad": 1.0, "clip": None, "bad": 0, "bad_out": 0, "zero": 0, "wait": 1.0, "time": 4.0,
            "lr": 1e-4, "f": frames}


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.ws = Path(t.name)
        self.app = NS(workspace_root=str(self.ws))

    def write(self, name: str, rows: list, start: dict | None = None, slices: list | None = None) -> None:
        folder = self.ws / "artifacts" / "training_records" / name / "ledger"
        folder.mkdir(parents=True)
        (folder / "start.json").write_text(json.dumps({"schema": L.SCHEMA, "version": 1, "status": "finished", "extras": EXTRAS, **(start or {})}), encoding="utf-8")
        (folder / "recordings.json").write_text(json.dumps({f"r{k}": {"hash": f"r{k}-full", "kind": "auto"} for k in range(4)}), encoding="utf-8")
        (folder / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if slices is not None:
            (folder / "slices.jsonl").write_text("".join(json.dumps(r) + "\n" for r in slices), encoding="utf-8")

    def get(self, *parts: str) -> Any:
        answer = X.handle(self.app, "GET", list(parts), {}, None)
        json.dumps(answer, allow_nan=False)
        return answer

    def ledger(self, rows: list, name: str = "a", **kw: Any) -> dict:
        self.write(name, rows, **kw)
        return self.get("runs", name, "ledger")["ledger"]

    def flags(self, led: dict) -> dict:
        return {k: led["time"][k] for k in ("bad_step", "mismatch", "too_fast", "no_reset")}


class Frames(Case):
    def test_a_clean_run_has_no_flag(self):
        led = self.ledger([batch(b) for b in range(1, 41)])
        self.assertEqual(self.flags(led), dict.fromkeys(("bad_step", "mismatch", "too_fast", "no_reset"), 0))
        self.assertEqual([(r["off"], r["silent"]) for r in led["signal"]["rows"]], [(0, 0), (0, 0)])
        texts = [c["text"] for c in led["start"]["checks"] if c["level"] == "fine"]
        self.assertIn("No broken time step in 160 frames.", texts)
        self.assertIn("No frame with a sensor signal far below the usual.", texts)
        self.assertEqual(led["slices"]["seen"], {"auto": [480, 160]})

    def test_each_planted_time_fault_is_counted_once(self):
        odd = {5: {"dt": -0.1, "ts": None}, 6: {"dt": 1.4, "ts": 1.4}, 7: {"ts": 0.9}, 8: {"em": 50.0}, 9: {"sw": 1}, 10: {"ff": 1}, 11: {"dt": None}}
        led = self.ledger([batch(b, odd.get(b)) for b in range(1, 41)])
        self.assertEqual(self.flags(led), {"bad_step": 3, "mismatch": 1, "too_fast": 1, "no_reset": 2})
        example = led["time"]["examples"][0]
        self.assertEqual((example["id"], example["hash"], example["frame"], example["what"], example["value"]), ("r0", "r0-full", 5, "bad_step", -0.1))
        self.assertTrue(any(c["level"] == "look" and c["text"].startswith("Of 160 frames") for c in led["start"]["checks"]))

    def test_the_first_frame_of_a_clip_and_a_run_of_another_rate_are_not_faults(self):
        rows = [batch(b) for b in range(1, 21)]
        for r in rows:
            r["f"][0] = frame("r0", r["b"], place=1, dt=9.0, ff=1, sw=1)
        rows += [batch(b, {"dt": 0.25, "ts": 0.25, "em": 2.0}, rids=("rx", "r1", "r2", "r3")) for b in range(21, 41)]
        # "rx" has its own steady rate: off the run's middle but not off its recording's
        self.assertEqual(self.flags(self.ledger(rows)), dict.fromkeys(("bad_step", "mismatch", "too_fast", "no_reset"), 0))

    def test_silent_and_switched_off_sensors(self):
        odd = {5: {"sig": {"lidar": 0.0, "camera": 2.0}}, 6: {"sig": {"lidar": 0.01, "camera": 2.0}}}
        led = self.ledger([batch(b, odd.get(b)) for b in range(1, 41)])
        lidar = next(r for r in led["signal"]["rows"] if r["sensor"] == "lidar")
        self.assertEqual((lidar["frames"], lidar["off"], lidar["silent"]), (160, 1, 1))       # exactly 0 is on purpose
        self.assertEqual([(e["frame"], e["sensor"]) for e in led["signal"]["examples"]], [(6, "lidar")])

    def test_a_spread_that_grows_during_the_training_is_not_silence(self):
        def grown(b: int) -> dict:
            usual = 10 ** (b / 600 - 1)                                       # 0.1 at the start, 10 times that every 600 batches
            return {"sig": {"lidar": usual, "camera": 100 * usual}}

        rows = [batch(b) for b in range(1, 1201)]
        for r in rows:
            r["f"] = [frame(f[0], f[1], **grown(r["b"])) for f in r["f"]]
        self.assertEqual([r["silent"] for r in self.ledger(rows)["signal"]["rows"]], [0, 0])
        late = rows[1100]
        late["f"][2] = frame("r2", late["b"], sig={"lidar": 0.02 * grown(late["b"])["sig"]["lidar"], "camera": grown(late["b"])["sig"]["camera"]})
        got = self.ledger(rows, name="b")["signal"]
        self.assertEqual([(e["sensor"], e["id"]) for e in got["examples"]], [("lidar", "r2")])

    def test_each_camera_is_judged_on_its_own(self):
        rows = [batch(b) for b in range(1, 41)]
        for r in rows:
            r["f"] = [frame(f[0], f[1], cam=[2.0, 0.001 if r["b"] == 7 and f[0] == "r1" else 2.0, 2.0]) for f in r["f"]]
        got = self.ledger(rows)["signal"]
        self.assertEqual({r["sensor"]: r["silent"] for r in got["rows"]}, {"camera 1 of 3": 0, "camera 2 of 3": 1, "camera 3 of 3": 0, "lidar": 0})
        self.assertEqual([(e["sensor"], e["frame"]) for e in got["examples"]], [("camera 2 of 3", 7)])

    def test_a_value_that_is_missing_does_not_shift_the_others(self):
        odd = {5: {"sig": {"lidar": 1.0, "camera": None}}, 6: {"sig": {"lidar": 1.0}}, 7: {"cam": [1.0, None]}}
        got = self.ledger([batch(b, odd.get(b)) for b in range(1, 41)])["signal"]
        self.assertEqual([r["silent"] + r["off"] for r in got["rows"]], [0] * len(got["rows"]))
        self.assertEqual(next(r for r in got["rows"] if r["sensor"] == "lidar")["frames"], 160)

    def test_jumps_and_recordings_name_them(self):
        odd = {150: {"dt": -1.0}, 250: {"sig": {"lidar": 0.001, "camera": 2.0}}}
        rows = [batch(b, odd.get(b), cls=6.0 if b in odd else 1.0) for b in range(1, 301)]
        self.assertEqual([j["goes_with"] for j in sorted(self.ledger(rows)["jumps"], key=lambda j: j["step"])], ["broken time step", "sensor without signal"])

    def test_an_older_ledger_says_so_and_has_no_empty_parts(self):
        rows = [batch(b) for b in range(1, 11)]
        for r in rows:
            r["f"] = [f[:17] for f in r["f"]]
        self.write("a", rows)
        path = self.ws / "artifacts" / "training_records" / "a" / "ledger" / "start.json"
        path.write_text(json.dumps({"schema": L.SCHEMA, "version": 1, "status": "finished"}), encoding="utf-8")
        led = self.get("runs", "a", "ledger")["ledger"]
        self.assertEqual((led["time"], led["signal"], led["slices"]), (None, None, None))
        self.assertEqual([c["text"] for c in led["start"]["checks"] if "older" in c["text"]], ["Not recorded (older training): time steps and own motion and sensor signal."])


class Slices(Case):
    def test_the_last_half_is_added_up_with_grey_cells_and_false_boxes(self):
        def flush(b0: int, b1: int, found: int) -> dict:
            return {"b0": b0, "b1": b1, "kinds": {"auto": {"c": [[0, 0, 1, 150, 30.0, found, 75.0, 12], [0, 0, 2, 10, 5.0, 5, 5.0, 3], [1, 3, 0, 50, 10.0, 5, 100.0, 4]],
                                                        "fb": [[0, 0, 7]]}}}
        led = self.ledger([batch(1)], slices=[flush(1, 50, 0), flush(51, 100, 60), flush(101, 150, 90), {"b0": 151}],
                          start={"classes": ["car"], "bins": {"range": [30, 60, 100], "length": [1.5, 6]}})
        rows = led["slices"]["rows"]
        car = rows[0]
        self.assertEqual((car["class"], car["range"], car["labels"], car["found"], car["obj"], car["dist"], car["recordings_at_least"], car["grey"]),
                         (0, 0, 320, 0.5, 0.21875, 0.5, 12, False))                 # the first half is left out
        self.assertTrue(rows[1]["grey"])
        self.assertEqual([(r["class"], r["length"], r["labels"]) for r in led["slices"]["length"]], [(0, 1, 300), (0, 2, 20), (1, 0, 100)])
        self.assertEqual(car["false"], 14)


class Pair(Case):
    PRINT: ClassVar = {"fingerprint": {"decoder": "abc"}, "settings": {"seed": 1, "data_seed": 1}}

    def pair(self, a: list, b: list, start_a: dict | None = None, start_b: dict | None = None) -> dict:
        self.write("a", a, start=start_a if start_a is not None else self.PRINT)
        self.write("b", b, start=start_b if start_b is not None else self.PRINT)
        return self.get("runs", "a", "pair", "b")

    def test_same_start_and_same_data(self):
        got = self.pair([batch(b) for b in range(1, 21)], [batch(b) for b in range(1, 16)])
        self.assertEqual((got["fair"], got["weights"], got["seed"], got["same_data_until"], got["same_loss_until"]), (True, "same", "same", 15, 15))
        self.assertEqual(got["said"][0], "Same start and same data: a fair pair.")

    def test_other_data_and_a_drifting_loss(self):
        got = self.pair([batch(b, loss=1.5 + (b >= 5)) for b in range(1, 21)], [batch(b, rids=("r1", "r0", "r2", "r3") if b >= 12 else ("r0", "r1", "r2", "r3")) for b in range(1, 21)])
        self.assertEqual((got["fair"], got["same_data_until"], got["same_loss_until"]), (False, 11, 4))
        self.assertEqual(got["said"][0], "Same seed, but other recordings from batch 12 on: not a fair pair. Use the same batch size and number of workers.")
        self.assertTrue(any("normal even with the same seed" in s for s in got["said"]))

    def test_other_seed_or_weights(self):
        got = self.pair([batch(1)], [batch(1)], start_b={**self.PRINT, "settings": {"seed": 2, "data_seed": 1}})
        self.assertEqual((got["fair"], got["said"][0]), (False, "Other seed: the difference can come from the seed."))
        got = X.handle(self.app, "GET", ["runs", "a", "pair", "a"], {}, None)
        self.assertTrue(got["fair"])

    def start(self, data_seed: Any) -> dict:
        return {**self.PRINT, "settings": {"seed": 1, "data_seed": data_seed}}

    def test_another_seed_of_the_data_order(self):
        got = self.pair([batch(1)], [batch(1, rids=("r1", "r0", "r2", "r3"))], start_b=self.start(2))
        self.assertEqual((got["fair"], got["seed"], got["data_seed"]), (False, "same", "other"))
        self.assertEqual(got["said"][0], "The order of the data had another seed from the start: not a fair pair. Give both trainings the same Random seed in the form.")
        self.assertFalse(any("workers" in s for s in got["said"]))

    def test_one_missing_data_seed_leaves_it_to_the_data(self):
        got = self.pair([batch(1)], [batch(1)], start_b=self.start(None))
        self.assertEqual((got["fair"], got["data_seed"], got["said"][0]), (True, "unknown", "Same start and same data: a fair pair."))

    def test_without_either_data_seed_it_says_so(self):
        got = self.pair([batch(1)], [batch(1)], start_a=self.start(None), start_b={**self.PRINT, "settings": {"seed": 1}})
        self.assertEqual((got["fair"], got["said"][0]), (None, "Not known whether this is a fair pair: the seed of the data order was not recorded."))

    def test_what_was_not_recorded_is_not_known(self):
        got = self.pair([batch(1)], [batch(1)], start_a={}, start_b={})
        self.assertEqual((got["fair"], got["weights"], got["seed"]), (None, "unknown", "unknown"))
        self.assertTrue(got["said"][0].startswith("Not known"))
        (self.ws / "artifacts" / "training_records" / "old").mkdir()
        self.assertIn("no ledger", self.get("runs", "a", "pair", "old")["said"][0])
        with self.assertRaises(NotFound):
            self.get("runs", "a", "pair", "nope")
        with self.assertRaises(BadRequest):
            self.get("runs", "a", "pair", "..")


class Heldout(Case):
    def test_the_route_reads_the_result_or_says_why_not(self):
        (self.ws / "artifacts" / "training_records" / "a").mkdir(parents=True)
        self.assertIsNone(self.get("runs", "a", "heldout")["heldout"])
        for bad in ("nope", ".."):
            with self.assertRaises(NotFound):
                self.get("runs", bad, "heldout")


if __name__ == "__main__":
    unittest.main()
