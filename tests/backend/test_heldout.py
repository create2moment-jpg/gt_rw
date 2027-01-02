"""The check of every saved checkpoint on the same unseen recordings (tools/training_recorder/heldout*.py, headstats/heldout.py).

The dataset listing and the capture are stand-ins that write small bundles; the measuring, the refusals, the resume and the
files are the real ones. No torch."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from gtdebug_backend.headstats import heldout as B
from helpers import WS

sys.path.insert(0, str(Path(WS) / "tools" / "training_recorder"))
import heldout as H  # pyrefly: ignore[missing-import]
import heldout_list as LL  # pyrefly: ignore[missing-import]
import heldout_record as R  # pyrefly: ignore[missing-import]

VAL = [hashlib.sha256(f"val{i}".encode()).hexdigest() for i in range(40)]
TEST = [hashlib.sha256(f"test{i}".encode()).hexdigest() for i in range(5)]
LABELS = 10                     # per frame


def frame(recording: int, index: int, hit: float, false: int) -> dict[str, Any]:
    """``hit``: share of the labels that get a box (which ones depends only on place and label, so a better checkpoint
    keeps the boxes of a worse one). Label 9 of each frame is far."""
    gt = [{"id": str(k), "cls": k % 2, "center": [60.0 if k == 9 else 5.0 * k, 10.0 * (k == 9), 0.0]} for k in range(LABELS)]
    det = []
    for k, g in enumerate(gt):
        draw = int(hashlib.sha256(f"{recording}.{index}.{k}".encode()).hexdigest()[:8], 16) / 2**32
        if draw < hit:
            det.append({"cls": g["cls"], "score": 0.9 - 0.001 * k, "center": g["center"]})
    det += [{"cls": 0, "score": 0.5 - 0.01 * k, "center": [-40.0, 8.0 * k, 0.0]} for k in range(false)]
    for i, d in enumerate(det):
        d["id"] = i
    return {"gt": gt, "detections": det}


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """Each frame content is written once; the captures of all tests link to it (writing thousands of files is slow here)."""
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.pool = Path(d.name)
        cls.written: dict[tuple, Path] = {}
        cls.looked: dict[int, dict] = {}
        real = H.M.T.look

        def look(run: Path, seq: str, index: int) -> dict:         # links share a file number: each content is read and matched once
            number = os.stat(run / "frames" / seq / f"{index:06d}.json").st_ino
            if number not in cls.looked:
                cls.looked[number] = real(run, seq, index)
            return cls.looked[number]

        cls.addClassCleanup(setattr, H.M.T, "look", real)
        H.M.T.look = look

    def frame_file(self, at: Path, *what: Any) -> None:
        if (have := self.written.get(what)) is None:
            have = self.written[what] = self.pool / f"{len(self.written)}.json"
            have.write_text(json.dumps(frame(*what)), encoding="utf-8")
        os.link(have, at)

    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.ws = Path(d.name)
        self.root, self.runs, self.data = self.ws / "training_records", self.ws / "runs", self.ws / "data"
        self.data.mkdir()
        self.val, self.test = list(VAL), list(TEST)
        self.train: list[str] | None = [hashlib.sha256(b"train").hexdigest()]
        self.rule = ["made.up usage=TEST"]
        self.addCleanup(setattr, H.M.T.change, "__defaults__", H.M.T.change.__defaults__)
        H.M.T.change.__defaults__ = (100,)       # fewer draws: the tests read signs and order, not the third digit
        self.captures: list[list[str]] = []
        self.per_hash, self.listed_with = 1, []
        self.broken: set[int] = set()
        self.addCleanup(setattr, H.subprocess, "run", H.subprocess.run)
        H.subprocess.run = self.fake      # type: ignore[assignment]
        self.training("t", {0: (0.0, 0), 100: (0.3, 3), 300: (0.6, 3), 1000: (0.8, 3)})

    def training(self, name: str, steps: dict[int, tuple[float, int]], seen: list[str] | None = None) -> Path:
        """A checkpoint file holds what the fake capture finds with it: (share found, false boxes per frame)."""
        folder = self.root / name
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "ledger").mkdir()
        for step, what in steps.items():
            (folder / "checkpoints" / f"step_{step:07d}.ckpt").write_text(json.dumps(what), encoding="utf-8")
        (folder / "ledger" / "start.json").write_text(json.dumps({"status": "finished", "settings": {"config": "cfg_of_the_training"}}), encoding="utf-8")
        (folder / "ledger" / "recordings.json").write_text(json.dumps({f"r{i}": {"hash": h} for i, h in enumerate(seen or [TEST[0][::-1]])}), encoding="utf-8")
        return folder

    def fake(self, cmd: list[str], check: bool = False, **kw: Any) -> SimpleNamespace:
        arg = lambda name: cmd[cmd.index(name) + 1]  # noqa: E731
        if cmd[2] == str(H.LIST_TOOL):
            self.listed_with.append((arg("--name"), arg("--version")))
            have = {"part": self.val, "all": self.val, "test": self.test, "train": self.train, "rule": self.rule}
            return SimpleNamespace(returncode=0, stdout=json.dumps(have), stderr="")
        self.captures.append(cmd)
        ckpt = Path(arg("--checkpoint"))
        if int(ckpt.stem.split("_")[1]) in self.broken:
            return SimpleNamespace(returncode=3)
        hit, false = json.loads(ckpt.read_text(encoding="utf-8"))
        run, seqs = self.runs / arg("--run_id"), []
        assert "--sequences" not in cmd      # a number would cut a hash that holds several recordings
        for sha, k in [(h, k) for h in arg("--split_sha").split(",") for k in range(self.per_hash)]:
            seq = f"seq_{sha[:12]}_{k}"
            (run / "frames" / seq).mkdir(parents=True)
            for i in range(int(arg("--max_frames"))):
                # "almost no boxes" (hit 0, no false ones): nothing at all
                self.frame_file(run / "frames" / seq / f"{i:06d}.json", int(sha[:6], 16), i, hit, false)
            seqs.append({"id": seq, "split_sha": sha, "frames": [{"index": i} for i in range(int(arg("--max_frames")))]})
        (run / "manifest.json").write_text(json.dumps({"model": {"classes": ["first", "second"], "score_threshold": 0.3},
                                                       "source": {"split": arg("--split")}, "sequences": seqs}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def go(self, *more: str, training: str = "t") -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = H.main(["--training", training, "--root", str(self.root), "--runs", str(self.runs), "--data", str(self.data),
                           "--dataset-name", "made_up", "--dataset-version", "3", "--frames", "4", *more])
        return code, out.getvalue()

    def result(self, training: str = "t", folder: str = "heldout") -> dict[str, Any]:
        return json.loads((self.root / training / folder / "result.json").read_text(encoding="utf-8"))

    def shares(self, doc: dict[str, Any], group: str = "all") -> list[float]:
        return [r["groups"][group]["share"] for r in doc["rows"] if r["groups"]]

    def test_better_and_worse_checkpoints_are_found_in_the_right_order(self) -> None:
        code, text = self.go("--frames", "12")      # more than ten, so that there are later frames too
        self.assertEqual(code, 0, text)
        doc = self.result()
        self.assertEqual((doc["status"], doc["reference_step"], doc["recordings"], doc["frames"]), ("finished", 100, 30, 360))
        self.assertEqual([r["state"] for r in doc["rows"]], ["too_few", "ok", "ok", "ok"])
        self.assertIsNone(doc["rows"][0]["groups"])
        self.assertEqual(self.shares(doc), sorted(self.shares(doc)))
        for group in ("far", "frames_1_10", "frames_11_on", "class:first", "class:second"):
            self.assertEqual(len(self.shares(doc, group)), 3, group)
        best = doc["rows"][3]["groups"]["all"]
        self.assertTrue(0 < best["low"] < best["change"] < best["high"], best)
        self.assertIn("Step 1000 finds", " ".join(doc["sentences"]))
        self.assertIn("Step 0: too few boxes to compare.", doc["sentences"])
        self.assertNotIn("best", " ".join(doc["sentences"]))
        cmd = self.captures[0]
        self.assertIn("cfg_of_the_training", cmd)
        self.assertEqual((cmd[cmd.index("--split") + 1], cmd[cmd.index("--level") + 1], cmd[cmd.index("--run_id") + 1]), ("VALIDATION", "minimal", "t_step_0"))
        self.assertEqual(cmd[-1], "loomy_data_config.local_dataset_version={Usage.VALIDATION: 3}")

    def test_the_same_number_of_false_boxes_for_every_step(self) -> None:
        self.training("f", {100: (0.5, 2), 300: (0.5, 6)})
        self.assertEqual(self.go(training="f")[0], 0)
        doc = self.result("f")
        self.assertEqual([round(r["false_per_frame"], 2) for r in doc["rows"]], [2.0, 2.0])
        self.assertEqual(doc["rows"][1]["groups"]["all"]["change"], 0.0)
        self.assertEqual(self.go("--false-per-frame", "1", training="f")[0], 0)
        self.assertEqual([round(r["false_per_frame"], 2) for r in self.result("f")["rows"]], [1.0, 1.0])

    def test_a_fall_is_said_and_steps_alike_are_said_to_be_alike(self) -> None:
        self.training("fall", {100: (0.4, 3), 300: (0.8, 3), 1000: (0.5, 3)})
        self.go(training="fall")
        said = " ".join(self.result("fall")["sentences"])
        self.assertRegex(said, r"Step 1000 finds \d+\.\d points less than step 300 \(range \d+\.\d to \d+\.\d\)\.")
        self.training("flat", {100: (0.6, 3), 300: (0.6, 3), 1000: (0.6, 3)})
        self.go(training="flat")
        self.assertEqual(self.result("flat")["sentences"], ["No two steps differ by more than the range."])

    def test_a_plateau_is_named(self) -> None:
        self.training("p", {100: (0.2, 3), 300: (0.7, 3), 1000: (0.7, 3)})
        self.go(training="p")
        self.assertIn("From step 300 on no difference larger than the range.", self.result("p")["sentences"])

    def test_few_recordings_give_no_conclusion(self) -> None:
        self.assertEqual(self.go("--recordings", "5")[0], 0)
        doc = self.result()
        self.assertIn("no conclusion", doc["sentences"][0])
        self.assertNotIn("points more", " ".join(doc["sentences"]))
        self.assertIsNone(doc["rows"][3]["groups"]["all"]["low"])

    def test_no_checkpoint_with_boxes(self) -> None:
        self.training("random", {0: (0.0, 0), 20: (0.0, 0)})
        code, text = self.go(training="random")
        self.assertEqual(code, 0, text)
        self.assertIn("NO COMPARISON", text)
        doc = self.result("random")
        self.assertEqual(([r["state"] for r in doc["rows"]], doc["reference_step"]), (["too_few", "too_few"], None))
        self.assertIn("No checkpoint has enough boxes", doc["sentences"][0])

    def started(self, *extra: str, training: str = "t", name: str = "2027_01_01_000000_72_record_training", after: str = "training runs") -> None:
        """The log line ``run.py`` writes when it starts a training, as ``logged()`` keeps it."""
        folder = self.root.resolve() / training / "project"
        log = self.ws / "command_runs" / name / "log.txt"
        log.parent.mkdir(parents=True)
        cmd = ("python -B -m gtdebug_capture.train_stats --config_name c --run_mode long --output_folder "
               f"{folder} --overrides run_mode=LONG trainer.max_steps=20 {' '.join(extra)}")
        log.write_text(f"10:00:00 [training] {cmd}\n10:00:00 {after}\n", encoding="utf-8")

    def passed(self) -> list[str]:
        cmd = self.captures[-1]
        return cmd[cmd.index("--overrides") + 1:]

    def test_settings_that_change_the_model_go_to_every_capture(self) -> None:
        self.started("training_config.seed=3", "training_config.head.num_queries=300", "loomy_data_config.batch_size_train=2",
                     "loomy_data_config.local_dataset_name=theirs", "loomy_data_config.local_dataset_version={Usage.TRAINING: 13, Usage.VALIDATION: 9}")
        self.started("training_config.head.num_queries=7", name="2027_01_02_000000_72_record_training", after="[training] only shown, nothing was started")
        self.started("training_config.head.num_queries=8", training="other", name="2027_01_03_000000_72_record_training")
        code, text = self.go()
        self.assertEqual(code, 0, text)
        self.assertEqual(self.passed(), ["training_config.head.num_queries=300", "loomy_data_config.local_dataset_version={Usage.VALIDATION: 9}"])
        self.assertNotIn("batch_size", " ".join(self.result()["notes"]))
        self.assertEqual(self.listed_with, [("theirs", "9")])
        doc = self.result()
        self.assertEqual((doc["dataset"], doc["dataset_version"]), ("theirs", 9))
        self.assertIn("training_config.head.num_queries", " ".join(doc["notes"]))

    def test_the_record_in_the_training_folder_wins_over_the_log(self) -> None:
        self.started("training_config.head.num_queries=7")
        own = self.root / "t" / "started.json"
        own.write_text(json.dumps({"overrides": ["training_config.head.num_queries=300", "trainer.max_steps=20"]}), encoding="utf-8")
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.passed()[0], "training_config.head.num_queries=300")
        shutil.rmtree(self.root / "t" / "heldout")
        shutil.rmtree(self.runs)
        own.write_text('{"overrides": [1', encoding="utf-8")                 # cut off: the log is asked
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.passed()[0], "training_config.head.num_queries=7")

    def test_a_setting_a_capture_cannot_take_stops_the_check(self) -> None:
        self.started("~training_config.head", "+trainer.extra=1")
        code, text = self.go()
        self.assertEqual((code, self.captures), (2, []))
        self.assertIn("another model", text)
        self.assertIn("~training_config.head", text)

    def test_a_start_that_is_not_on_record_is_said(self) -> None:
        self.assertEqual(self.go()[0], 0)
        self.assertIn("not on record", " ".join(self.result()["notes"]))
        self.assertEqual((self.listed_with, self.passed()), ([("made_up", "3")], ["loomy_data_config.local_dataset_version={Usage.VALIDATION: 3}"]))

    def test_all_recordings_of_a_hash_run_and_a_step_with_other_frames_is_not_compared(self) -> None:
        self.per_hash = 2
        self.assertEqual(self.go()[0], 0)
        self.assertEqual((self.result()["recordings"], self.result()["frames"]), (60, 240))
        shutil.rmtree(self.root / "t" / "heldout")
        shutil.rmtree(self.runs)
        real, self.per_hash = self.fake, 2

        def fewer(cmd: list[str], check: bool = False, **kw: Any) -> SimpleNamespace:
            self.per_hash = 1 if "step_0000300" in " ".join(cmd) else 2
            return real(cmd, check, **kw)

        H.subprocess.run = fewer       # type: ignore[assignment]
        self.assertEqual(self.go()[0], 1)
        self.assertEqual([r["state"] for r in self.result()["rows"]], ["too_few", "ok", "failed", "ok"])
        self.assertIn("other frames", self.result()["rows"][2]["why"])

    def test_only_validation_data(self) -> None:
        for split in ("TEST", "TINY_TEST", "TINY_VAL", "TRAINING", "TRAIN", "test"):
            code, text = self.go("--split", split)
            self.assertEqual(code, 2, split)
            self.assertIn("only validation data", text)
        self.assertEqual((self.captures, (self.root / "_heldout").exists()), ([], False))

    def test_a_listed_recording_of_the_test_part_is_refused(self) -> None:
        self.test = self.val
        code, text = self.go()
        self.assertEqual((code, self.captures), (2, []))
        self.assertIn("are in the test part", text)
        self.assertFalse((self.root / "_heldout").exists())

    def test_a_recording_the_training_has_seen_is_refused_with_the_count(self) -> None:
        self.training("seen", {100: (0.5, 3)}, seen=VAL)
        code, text = self.go(training="seen")
        self.assertEqual((code, self.captures), (2, []))
        self.assertIn("30 of the 30 recordings", text)

    def test_the_list_is_the_same_for_every_training_and_never_drawn_again(self) -> None:
        self.go()
        path = next((self.root / "_heldout").glob("made_up_3_30_*.json"))
        first = path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(first)["hashes"], sorted(VAL, key=lambda h: hashlib.sha256(h.encode()).hexdigest())[:30])
        self.training("other", {100: (0.5, 3)})
        self.val = [*VAL, hashlib.sha256(b"new").hexdigest()]
        self.assertEqual(self.go(training="other")[0], 0)
        self.assertEqual(path.read_text(encoding="utf-8"), first)
        self.val = VAL[:10]
        code, text = self.go(training="other")
        self.assertEqual(code, 2)
        self.assertIn("not drawn again", text)
        path.write_text("{", encoding="utf-8")
        self.assertEqual(self.go()[0], 2)
        self.assertEqual(path.read_text(encoding="utf-8"), "{")

    def test_another_filter_rule_has_its_own_list(self) -> None:
        self.go()
        self.rule, self.val = ["other.rule usage=TEST"], VAL[5:]
        self.assertEqual(self.go("--frames", "5")[0], 0)
        self.assertEqual(len(list((self.root / "_heldout").glob("made_up_3_30_*.json"))), 2)

    def test_too_few_usable_recordings_are_said_before_any_capture(self) -> None:
        self.val = VAL[:12]
        code, text = self.go()
        self.assertEqual(code, 0, text)
        before = text.split("capture starts")[0]
        self.assertIn("Only 12 recordings of the validation part pass the label filter (30 asked).", before)
        self.assertIn("no conclusion will be possible", before)

    def test_recordings_of_one_hash_are_drawn_and_counted_together(self) -> None:
        self.per_hash = 2
        self.assertEqual(self.go("--recordings", "15")[0], 0)
        doc = self.result()
        self.assertEqual(doc["recordings"], 30)                         # 30 sequences, but 15 separate draws: under 20
        self.assertIn("Only 15 separate recordings", doc["sentences"][0])
        pooled = H.M.pooled({"all": {"h_a": [1, 2], "h_b (part 2)": [3, 4], "g_a": [0, 1]}},
                            {"sequences": [{"id": "h_a", "split_sha": "h"}, {"id": "h_b (part 2)"}]})
        self.assertEqual(pooled, {"all": {"h": [4, 6], "g_a": [0, 1]}})

    def test_a_ledger_that_stopped_early_needs_parts_that_share_nothing(self) -> None:
        start = self.root / "t" / "ledger" / "start.json"
        start.write_text(json.dumps({"status": "ledger stopped", "settings": {"config": "c"}}), encoding="utf-8")
        code, text = self.go()
        self.assertEqual(code, 0, text)
        self.assertIn("share no recording", " ".join(self.result()["notes"]))
        for train, word in (([VAL[39]], "both the training and the validation part"), (None, "cannot be listed")):
            self.train = train
            code, text = self.go()
            self.assertEqual(code, 2, text)
            self.assertIn(word, text)
        (self.root / "t" / "ledger" / "recordings.json").unlink()
        self.assertEqual(self.go()[0], 2)

    def test_a_fine_tune_says_what_is_not_known_about_its_start(self) -> None:
        self.started("train_checkpoint=/somewhere/start.ckpt")
        self.assertEqual(self.go()[0], 0)
        self.assertIn("Which recordings its starting checkpoint has seen is not known.", self.result()["notes"])

    def test_data_settings_of_a_manual_only_fine_tune_stay_behind(self) -> None:
        tuned = ["loomy_data_config.iterator_configs.sparse_detection_manual.weight=1.0",
                 "loomy_data_config.iterator_configs.sparse_detection_auto.weight=0.0",
                 "loomy_data_config.iterator_configs.sparse_detection_manual.recording_filter_function_name=filter_recordings_for_finetuning",
                 "loomy_data_config.recordings={Usage.TRAINING: [abc]}", "loomy_data_config.seed=1", "loomy_data_config.repeat=True",
                 "loomy_data_config.shuffle_level=FRAME", "loomy_data_config.shuffle_across_n_recordings=4", "loomy_data_config.dataset_split=TRAINING",
                 "loomy_data_config.predict_usage=TRAINING", "loomy_data_config.dataset_version={Usage.TRAINING: 13}",
                 "data_config.sequence_length=4", "trainer.max_epochs=4", "training_config.lr_scheduler_config.learning_rate=1e-5"]
        kept = ["loomy_data_config.default_synchronization_time_window=[1,2]", "training_config.head.num_queries=300"]
        passed, cannot, left = R.model_settings([*tuned, *kept])
        self.assertEqual((passed, cannot), (kept, []))
        self.assertEqual(len(left), 11)
        self.assertIn("loomy_data_config.recordings", left)
        self.assertEqual(R.model_settings(["~loomy_data_config.input_stream_configs"])[1], ["~loomy_data_config.input_stream_configs"])

    def test_a_failed_step_is_named_and_only_it_is_captured_again(self) -> None:
        self.broken = {300}
        code, text = self.go()
        self.assertEqual((code, len(self.captures)), (1, 4))
        self.assertIn("PARTLY", text)
        doc = self.result()
        self.assertEqual((doc["status"], [r["state"] for r in doc["rows"]]), ("partly", ["too_few", "ok", "failed", "ok"]))
        self.assertTrue(any(s.startswith("Step 300 failed") for s in doc["sentences"]))
        self.broken = set()
        code, text = self.go()
        self.assertEqual((code, len(self.captures), self.result()["status"]), (0, 5, "finished"))

    def test_resume_repeats_nothing_and_other_settings_make_new_runs(self) -> None:
        self.go()
        self.assertEqual((self.go()[0], len(self.captures)), (0, 4))
        self.go("--frames", "14")
        self.assertEqual(len(self.captures), 8)
        self.assertTrue((self.runs / "t_step_100_2").is_dir())
        (self.root / "t" / "checkpoints" / "step_0000100.ckpt").write_text(json.dumps([0.4, 3]), encoding="utf-8")
        self.go("--frames", "14")
        self.assertEqual(len(self.captures), 9)

    def test_a_capture_that_was_interrupted_is_not_used(self) -> None:
        self.go()
        shutil.rmtree(self.runs / "t_step_300" / "frames")
        self.go()
        self.assertEqual(len(self.captures), 5)
        self.assertEqual(self.result()["rows"][2]["run"], "t_step_300_2")

    def test_rehearsal_is_small_and_leaves_the_real_result_alone(self) -> None:
        code, text = self.go("--mode", "rehearse")
        self.assertEqual(code, 0, text)
        self.assertIn("REHEARSAL DONE", text)
        doc = self.result(folder="heldout_rehearse")
        self.assertEqual(([r["step"] for r in doc["rows"]], doc["recordings"], doc["frames_per_recording"], doc["rehearsal"]), ([0, 1000], 2, 5, True))
        self.assertFalse((self.root / "t" / "heldout").exists())
        self.assertTrue((self.runs / "t_rehearse_step_1000").is_dir())

    def test_settings_that_cannot_work(self) -> None:
        for more in (["--steps", "7"], ["--steps", "x"], ["--recordings", "0"], ["--frames", "-1"], ["--false-per-frame", "nan"],
                     ["--data", str(self.ws / "no")], ["--parallel", "99"]):
            self.assertEqual(self.go(*more)[0], 2, more)
        self.assertEqual(self.go(training="nobody")[0], 2)
        shutil.rmtree(self.root / "t" / "checkpoints")
        self.assertIn("no saved checkpoints", self.go()[1])

    def test_the_result_is_written_whole_after_every_step(self) -> None:
        seen: list[str] = []
        real = self.fake

        def watching(cmd: list[str], check: bool = False, **kw: Any) -> SimpleNamespace:
            if cmd[2] != str(H.LIST_TOOL):
                doc = self.result()
                seen.append(f"{doc['status']} {sum(r['state'] == 'waiting' for r in doc['rows'])}")
            return real(cmd, check, **kw)

        H.subprocess.run = watching       # type: ignore[assignment]
        self.go()
        self.assertEqual(seen, ["running 4", "running 3", "running 2", "running 1"])
        self.assertEqual(list((self.root / "t" / "heldout").glob("*.tmp")), [])

    def test_the_backend_reads_it_and_refuses_what_is_not_usable(self) -> None:
        folder = self.root / "t"
        self.assertEqual(B.read(folder), {"heldout": None, "why": B.NEVER})
        self.go("--frames", "12")
        got = B.read(folder)
        self.assertEqual(got["why"], "")
        self.assertEqual(got["heldout"], {k: v for k, v in self.result().items()})
        path = folder / "heldout" / "result.json"
        good = path.read_text(encoding="utf-8")
        for bad, word in ((good.replace('"version": 1', '"version": 9'), "version 9"), (good.replace('"frames": 360', '"frames": NaN'), "NaN"),
                          (good.replace('"frames": 360', '"frames": "many"'), "frames"), (good[:50], "cannot be read"),
                          (good.replace('"state": "ok"', '"state": "odd"'), "state"), ("[" * 100000, "cannot be read"),
                          (" " * (B.MAX_BYTES + 1), "larger than")):
            path.write_text(bad, encoding="utf-8")
            answer = B.read(folder)
            self.assertIsNone(answer["heldout"])
            self.assertIn(word, answer["why"])


def reference() -> Path:
    """The model project of this machine; the test is skipped without one."""
    sys.path.insert(0, str(Path(WS) / "adapters" / "capture"))
    from gtdebug_capture import safety  # pyrefly: ignore[missing-import]

    try:
        path = Path(os.environ.get("GTDEBUG_REFERENCE_PATH") or safety.reference_path(Path(WS)))
    except Exception:
        pytest.skip("no model project on this machine")
    if not (path / "xtorch_common").is_dir():
        pytest.skip("no model project on this machine")
    return path


class Listing(unittest.TestCase):
    def catalog(self, rows: dict[tuple[str, int], list[dict]]) -> Any:
        return lambda part, name, version: SimpleNamespace(recordings=lambda: rows[part, version])

    def test_the_folder_listed_is_the_one_the_project_reads(self) -> None:
        text = (reference() / "xtorch_common" / "src" / "xtorch_common" / "datasets" / "loomy" / "definitions.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'Usage\.VALIDATION: "(\w+)"', text), [LL.PART])

    def test_only_what_the_filter_keeps_and_every_test_and_train_version(self) -> None:
        def row(c: str, stream: str = "label_x") -> dict:
            return {"split_hash": c * 64, "streams_info": {stream: {}}}

        rows = {("val", 3): [row("a"), row("a"), row("b", "image"), row("c")], ("test", 1): [row("D")], ("test", 2): [row("e", "image")],
                ("train", 1): [row("f")]}
        folders = {"test": (["n_test_v1", "n_test_v2", "other"], True), "train": (["n_train_v1"], True)}
        got = LL.listing(self.catalog(rows), folders.__getitem__, "n", 3, lambda found: [r for r in found if r["split_hash"] != "c" * 64])
        self.assertEqual((got["part"], got["all"]), (["a" * 64], ["a" * 64, "b" * 64, "c" * 64]))
        self.assertEqual((got["test"], got["train"]), (["d" * 64, "e" * 64], ["f" * 64]))

    def test_a_test_part_that_is_there_but_cannot_be_listed_stops(self) -> None:
        rows = {("val", 3): []}
        for there, names in ((True, []), (True, ["n_test_v1"])):       # no dataset folder; a table that fails
            with self.assertRaisesRegex(ValueError, "cannot be listed"):
                LL.listing(self.catalog(rows), lambda part, names=names, there=there: (names, there), "n", 3, list)
        got = LL.listing(self.catalog(rows), lambda part: ([], False), "n", 3, list)
        self.assertEqual((got["test"], got["train"]), (None, None))

    def test_the_tool_lists_a_made_up_dataset_and_says_no_path(self) -> None:
        pytest.importorskip("pyarrow")
        sys.path.insert(0, str(Path(WS) / "modules" / "sensor_state_loomy" / "tests"))
        import synthetic_dataset as SD  # pyrefly: ignore[missing-import]

        self.addCleanup(setattr, LL, "project_rule", LL.project_rule)
        LL.project_rule = lambda argv: (list, ["none"])
        with tempfile.TemporaryDirectory() as d:
            keys = SD.write_dataset(Path(d), recordings=3, frames=1, split="val")

            def run(data: str) -> tuple[int, str]:
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    code = LL.main(["--data", data, "--name", "synth", "--version", "1", "--"])
                return code, out.getvalue()

            code, text = run(d)
            got = json.loads(text)
            self.assertEqual((code, got["part"], got["test"]), (0, sorted(keys), None), text)
            self.assertNotIn(Path(d).name, text)
            (Path(d) / "test").mkdir()
            for data in (d, str(Path(d) / "nothing")):
                code, text = run(data)
                self.assertEqual((code, "error" in json.loads(text)), (2, True))
                self.assertNotIn(Path(d).name, text)

    def test_the_project_filter_keeps_manual_labels_only(self) -> None:
        pd = pytest.importorskip("pandas")
        F = pytest.importorskip("xtorch_usecases.multimodal.configs.model.sparse_detection_temporal_ground_truth.data_filters")
        U = pytest.importorskip("xcontract.data.definitions.usage").Usage
        task = next(iter(F.SUPPORTED_DYO_OFFLINE_GT_TASKS))
        table = pd.DataFrame([{"split_hash": h, "intervals": [{"task": task, "task_info": kind}]} for h, kind in (("m", "manual"), ("a", "auto"))])
        self.assertEqual(list(F.filter_recordings_for_training(table, task_name=task, usage=U.TEST)["split_hash"]), ["m"])

    def test_the_ground_truth_config_composes_with_passed_settings(self) -> None:
        pytest.importorskip("xtorch_usecases.multimodal.configs.config_collection")
        pytest.importorskip("pandas")
        argv = ["--config_name", "sparse_detection_temporal_ground_truth_loomy", "--level", "minimal", "--split", "VALIDATION",
                "--overrides", "loomy_data_config.default_synchronization_time_window=[50000000,50000000]"]
        os.environ.setdefault("GTDEBUG_REFERENCE_PATH", str(reference()))
        _passes, rule = LL.project_rule(argv)
        self.assertIn("filter_recordings_for_training usage=TEST", " ".join(rule))


if __name__ == "__main__":
    unittest.main()
