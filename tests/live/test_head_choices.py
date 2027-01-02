"""The series "Is the tracking worth it?" (gtdebug_live.choices): the table, its sentences, going on after a stop. No torch."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from gtdebug_live import choices as R
from gtdebug_live import choices_table as T
from gtdebug_live import head_replay as HR

MODEL = {"score_threshold": 0.3, "slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 20},
                                                 {"id": "memory", "kind": "memory", "start": 20, "count": 16}]}


def frame(scores: list[float], false: list[float], speed: float = 10.0, rate: float = 0.0) -> dict:
    """One label per score (a negative score: no box), and boxes far from every label."""
    gt = [{"id": str(i), "cls": 0, "center": [10.0 * i, 0.0, 0.0]} for i in range(len(scores))]
    det = [{"cls": 0, "score": s, "center": [10.0 * i + 0.5, 0.0, 0.0], "track_id": i} for i, s in enumerate(scores) if s >= 0]
    det += [{"cls": 0, "score": s, "center": [-50.0, 20.0 * i, 0.0], "track_id": -1} for i, s in enumerate(false)]
    for i, d in enumerate(det):
        d["id"] = i
    return {"gt": gt, "detections": det, "ego_motion": {"speed": speed, "yaw_rate": rate}}


def write(runs: Path, name: str, seqs: dict[str, list[dict]], **source) -> None:
    for s, frames in seqs.items():
        (runs / name / "frames" / s).mkdir(parents=True)
        for i, f in enumerate(frames):
            (runs / name / "frames" / s / f"{i:06d}.json").write_text(json.dumps(f), encoding="utf-8")
    man = {"model": MODEL, "source": source, "sequences": [{"id": s, "frames": [{"index": i} for i in range(len(f))]} for s, f in seqs.items()]}
    (runs / name / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


class TableTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.runs = Path(d.name)

    def table(self, variants: dict[str, dict[str, list[dict]]], **source) -> dict:
        rows = []
        for v in R.variants(16):
            if v["key"] in variants:
                write(self.runs, v["key"], variants[v["key"]], **source)
                rows.append(dict(v, run=v["key"]))
        man = json.loads((self.runs / rows[0]["run"] / "manifest.json").read_text(encoding="utf-8"))
        return T.build(self.runs, man, rows, T.frames_of(man))

    def test_lower_scores_alone_are_no_loss(self) -> None:
        good = {f"s{i}": [frame([0.9, 0.8], [0.5, 0.1])] for i in range(25)}
        weak = {f"s{i}": [frame([0.25, 0.22], [0.2, 0.06])] for i in range(25)}     # everything below the limit of the model
        r = self.table({"as_trained": good, "no_tracked": weak})
        self.assertEqual(r["rows"][1]["found"]["all"], 100.0)
        self.assertEqual(r["rows"][1]["false_per_frame"], r["rows"][0]["false_per_frame"])
        self.assertIn("no clear difference", T.sentences(r)[0])

    def test_a_loss_while_turning_is_named(self) -> None:
        def drive(hit: float) -> dict[str, list[dict]]:
            return {f"s{i}": [frame([0.9, 0.8], [0.5]), frame([0.9, hit], [0.5], rate=0.3), frame([0.9], [], speed=0.0)] for i in range(25)}
        r = self.table({"as_trained": drive(0.8), "ego_off": drive(-1.0)})
        row = r["rows"][1]
        self.assertEqual((row["change"]["turning"]["diff"], row["change"]["driving"]["diff"], row["change"]["standing"]["diff"]), (-50.0, 0.0, 0.0))
        text = T.render(r)
        self.assertIn("Without the own motion: -20.0 points", text)
        self.assertIn("a clear difference; most while turning (-50.0)", text)

    def test_enough_places_or_not(self) -> None:
        full = {f"s{i}": [frame([0.9] * 4, [0.5])] for i in range(25)}
        less = {f"s{i}": [frame([0.9] * 3 + [-1.0], [0.5])] for i in range(25)}
        r = self.table({"as_trained": full, "tracked_8": full, "tracked_4": full, "tracked_2": less})
        self.assertTrue(any(s.startswith("4 tracked queries find as much as 16") for s in T.sentences(r)), T.sentences(r))

    def test_already_half_costs(self) -> None:
        full = {f"s{i}": [frame([0.9] * 4, [0.5])] for i in range(25)}
        less = {f"s{i}": [frame([0.9] * 3 + [-1.0], [0.5])] for i in range(25)}
        r = self.table({"as_trained": full, "tracked_8": less, "tracked_4": full})
        self.assertTrue(any("a training with more places" in s for s in T.sentences(r)), T.sentences(r))

    def test_noise_recommends_nothing(self) -> None:
        full = {f"s{i}": [frame([0.9] * 4, [0.5])] for i in range(25)}
        mixed = {f"s{i}": [frame([0.9] * (3 if i == 0 else 4) + ([-1.0] if i == 0 else []), [0.5])] for i in range(25)}
        said = T.sentences(self.table({"as_trained": full, "tracked_8": mixed}))
        self.assertTrue(any("cannot be told" in s for s in said), said)

    def test_a_box_on_an_ignored_label_is_not_false(self) -> None:
        def drive(on_ignored: bool) -> dict[str, list[dict]]:
            f = frame([0.9, 0.2], [0.5])
            f["gt"].append({"id": "x", "cls": 1, "center": [0.0, 90.0, 0.0], "size": [12.0, 3.0, 3.0], "ignore": True})
            f["detections"] += [{"id": 9, "cls": 0, "score": 0.6, "center": [5.0, 90.0, 0.0]}] if on_ignored else []
            return {f"s{i}": [f] for i in range(25)}
        r = self.table({"as_trained": drive(True), "no_tracked": drive(False)})
        self.assertEqual(r["rows"][1]["change"]["all"]["diff"], 0.0)

    def test_the_same_run_again_is_no_gain(self) -> None:
        same = {f"s{i}": [frame([0.9, 0.2], [0.1])] for i in range(25)}
        r = self.table({"as_trained": same, "no_tracked": same})
        self.assertEqual(r["rows"][1]["change"]["all"]["diff"], 0.0)

    def test_recordings_without_labels_do_not_count(self) -> None:
        empty = {f"e{i}": [frame([], [0.5])] for i in range(5)}
        full = {f"s{i}": [frame([0.9, 0.9], [0.5])] for i in range(19)} | empty
        text = T.render(self.table({"as_trained": full, "no_tracked": {f"s{i}": [frame([0.9, -1.0], [0.5])] for i in range(19)} | empty, "tracked_8": full}))
        self.assertIn("not what is better", text)
        self.assertNotIn("clear difference", text)
        self.assertNotIn("more places", text)

    def test_one_turning_recording_is_not_named(self) -> None:
        def drive(hit: float) -> dict[str, list[dict]]:
            return {f"s{i}": [frame([0.9, 0.9], [0.5])] + ([frame([hit], [], rate=0.3)] if i == 0 else []) for i in range(25)}
        self.assertNotIn("turning (-", T.render(self.table({"as_trained": drive(0.9), "ego_off": drive(-1.0)})))

    def test_few_recordings_give_no_conclusion_and_test_recordings_are_named(self) -> None:
        full = {"a": [frame([0.9], [])]}
        text = T.render(self.table({"as_trained": full, "no_tracked": {"a": [frame([-1.0], [])]}, "tracked_8": full}, split="TEST"))
        self.assertIn("not what is better", text)
        self.assertIn("do not choose a setting", text)
        self.assertNotIn("clear difference", text)
        self.assertNotIn("find as much", text)

    def test_no_labels_and_no_motion(self) -> None:
        f = frame([], [0.5])
        f["ego_motion"] = None
        text = T.render(self.table({"as_trained": {"a": [f]}, "no_tracked": {"a": [f]}}))
        self.assertIn("–", text)


class SeriesTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.runs = self.root / "runs"
        write(self.runs, "full", {"a": [frame([0.9], [0.5])]})
        (self.runs / "full" / "head_inputs" / "a").mkdir(parents=True)
        (self.runs / "full" / "head_inputs" / "a" / "000000.pt").touch()
        (self.runs / "full" / "head_inputs" / "head_inputs.json").write_text("{}", encoding="utf-8")
        self.calls: list[list[str]] = []
        self.broken = ""
        self.addCleanup(setattr, R.subprocess, "run", R.subprocess.run)
        R.subprocess.run = self.fake    # type: ignore[assignment]

    def fake(self, cmd, check=False):
        self.calls.append(cmd)
        if cmd[cmd.index("--preset") + 1] == self.broken:
            return type("P", (), {"returncode": 3})()
        write(self.runs, cmd[cmd.index("--run_id") + 1], {"a": [frame([0.9], [0.5])]})
        return type("P", (), {"returncode": 0})()

    def go(self, *more: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = R.main(["--from-run", "full", "--runs", str(self.runs), "--out", str(self.root / "out"), *more])
        return code, out.getvalue()

    def test_a_failed_variant_is_named_and_only_that_one_runs_again(self) -> None:
        self.broken = "ego_off"
        code, text = self.go()
        self.assertEqual((code, len(self.calls)), (1, 8))
        self.assertIn("Not in the table, because the run failed: Own motion off", text)
        self.broken = ""
        code, text = self.go()
        self.assertEqual((code, len(self.calls)), (0, 9))
        self.assertNotIn("failed", text)

    def test_without_the_unchanged_run_it_stops(self) -> None:
        self.broken = "none"
        self.assertEqual((self.go()[0], len(self.calls)), (1, 1))

    def test_settings_that_cannot_work(self) -> None:
        self.assertEqual(self.go("--keep", "a,b")[0], 2)
        self.assertEqual(self.go("--seq", "other")[0], 2)
        with self.assertRaises(SystemExit):
            self.go("--keep", "16")
        self.assertEqual(self.calls, [])

    def test_every_variant_is_a_preset_of_the_re_run(self) -> None:
        for v in R.variants(16):
            self.assertIn(v["preset"], HR.PRESETS)
            HR.preset_changes(v["preset"], v.get("keep"))


if __name__ == "__main__":
    unittest.main()
