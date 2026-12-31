"""Why recordings have no result (tools/sensor_state/left_out.py): the rules, the proof against the evaluated recordings, and the folder of a run."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("left_out_under_test", WS / "tools" / "sensor_state" / "left_out.py")
assert _spec and _spec.loader
L = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = L
_spec.loader.exec_module(L)

CONFIG = """loomy_data_config:
  input_stream_configs:
  - batch_key: CAMERA_FC1
    data_loader_config:
      input_columns:
      - image_fc1
      - input_cam_sys_calib
  - batch_key: RADAR
    data_loader_config: {}
  - batch_key: REL_ODOM
    data_loader_config: {}
  task_stream_configs:
    sparse_detection:
    - batch_key: boxes
      data_loader_config:
        input_stream_name: label_dyo
  iterator_configs:
    sparse_detection_default:
      recording_filter_function_name: ''
  default_synchronization_time_window:
  - 40000000
  - 40000000
"""
FC1 = "image_fc1_l1_wide_v03_a"
ALL = ("label_dyo", FC1, "radar_combined_gen5", "gt_odometry")


def row(key: str, *streams: str, tasks=("dyo",), kind: str = "manual") -> dict:
    return {"split_hash": key, "tasks": list(tasks), "streams_info": {s: {} for s in streams or ALL}, "intervals": [{"task": "dyo", "task_info": kind}]}


def test_the_settings_of_the_evaluator_say_what_is_needed():
    n = L.Needs.of(CONFIG)
    assert n.label == "label_dyo" and set(n.streams) == {FC1, "radar_combined_gen5", "radar_combined_gen7", "gt_odometry"}
    assert n.window_ns == 40_000_000 and not n.filtered
    assert L.Needs.of(CONFIG.replace("function_name: ''", "function_name: filter_recordings_for_training")).filtered
    with pytest.raises(L.NotPossible):
        L.Needs.of(CONFIG.replace("label_dyo", "label_lane3d"))


def test_each_rule_has_its_reason():
    needs = L.Needs.of(CONFIG)
    rows = [row("good"), row("task", tasks=("lane3d",)), row("label", *ALL[1:]), row("radar", "label_dyo", FC1, "gt_odometry"), row("cam", "label_dyo", *ALL[2:]), row("fine")]
    got = L.explain(["task", "label", "radar", "cam", "gone", "fine"], ["good"], rows, needs)
    assert got == {"task": "not labelled for the task dyo", "label": "no labels (label_dyo)", "radar": "no radar_combined_gen5 or radar_combined_gen7",
                   "cam": f"no {FC1}", "gone": "not in this version of the dataset", "fine": L.NOT_EXPLAINED}


def test_the_other_radar_is_enough_and_so_is_one_entry_of_several():
    needs = L.Needs.of(CONFIG)
    rows = [row("good"), row("gen7", "label_dyo", FC1, "radar_combined_gen7", "gt_odometry"), row("twice", tasks=("lane3d",)), row("twice")]
    assert set(L.explain(["gen7", "twice"], ["good"], rows, needs).values()) == {L.NOT_EXPLAINED}


def test_long_exposure_replaces_short_exposure():
    needs = L.Needs("label_dyo", ("image_fc1_wide_a", "image_fc1_wide_b", "gt_odometry"))
    assert L.fault_of(row("b", "label_dyo", "image_fc1_wide_b", "gt_odometry"), needs) is None
    assert L.fault_of(row("none", "label_dyo", "gt_odometry"), needs).text == "no image_fc1_wide_a"


def test_a_rule_that_an_evaluated_recording_breaks_too_explains_nothing():
    needs = L.Needs.of(CONFIG)
    rows = [row("good", *ALL[:3]), row("bad", *ALL[:3])]  # no odometry in either, but one was evaluated
    assert L.explain(["bad"], ["good"], rows, needs) == {"bad": L.NOT_EXPLAINED}
    assert L.explain(["bad"], [], rows, needs) == {"bad": L.NOT_EXPLAINED}, "without any result nothing is proven"


def test_automatic_labels_count_only_when_the_config_filters():
    rows = [row("good"), row("auto", kind="auto")]
    needs = L.Needs.of(CONFIG)
    assert L.explain(["auto"], ["good"], rows, needs) == {"auto": L.NOT_EXPLAINED}
    needs = L.Needs(needs.label, needs.streams, filtered=True)
    assert "automatic" in L.explain(["auto"], ["good"], rows, needs)["auto"]


def test_sensors_that_never_meet_a_labelled_frame():
    needs = L.Needs.of(CONFIG)
    ms = 1_000_000

    def times(r: dict, stream: str) -> list[int]:
        late = 500 * ms if r["split_hash"] == "late" and stream.startswith("radar") else 30 * ms if stream.startswith("radar") else 0
        return [k * 2000 * ms + late for k in range(5)]

    got = L.explain(["late"], ["good"], [row("good"), row("late")], needs, times)
    assert got["late"].startswith("no labelled frame has all sensors within 40 ms") and "radar" in got["late"]
    one = {"n": 0}

    def once(r: dict, stream: str) -> list[int]:  # a single good frame is enough: then it is evaluated
        one["n"] += 1
        return [0, 2000 * ms] if not stream.startswith("radar") else [0, 2900 * ms]

    assert L.explain(["late"], ["good"], [row("good"), row("late")], needs, once) == {"late": L.NOT_EXPLAINED}


def chunk(status: str, hashes: list[str], missing: list[str], **more) -> dict:
    return {"status": status, "hashes": hashes, "missing": missing, "frames": 10 * (len(hashes) - len(missing)), "exit": 0, "model": "m", **more}


def test_the_night_does_not_call_a_left_out_recording_a_failure(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("overnight_left_out_under_test", WS / "tools" / "sensor_state" / "overnight.py")
    assert spec and spec.loader
    ov = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ov)
    spec.loader.exec_module(ov)
    n = ov.Night(ov.Settings(store=str(tmp_path / "s"), work=str(tmp_path / "w")))
    n.state = {"n_recordings": 4, "recs": {"m": {h: {"status": "complete", "missing": 0} for h in "ac"}},
               "chunks": {"c0": chunk("incomplete", ["a", "b"], ["b"]), "c1": chunk("incomplete", ["c", "d"], ["d"])}}
    n.warnings = ["c0: incomplete: x", "c1: incomplete: x", "other"]

    def answer(cmd, *_a, **_k):
        Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps({"b": "no radar", "d": L.NOT_EXPLAINED}), encoding="utf-8")
        return 0, ""

    monkeypatch.setattr(n, "run_proc", answer)
    assert ov.explain_left_out(n) == {"b"}
    assert [c["status"] for c in n.state["chunks"].values()] == ["done", "incomplete"], "what is not explained stays a problem"
    assert [w for w in n.warnings if w.startswith("c0")] == [] and "c1: incomplete: x" in n.warnings and "other" in n.warnings
    ov.write_summary(n, {})
    text = (n.work / "summary.txt").read_text(encoding="utf-8")
    assert "1 left out by the project, 1 failed" in text and "LEFT OUT 1 x no radar" in text
    monkeypatch.setattr(n, "run_proc", lambda *_a, **_k: (2, ""))
    assert ov.explain_left_out(n) == set(), "no answer: nothing is explained away"


def test_only_recordings_of_parts_that_worked_are_asked_about():
    state = {"kept": {"m": ["k"]}, "chunks": {
        "c0": chunk("incomplete", ["a", "b", "k"], ["b", "k"]), "c0_retry": chunk("failed", ["b"], ["b"]),
        "c1": chunk("failed", ["d"], ["d"], exit=1), "c2": chunk("failed", ["e"], ["e"], mixed=True), "c3": chunk("incomplete", ["f", "g"], ["f"]), "c3_retry": chunk("done", ["f"], [])}}
    assert L.sets_of(state) == (["b"], ["a", "f", "g", "k"])


def test_the_command_finds_the_newest_run_and_says_what_it_found(tmp_path, capsys, monkeypatch):
    work = tmp_path / "results" / "2026_12_31_010000" / "night"
    work.mkdir(parents=True)
    (work / "state.json").write_text(json.dumps({"sig": {"data": "x", "split": "TEST", "version": "1"}, "chunks": {"c0": chunk("incomplete", ["a" * 64, "b" * 64], ["b" * 64])}}))
    run = tmp_path / "runs" / "2026_12_31_005900_63_overnight"
    run.mkdir(parents=True)
    (run / "log.txt").write_text(f"01:00:00 WARNING c0: incomplete. Full log: {work / 'chunks' / 'c0' / 'log.txt'}\n", encoding="utf-8")
    assert L.newest(tmp_path / "runs") == work and L.work_in(tmp_path / "results") == work
    (run / "log.txt").unlink()
    (run / "results_folder.json").write_text(json.dumps({"store": str(work.parent), "base": ""}))
    assert L.newest(tmp_path / "runs") == work
    monkeypatch.setattr(L, "look", lambda w: {"b" * 64: "no radar"})
    out = tmp_path / "o.json"
    assert L.main(["--runs", str(tmp_path / "runs"), "--json", str(out)]) == 0
    said = capsys.readouterr().out
    assert "1 recordings have results, 1 were left out" in said and "1 x no radar" in said and "not by an error" in said
    assert json.loads(out.read_text()) == {"b" * 64: "no radar"}
    assert L.main(["--work", str(tmp_path / "nothing")]) == 2 and "NOT POSSIBLE" in capsys.readouterr().out
