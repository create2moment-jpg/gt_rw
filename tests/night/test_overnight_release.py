"""What the night asks of the evaluator (config and split) and how it reads the answer: data that is there twice, a failure after the
predictions were written, weights that were not loaded. No dataset: small folders in the saver's format and a stand-in evaluator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

WS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WS / "modules" / "sensor_state" / "tests"), str(WS / "modules" / "sensor_state" / "src")]
from run_sources import pbox, write_saver_folder  # noqa: E402

spec = importlib.util.spec_from_file_location("overnight_release_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec and spec.loader
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)

A, B = "a" * 64, "b" * 64
BOXES = [pbox(10.0, 1.0, 0.9), pbox(20.0, 2.0, 0.8)]
CONFIGS = ("release_temporal_1v5r_trifocal", "sparse_detection_temporal_1v5r_loomy_trifocal", "sparse_detection_temporal_ground_truth_loomy")


def asked(split: str, config: str = CONFIGS[0], extra: list[str] | None = None) -> list[str]:
    s = night.Settings(data="/d", eval_data="/d", config=config, split=split, dataset_name="release_multitask", dataset_version="1", extra=extra or [])
    return night.evaluate_overrides(s, [A, B], "/dump", "/m.ckpt", 8, 4)


# ---------------------------------------------------------------- what is asked
@pytest.mark.parametrize("config", CONFIGS)
def test_only_the_detection_runs_and_nothing_is_uploaded(config):
    out = asked("TEST", config)
    assert "task_configs.occupancy=null" in out and "enable_debug_data_logging=false" in out


def test_the_user_can_still_override_both():
    out = asked("TEST", extra=["task_configs.occupancy.loss_weight=1", "enable_debug_data_logging=true"])
    assert out[-2:] == ["task_configs.occupancy.loss_weight=1", "enable_debug_data_logging=true"]
    assert out.index("task_configs.occupancy=null") < len(out) - 2 and out.index("enable_debug_data_logging=false") < len(out) - 2


def test_the_split_test_keeps_its_keys():
    out = asked("TEST")
    assert f'loomy_data_config.recordings={{Usage.TEST: ["{A}", "{B}"]}}' in out
    assert "loomy_data_config.local_dataset_version={Usage.TEST: 1}" in out
    assert not [x for x in out if "predict_usage" in x]


@pytest.mark.parametrize("split", ["VALIDATION", "TRAINING"])
def test_another_split_is_named_by_predict_usage_and_the_recordings_stay_under_test(split):
    out = asked(split)
    assert f'loomy_data_config.recordings={{Usage.TEST: ["{A}", "{B}"]}}' in out
    assert f"loomy_data_config.predict_usage={split}" in out
    assert f"loomy_data_config.local_dataset_version={{Usage.{split}: 1}}" in out


# ---------------------------------------------------------------- the same data twice
def check(tmp: Path, sequences: dict, hashes: list[str]) -> dict:
    return night.check_saver_folder(write_saver_folder(tmp / "dump", sequences), hashes)


def test_a_clean_folder_is_used_also_with_two_equal_boxes_and_repeated_dummy_frames(tmp_path):
    res = check(tmp_path, {f"{A}_r1": [(1, [*BOXES, BOXES[0]]), (2, [])], f"{B}_r1": [(1, BOXES)], "dummyrecording_dummyid": [(0, []), (0, [])]}, [A, B])
    assert res["ok"] and not res["mixed"] and res["foreign"] == 0 and res["note"] == "" and res["missing"] == []


@pytest.mark.parametrize(("sequences", "how"), [
    ({f"{A}_r1": [(1, BOXES)], f"{A}_r2": [(9, BOXES)]}, "1 as several sequences"),
    ({f"{A}_r1": [(1, BOXES), (2, BOXES), (1, [BOXES[0]])]}, "1 with repeated frames"),
    ({f"{A}_r1": [(1, [*BOXES, *BOXES])]}, "1 with doubled boxes"),
])
def test_the_same_data_twice_is_refused_with_the_setting_to_change(tmp_path, sequences, how):
    res = check(tmp_path, {**sequences, f"{B}_r1": [(1, BOXES)]}, [A, B])
    assert not res["ok"] and res["mixed"] and res["missing"] == [A, B]
    assert how in res["note"] and "1 of 2 recordings" in res["note"] and 'NIGHT_OVERRIDES="task_configs.<task>=null"' in res["note"]


# ---------------------------------------------------------------- an evaluator that fails
STAND_IN = """import json, os, shutil, sys, time
kv = dict(x.split("=", 1) for x in sys.argv[sys.argv.index("--overrides") + 1:])
print(os.environ.get("SAY", ""), flush=True)
shutil.copytree(os.environ["FOLDER"], kv["task_configs.sparse_detection.prediction_saver_callback_config.dump_dir"], dirs_exist_ok=True)
print("written", flush=True)
time.sleep(float(os.environ.get("WAIT", "0")))
print("its own metrics", flush=True)
sys.exit(int(os.environ.get("CODE", "1")))
"""


def run(tmp: Path, monkeypatch, hashes: list[str], *, manifest: bool = True, timeout: int = 60, metrics: bool = False, **env: str) -> dict:
    folder = write_saver_folder(tmp / "made", {f"{A}_r1": [(1, BOXES)]})
    if not manifest:
        (folder / "dataset_manifest.json").unlink()
    (tmp / "stand_in.py").write_text(STAND_IN, encoding="utf-8")
    for k, v in {"FOLDER": str(folder), **env}.items():
        monkeypatch.setenv(k, v)
    s = night.Settings(work=str(tmp / "work"), evaluator=str(tmp / "stand_in.py"), eval_python=sys.executable, chunk_timeout_s=timeout, project_metrics=metrics)
    return night.run_chunk(night.Night(s), 0, "m", "m.ckpt", "m_c000", hashes, 2, 1)


def test_a_failure_after_the_predictions_were_written_keeps_them(tmp_path, monkeypatch):
    rec = run(tmp_path, monkeypatch, [A], metrics=True)
    assert rec["status"] == "done" and rec["late_failure"] and rec["exit"] == 1 and rec["boxes"] == 2


def test_a_failure_of_metrics_nobody_asked_for_is_none(tmp_path, monkeypatch):
    rec = run(tmp_path, monkeypatch, [A])  # it ends by itself before the next look: the same result as when it is ended
    assert rec["status"] == "done" and not rec["late_failure"] and rec["exit"] == 0 and rec["metrics_skipped"] and rec["boxes"] == 2


def test_the_evaluator_ends_when_its_predictions_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ENOUGH_S", 0.1)
    rec = run(tmp_path, monkeypatch, [A], WAIT="50")
    assert rec["status"] == "done" and rec["metrics_skipped"] and rec["exit"] == 0 and rec["reason"] == "" and not rec["late_failure"] and rec["boxes"] == 2
    assert rec["seconds"] < 40 and "\nits own metrics" not in (tmp_path / "work/chunks/m_c000/log.txt").read_text(encoding="utf-8")


def test_with_the_projects_own_metrics_it_runs_to_its_end(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ENOUGH_S", 0.1)
    rec = run(tmp_path, monkeypatch, [A], metrics=True, WAIT="2", CODE="0")
    assert rec["status"] == "done" and not rec["metrics_skipped"] and "\nits own metrics" in (tmp_path / "work/chunks/m_c000/log.txt").read_text(encoding="utf-8")


def test_a_recording_is_still_missing_when_the_evaluator_was_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ENOUGH_S", 0.1)
    rec = run(tmp_path, monkeypatch, [A, B], WAIT="50")
    assert rec["status"] == "incomplete" and rec["missing"] == [B] and rec["metrics_skipped"]


def test_the_log_level_decides_about_the_lines_of_the_evaluator(tmp_path, monkeypatch, capsys):
    for level, shown in (("info", False), ("debug", True)):
        monkeypatch.setenv("RUN_LOG_LEVEL", level)
        night.Night(night.Settings(work=str(tmp_path / level))).pass_on("DEBUG evaluator | loading")
        assert ("DEBUG evaluator | loading" in capsys.readouterr().out) is shown


def test_a_recording_the_project_left_out_gets_the_likely_reason(tmp_path, monkeypatch):
    rec = run(tmp_path, monkeypatch, [A, B], CODE="0")
    assert rec["status"] == "incomplete" and rec["missing"] == [B] and "no detection task" in rec["note"] and not rec["late_failure"]


@pytest.mark.parametrize("case", ["no manifest", "wrong count", "out of memory", "timeout"])
def test_every_other_failure_stays_a_failure(tmp_path, monkeypatch, case):
    if case == "wrong count":
        true = night.saver_finished
        cut = lambda dump: (dump / "dataset_manifest.json").write_text(json.dumps({"total_predictions": 99, "total_frames": 1})) and true(dump)  # noqa: E731
        monkeypatch.setattr(night, "saver_finished", cut)
    more = {"out of memory": {"SAY": "CUDA out of memory."}, "timeout": {"WAIT": "60"}}.get(case, {})
    rec = run(tmp_path, monkeypatch, [A], manifest=case != "no manifest", timeout=5 if case == "timeout" else 60, metrics=case == "timeout", **more)
    assert rec["status"] == ("timeout" if case == "timeout" else "failed") and not rec["late_failure"] and rec["missing"] == [A]


def test_a_stop_is_no_late_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(night.STOP, "is_set", lambda: True)   # the signal handler may end the child before the loop looks
    rec = run(tmp_path, monkeypatch, [A])
    assert rec["status"] in ("stopped", "failed") and not rec["late_failure"]


def test_a_cut_file_is_not_a_finished_folder(tmp_path):
    dump = write_saver_folder(tmp_path / "d", {f"{A}_r1": [(1, BOXES)]})
    assert night.saver_finished(dump) and pq.read_table(dump / "frames.parquet").num_rows == 1
    (dump / "frames.parquet").write_bytes(b"PAR1 cut")
    assert not night.saver_finished(dump)


# ---------------------------------------------------------------- the checkpoint
def lost(tmp: Path, *lines: str) -> list[str]:
    (tmp / "log.txt").write_text("\n".join(["+ python evaluate.py", *lines, ""]), encoding="utf-8")
    return night.weights_not_loaded(tmp / "log.txt")


def test_a_checkpoint_that_fits_gives_no_alarm(tmp_path):
    head = "2026-01-01 00:00:00,000 xtorch.training.checkpoint.loading[1][MainThread] INFO "
    assert lost(tmp_path, head + "Successfully loaded checkpoint with no missing or unexpected keys.") == []
    assert lost(tmp_path, head + 'Unexpected key(s) in state_dict: "_model._task_heads.occupancy.a.weight", "_model.b". ') == []
    assert lost(tmp_path, head + 'Missing key(s) in state_dict: "_loss_fn.log_var", "_metrics.0.edges", "_model.bn.num_batches_tracked". ') == []
    assert night.weights_not_loaded(tmp_path / "none.txt") == [] and night.weights_text({}) == ""


def test_missing_and_misshaped_weights_are_counted_once_and_named(tmp_path):
    names = lost(tmp_path, 'INFO Misshaped key(s) in state_dict: "_model.a.weight". ', 'INFO Missing key(s) in state_dict: "_model.a.weight", "_model.b.bias". ',
                 "\tsize mismatch for _model.c.weight: copying a param with shape torch.Size([1]) from checkpoint, the shape in current model is torch.Size([2]).")
    assert names == ["_model.a.weight", "_model.b.bias", "_model.c.weight"]
    text = night.weights_text({"weights": {"n": 3, "first": names}})
    assert "3 weights were not loaded" in text and "_model.a.weight" in text
