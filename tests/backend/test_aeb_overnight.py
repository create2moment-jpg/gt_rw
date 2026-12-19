"""Overnight batch (tools/aeb/aeb_overnight.py, aeb_batch.py, commands/58_aeb_overnight.sh) with a FAKE capture command:
list parsing, up-front estimate, resumability by done markers, failure isolation, review store + morning report. No GPU."""
from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import helpers
import pytest
from gtdebug_backend.aeb import review_store as RS

WS = helpers.WS
sys.path.insert(0, os.path.join(WS, "tools", "aeb"))
import aeb_overnight as ON  # noqa: E402  # pyrefly: ignore[missing-import]

FAKE = textwrap.dedent('''
    import os, sys, time
    sys.path.insert(0, {synth!r}); sys.path.insert(0, {backend!r})
    import aeb_scenarios as AS
    scene = os.environ.get("EVAL_SCENE", "")
    run = os.environ["EVAL_RUN_ID"]
    with open(os.path.join({calls!r}), "a") as f:
        f.write(run + "\\n")
    name = os.path.basename(scene)
    if "bad" in name:
        print("capture exploded"); sys.exit(3)
    if "flaky" in name and not os.path.exists({flag!r}):
        sys.exit(5)
    if "slow" in name:
        time.sleep(30)
    if "nomanifest" in name:
        sys.exit(0)
    assert os.environ["EVAL_AEB_CLIPS"] == "1" and os.environ["EVAL_FRAMES"] and os.environ["EVAL_AEB_STAGE"] == "fcw"
    AS.generate(os.path.join({runs!r}, run), "known_negative_clean" if "clean" in name else "stationary_lead", images=True)
''')

def _rt(path):
    return Path(path).read_text(encoding="utf-8")


def _rb(path):
    return Path(path).read_bytes()


class Env:
    def __init__(self, tmp_path) -> None:
        self.tmp = tmp_path
        self.out = str(tmp_path / "aeb")
        self.runs = str(tmp_path / "runs")
        self.rec = tmp_path / "rec"
        self.rec.mkdir()
        os.makedirs(self.runs)
        self.calls = str(tmp_path / "calls.txt")
        fake = tmp_path / "fake_capture.py"
        fake.write_text(FAKE.format(synth=os.path.join(WS, "tools", "synth"), backend=os.path.join(WS, "backend"), calls=self.calls, runs=self.runs, flag=str(tmp_path / 'fixed.flag')),
                        encoding="utf-8")
        self.cmd = f'"{sys.executable}" "{fake.as_posix()}"'

    def scene(self, *names: str) -> None:
        for n in names:
            (self.rec / n).write_text("fake scene")

    def called(self) -> list[str]:
        return _rt(self.calls).split() if os.path.isfile(self.calls) else []

    def run(self, *extra: str, lists: list[str] | None = None) -> int:
        args = [*(lists or [str(self.rec)]), "--batch", "b1", "--night", "2026-02-03", "--out", self.out, "--runs-dir", self.runs,
                "--capture-cmd", self.cmd, "--frames", "100", *extra]
        return ON.main(args)

    def log(self) -> str:
        return _rt(os.path.join(self.out, "overnight", "b1", "progress.log"))


@pytest.fixture()
def env(tmp_path):
    return Env(tmp_path)


# ------------------------------------------------------------------------------------------------ list parsing
def test_folder_file_yaml_and_text_lists(tmp_path):
    (tmp_path / "f").mkdir()
    for n in ("b.scene", "a.scene", "c.txt"):
        (tmp_path / "f" / n).write_text("x")
    (tmp_path / "scenes.yaml").write_text("x")
    (tmp_path / "list.txt").write_text(f"# comment\n\n{tmp_path / 'f' / 'a.scene'}\nf/b.scene\nscenes.yaml\n"
                                       "env:EVAL_DATA=local,EVAL_SPLIT=TEST,EVAL_SEQUENCES=5,name=my run\nenv:EVAL_CONFIG=cfg,EVAL_SPLIT=VAL\n")
    folder = ON.load_recordings([str(tmp_path / "f")])
    assert [r.name for r in folder] == ["a", "b"] and all(r.env["EVAL_DATA"] == "scene" for r in folder)
    lst = ON.load_recordings([str(tmp_path / "list.txt")])
    assert [r.name for r in lst] == ["a", "b", "scenes", "my_run", "loomy_cfg_VAL"]
    assert lst[3].env == {"EVAL_DATA": "local", "EVAL_SPLIT": "TEST", "EVAL_SEQUENCES": "5"}
    assert all(r.env["EVAL_SCENE_EVERY_N"] == "1" for r in folder)                       # raw recordings: full rate by default
    assert "EVAL_SCENE_EVERY_N" not in lst[2].env                                         # a YAML list keeps its own window
    dup = ON.load_recordings([str(tmp_path / "f"), str(tmp_path / "f" / "a.scene")])
    assert [r.name for r in dup] == ["a", "b", "a_2"]


@pytest.mark.parametrize("text", ["env:evil=1", "env:EVAL_X", "/no/such/path", "env:PATH=/evil", "env:PYTHONPATH=/evil", "env:LD_PRELOAD=x.so",
                                  "env:BASH_ENV=/evil", "env:GTDEBUG_AEB_DIR=/evil", "env:EVAL_DATA=scene,PATH=/evil"])
def test_bad_lists_are_input_errors(tmp_path, text, capsys):
    (tmp_path / "l.txt").write_text(text + "\n")
    assert ON.main([str(tmp_path / "l.txt"), "--out", str(tmp_path / "o"), "--dry-run"]) == 2
    assert "aeb_overnight" in capsys.readouterr().err


def test_only_eval_variables_and_the_data_selection_allow_list_may_be_set(tmp_path):
    (tmp_path / "l.txt").write_text("env:EVAL_DATA=mirror,SPLIT_SHA=abc,MIRROR_DIR=/m,LOCAL_DATA_ROOT=/d,name=ok\n")
    assert ON.load_recordings([str(tmp_path / "l.txt")])[0].env["SPLIT_SHA"] == "abc"
    (tmp_path / "bad.txt").write_text("env:PATH=/evil\n")
    with pytest.raises(ValueError, match="not allowed"):
        ON.load_recordings([str(tmp_path / "bad.txt")])


def test_a_list_that_includes_itself_is_a_clear_error_not_a_recursion_error(tmp_path, capsys):
    (tmp_path / "a.txt").write_text(f"{tmp_path / 'b.txt'}\n")
    (tmp_path / "b.txt").write_text("a.txt\n")
    assert ON.main([str(tmp_path / "a.txt"), "--out", str(tmp_path / "o"), "--dry-run"]) == 2
    assert "includes itself" in capsys.readouterr().err
    (tmp_path / "c.txt").write_text("c.txt\n")
    assert ON.main([str(tmp_path / "c.txt"), "--out", str(tmp_path / "o"), "--dry-run"]) == 2


def test_empty_folder_is_an_input_error(tmp_path):
    (tmp_path / "e").mkdir()
    assert ON.main([str(tmp_path / "e"), "--out", str(tmp_path / "o")]) == 2


# ------------------------------------------------------------------------------------------------ the night
def test_dry_run_estimates_and_runs_nothing(env, capsys):
    env.scene("a_lead.scene", "b_lead.scene")
    assert env.run("--dry-run", "--sec-per-frame", "0.25") == 0
    out = capsys.readouterr().out
    assert "2 x 100 frames x 0.25 s/frame (configured)" in out and "would run a_lead" in out
    assert env.called() == [] and not os.path.exists(os.path.join(env.out, "review.sqlite"))


def test_full_night_isolates_the_failure_and_writes_the_morning_report(env, capsys):
    env.scene("a_lead.scene", "b_bad.scene", "c_clean.scene", "d_nomanifest.scene")
    assert env.run() == 1                                                         # something failed: visible in the exit code
    assert len(env.called()) == 4                                                 # the failures did not stop the rest
    state = os.path.join(env.out, "overnight", "b1", "state")
    assert sorted(os.listdir(state)) == ["a_lead.done", "b_bad.failed", "c_clean.done", "d_nomanifest.failed"]
    log = env.log()
    assert "estimate:" in log and "b_bad: FAILED: capture exited with 3" in log and "no manifest.json" in log and "morning report:" in log
    assert "capture exploded" in _rt(os.path.join(env.out, "overnight", "b1", "logs", "b_bad.capture.log"))
    with RS.open_store(os.path.join(env.out, "review.sqlite")) as st:
        recs = {r["recording"]: r for r in st.recordings("b1")}
        assert {k: v["status"] for k, v in recs.items()} == {"a_lead": "done", "b_bad": "failed", "c_clean": "done", "d_nomanifest": "failed"}
        assert "exited with 3" in recs["b_bad"]["error"] and recs["a_lead"]["known_negative"] == 1
        rows = st.query({"batch": "b1"})["rows"]
        assert rows and {r["recording"] for r in rows} == {"a_lead"} and all(r["night"] == "2026-02-03" and r["clip_path"] for r in rows)
        assert os.path.isfile(os.path.join(env.out, "clips", rows[0]["clip_path"]))
    html = _rt(os.path.join(env.out, "batches", "b1", "batch.html"))
    assert "b_bad" in html and "d_nomanifest" in html and "Failed recordings" in html
    assert json.loads(capsys.readouterr().out.rsplit("GTDEBUG_AEB_OVERNIGHT ", 1)[1])["failed"] == 2


def test_a_second_start_resumes_skips_done_and_retries_failed(env):
    env.scene("a_lead.scene", "b_bad.scene")
    assert env.run() == 1
    assert len(env.called()) == 2
    assert env.run() == 1
    assert env.called()[2:] == ["aeb_b1_b_bad"]                                    # only the failed one ran again
    assert "1 already done, 1 to run" in env.log()
    with RS.open_store(os.path.join(env.out, "review.sqlite")) as st:
        n = st.query()["total"]
        assert env.run("--redo") == 1
        assert st.query()["total"] == n                                            # re-ingesting is idempotent
    assert len(env.called()) == 5


def test_a_retry_that_succeeds_replaces_the_failure(env):
    env.scene("a_flaky_lead.scene")
    assert env.run() == 1
    state = os.path.join(env.out, "overnight", "b1", "state")
    assert os.listdir(state) == ["a_flaky_lead.failed"]
    (env.tmp / "fixed.flag").write_text("1")                                       # the cause is fixed overnight
    assert env.run() == 0
    assert os.listdir(state) == ["a_flaky_lead.done"]
    with RS.open_store(os.path.join(env.out, "review.sqlite")) as st:
        r = st.recordings("b1")[0]
        assert (r["status"], r["error"]) == ("done", "") and st.query()["total"] >= 1


def test_timeout_kills_the_capture_and_moves_on(env):
    env.scene("a_slow.scene", "b_lead.scene")
    assert env.run("--timeout-min", "0.1") == 1                                    # 6 s: the slow fake sleeps 30 s, a normal one needs about 1 s even under load
    log = env.log()
    assert "a_slow: FAILED: timeout after" in log and "b_lead: done" in log


def test_the_estimate_uses_the_measured_speed_of_earlier_batches(env, capsys):
    prev = os.path.join(env.out, "overnight", "earlier", "state")
    os.makedirs(prev)
    for i, v in enumerate((0.2, 0.4, 0.6)):
        with open(os.path.join(prev, f"r{i}.done"), "w") as f:
            json.dump({"status": "done", "sec_per_frame": v}, f)
    env.scene("a_lead.scene")
    env.run("--dry-run", "--sec-per-frame", "9")
    assert "0.40 s/frame (measured on earlier batches)" in capsys.readouterr().out


def test_a_missing_capture_command_is_a_failure_not_a_crash(env):
    env.scene("a_lead.scene")
    assert ON.main([str(env.rec), "--batch", "b1", "--out", env.out, "--runs-dir", env.runs, "--capture-cmd", "/no/such/binary --x"]) == 1
    assert "cannot start" in env.log()


def test_the_shell_wrapper_is_syntactically_valid_and_documented():
    p = os.path.join(WS, "commands", "58_aeb_overnight.sh")
    src = _rt(p)
    assert src.startswith("#!/usr/bin/env sh") and "\r" not in src
    for var in ("AEB_BATCH", "AEB_PROFILE", "AEB_EXPECT", "AEB_FRAMES", "AEB_REDO", "AEB_DRY_RUN", "EVAL_AEB_CLIPS"):
        assert var in src or var in _rt(os.path.join(WS, "commands", "25_eval_capture.sh"))
    cap = _rt(os.path.join(WS, "commands", "25_eval_capture.sh"))
    assert "--trigger" in cap and "aeb_activation" in cap and "--image-max-px" in cap


# ------------------------------------------------------------------------------------------------ timeouts and retries
GRANDCHILD = textwrap.dedent('''
    import subprocess, sys, time
    beat = sys.argv[1]
    code = "import time\\nwhile True:\\n    open(%r, 'a').write('x'); time.sleep(0.1)" % beat
    subprocess.Popen([sys.executable, "-c", code])      # the "GPU capture": a grandchild of the step, like python under sh
    time.sleep(60)
''')


def _beat_size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def test_a_timeout_kills_the_whole_process_tree_not_only_the_first_process(tmp_path):
    script = tmp_path / "gc.py"
    script.write_text(GRANDCHILD, encoding="utf-8")
    beat = tmp_path / "beat.txt"
    rc, note = ON.run_step([sys.executable, str(script), str(beat)], dict(os.environ), str(tmp_path / "step.log"), 2.0)
    assert rc == -9 and "process tree killed" in note
    import time
    assert _beat_size(beat) > 0                                   # the grandchild did run
    time.sleep(0.5)
    before = _beat_size(beat)
    time.sleep(1.0)
    assert _beat_size(beat) == before                             # and is dead now: nothing writes any more


def test_the_default_capture_timeout_is_derived_from_the_estimate():
    assert ON.capture_timeout_s(None, 100, 0.5) == 30 * 60                    # never below 30 minutes
    assert ON.capture_timeout_s(None, 3000, 2.0) == 3 * 3000 * 2.0             # 3 x the estimate of one recording
    assert ON.capture_timeout_s(0.0, 3000, 2.0) is None                       # explicit 0 = no limit
    assert ON.capture_timeout_s(1.5, 3000, 2.0) == 90.0


def test_a_failed_report_is_retried_without_repeating_the_capture(env):
    env.scene("a_lead.scene")
    assert env.run("--profile", "no_such_profile") == 1                        # capture ok, report fails
    assert len(env.called()) == 1
    state = os.path.join(env.out, "overnight", "b1", "state")
    assert os.path.isfile(os.path.join(state, "a_lead.captured")) and os.path.isfile(os.path.join(state, "a_lead.failed"))
    assert env.run() == 0
    assert len(env.called()) == 1                                               # the capture was NOT run again
    assert "capture already complete" in env.log() and os.path.isfile(os.path.join(state, "a_lead.done"))
    assert not os.path.isfile(os.path.join(state, "a_lead.failed"))


def test_a_partial_bundle_of_a_failed_capture_is_removed_before_the_retry(env):
    env.scene("a_lead.scene")
    stale = os.path.join(env.runs, "aeb_b1_a_lead", "frames")
    os.makedirs(stale)
    Path(stale, "half_written.json").write_text("{}")
    assert env.run() == 0
    assert not os.path.exists(os.path.join(stale, "half_written.json")) and "removing the partial bundle" in env.log()
