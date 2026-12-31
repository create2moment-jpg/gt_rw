"""The tuning (tune.py) with a stand-in for the evaluator whose batches take the time written in RATES; no dataset, no GPU, no torch."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import night_tuning as NT  # pyrefly: ignore[missing-import]
import overnight as OV  # pyrefly: ignore[missing-import]
import tune as T  # pyrefly: ignore[missing-import]
from test_overnight_stop import KILLPG, SIGKILL, running, wait_for

TOOLS = Path(T.__file__).resolve().parent
# frames per second: loader processes / batch / copy ahead / evaluators -> with a cold disk, with the data in memory. The times of the batches are made up,
# so a trial is over at once. The first two batches per loader process come at once, as from a real loader: counted, they would falsify the rate
FAKE = """
import json, os, re, subprocess, sys, time
from pathlib import Path
kv = dict(x.split("=", 1) for x in sys.argv[sys.argv.index("--overrides") + 1:])
w, b = int(kv["loomy_data_config.num_workers_val"]), int(kv["loomy_data_config.batch_size_val"])
here = Path(os.environ["FAKE_DIR"])
if os.environ.get("FAKE_HANG"):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    (here / f"pids_{os.getpid()}").write_text(f"{os.getpid()} {p.pid} {Path.cwd()}")
    time.sleep(300)
cold = (here / "cold").exists()
if len(re.findall("[0-9a-f]{64}", kv["loomy_data_config.recordings"])) > 16:
    (here / "cold").unlink(missing_ok=True)
rate = json.loads(os.environ["FAKE_RATES"]).get(f"{w}/{b}/{kv.get('loomy_data_config.transfer_to_gpu', '-')}")
if os.environ.get("FAKE_FAIL") == str(w) or rate is None:
    print("torch.OutOfMemoryError: CUDA out of memory.")
    sys.exit(1)
rate = rate if cold else 2 * rate
t = time.time()
if out := os.environ.get("GTWB_PART_PROFILE"):  # the look inside, after the trials
    print(f"look inside with {w}/{b}")
    if os.environ.get("FAKE_LOOK") == "none":
        sys.exit(1)
    rows = [[i * 0.5, 500.0, 10.0, 150.0] for i in range(240)]
    Path(out).write_text(json.dumps({"counted": 240, "batch_ms": 500.0, "stages_ms": {"x.predict_next": 10, "[model]": 150, "[Callback]Saver.on_predict_batch_end": 300}, "blocks_ms": {},
        "counted_from": t - 120, "counted_to": t, "thread_s": 100.0, "rows_ms": rows, "functions": {"looks": 5000, "seconds": 120, "late_share": 0.02, "error": "",
        "stages": [["[Callback]Saver.on_predict_batch_end", 0, [["xtorch_extensions/saver.py:Saver.decode", 10, [["~values.item", 50, []]]]]]]}}))
    time.sleep(300)
with open(os.environ["GTWB_BATCH_MARKS"], "a") as fh:
    for i in range(3000):
        fh.write(f"{t:.4f}\\n")
        t += b / rate if i >= 2 * w else 0.001
print("done")
"""
RATES = {"10/8/-": 10.0, "6/8/-": 13.0, "18/8/-": 8.0, "14/8/-": 8.5, "10/8/true": 12.0, "9/8/-": 6.0, "10/1/-": 9.0, "10/24/-": 14.0}


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Settings, folders and a machine with 20 threads, all of this test."""
    for k in list(os.environ):
        if k.startswith(("NIGHT_", "FAKE_", "RUN_")):
            monkeypatch.delenv(k)
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    (tmp_path / "ck.ckpt").write_bytes(b"x")
    (tmp_path / "data" / "test" / "data_lake").mkdir(parents=True)
    (tmp_path / "data" / "test" / "data_lake" / "a.jpeg").write_bytes(b"x" * 1000)
    (tmp_path / "tmp").mkdir()
    for k, v in dict(NIGHT_DATA=tmp_path / "data", NIGHT_CHECKPOINT=tmp_path / "ck.ckpt", NIGHT_EVALUATOR=tmp_path / "fake.py", NIGHT_EVAL_PYTHON=sys.executable, FAKE_DIR=tmp_path,
                     FAKE_RATES=json.dumps(RATES), RUN_DIR=tmp_path / "run", GTWB_SETTINGS_FILE=tmp_path / "own" / "settings.toml").items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(T.tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setattr(OV, "ENOUGH_S", 0.0)
    monkeypatch.setattr(OV, "gpu_now", lambda: (900, 30))
    monkeypatch.setattr(OV, "doctor_keys", lambda _s, _n: ([f"{i:064x}" for i in range(40)], ""))
    monkeypatch.setattr(NT, "gpu_name", lambda: "A6000")
    monkeypatch.setattr(os, "cpu_count", lambda: 20)

    def forget(_files: list[str], _go_on: object) -> int:
        (tmp_path / "cold").write_text("x", encoding="utf-8")
        return 1000

    monkeypatch.setattr(T.LM, "forget_files", forget)
    OV.STOP.clear()
    old = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    yield tmp_path
    signal.signal(signal.SIGINT, old[0])
    signal.signal(signal.SIGTERM, old[1])
    OV.STOP.clear()


def test_a_whole_tuning(here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert T.main() == 0
    said = capsys.readouterr().out
    doc = json.loads((here / "run" / "report" / "tuning.json").read_text(encoding="utf-8"))
    rows = {r["trial"]["id"]: r for r in doc["rows"]}
    assert list(rows) == ["now", "memory", "now_again", "loaders_18", "loaders_14", "loaders_6", "batch_24"]
    assert doc["answered"] == {"lean_off": "the disk is the limit", "batch_16": "batch 24 fits and is faster", "batch_1": "batch 24 fits and is faster", "copy_ahead": "the disk is the limit", "two": "the disk is the limit"}
    want = {"now": 10, "memory": 20, "loaders_6": 13, "loaders_18": 8, "loaders_14": 8.5, "now_again": 10, "batch_24": 14}
    for k, v in want.items():  # "memory" is fast because nothing was forgotten before it
        assert rows[k]["rate"] == pytest.approx(v, rel=0.02), (k, rows[k])
    assert rows["memory"]["rounds"] == rows["now"]["rounds"], "it reads no further than the trial before it"
    text = (here / "run" / "report" / "tuning.txt").read_text(encoding="utf-8")
    assert "WHAT HOLDS IT UP: the disk." in text and "SSD could make the predictions up to 2.0 times as fast" in text and text.strip() in said
    assert "FASTEST: batch 24 (10 loader processes), 40% faster than now." in text and "SAVED as the default of the nights: batch 24, 10 loader processes" in text and "Left out, no longer needed: without the lighter main process (the disk is the limit); batch 16" in text
    assert "Batch 24 fits: 900 MB of GPU memory at most." in text and "gives 10.0: faster. Saved. A larger batch loses" in text
    assert NT.load(OV.Settings.config, str(here / "data"))[0] == NT.Tuning(time.strftime("%Y-%m-%d"), 10, 24, slow_disk=True), "the read-ahead of the night goes by it"
    [row] = NT.board()["rows"]
    assert row["config"] == OV.Settings.config and (row["best"]["batch"], row["best"]["workers"], row["best"]["kind"]) == (24, 10, "tune") and row["best"]["frames_s"] == pytest.approx(14, rel=0.02)
    assert not list((here / "tmp").iterdir()), "the temporary folder is gone"
    debug = [line.split("DEBUG ", 1)[1] for line in said.splitlines() if "DEBUG " in line]
    assert any(line.split()[:6] == ["8", "24", "10", "1", "as", "config"] for line in debug), debug
    big = debug[next(i for i, line in enumerate(debug) if line.startswith("---- TRIAL 8: batch 24")):]
    assert big[1].split() == ["batch", "24", "<-", "instead", "of", "8", "batch_size_val"] and big[2].split() == ["loader", "processes", "10", "num_workers_val"]
    assert "  GPU memory        900 MB at most" in debug and "  speed             14.0 frames/s" in debug


def test_the_look_inside_comes_last_and_its_report_names_the_function(here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(T.LM, "files_of", lambda *_a: None)  # the disk is not known to be the limit
    monkeypatch.setenv("FAKE_RATES", json.dumps({**RATES, "6/8/-": 10.0}))
    assert T.main() == 0
    said = capsys.readouterr().out
    doc = json.loads((here / "run" / "report" / "performance.json").read_text(encoding="utf-8"))
    assert said.index("SAVED as") < said.index("STATUS profiling, the last step") < said.index("PERFORMANCE: The main process is the limit") < said.index("STATUS tuning finished"), said[-3000:]
    assert doc["schema"] == "gtwb.performance/1" and doc["kind"] == "tune" and doc["answer"]["limit"] == "main" and "Saver.decode (saver.py), 60 % of the time" in doc["answer"]["sentence"]
    assert doc["functions"]["top"][0] == {"name": "xtorch_extensions/saver.py:Saver.decode", "stage": "Saver: on_predict_batch_end", "ms": 300, "share": 0.6, "call": "values.item", "call_ms": 250}
    assert doc["speed"]["frames_s"] == pytest.approx(28, rel=0.02) and doc["speed"]["profiled_frames_s"] == 48.0 and doc["speed"]["with_profiler"] is False, "the speed is that of the trials"
    assert "batch_24" in [r["id"] for r in doc["trials"]["rows"]] and doc["next"][0]["set"] == {"NIGHT_BATCH": "auto"}
    assert "lean_off" in [r["id"] for r in doc["trials"]["rows"]] and "The lighter main process brings" in said
    assert str(here) not in json.dumps(doc) and not list((here / "tmp").iterdir()), "no folders in the report, none left behind"


@pytest.mark.parametrize("why", ["none", "time", "off"])
def test_without_a_look_inside_the_tuning_stands_and_the_report_says_why(here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: str) -> None:
    monkeypatch.setenv("FAKE_LOOK", why)
    if why == "time":
        monkeypatch.setattr(T, "look_inside", lambda *_a: ({}, "time"))
    if why == "off":
        monkeypatch.setenv("NIGHT_TUNE_LOOK", "0")
    assert T.main() == 0
    said = capsys.readouterr().out
    assert ("STATUS profiling, the last step" in said) is (why != "off")
    doc = json.loads((here / "run" / "report" / "performance.json").read_text(encoding="utf-8"))
    assert "no look inside: " in said and "STATUS tuning finished" in said and NT.path().exists()
    assert "batch" not in doc and doc["answer"]["sentence"].startswith("The limit: the disk") and doc["trials"]["disk_gain"] == pytest.approx(1, rel=0.05)
    assert (doc["next"][-1]["set"] or {}).get("NIGHT_TUNE_MINUTES") == ("120" if why == "time" else None)
    assert (doc["next"][-1]["set"] or {}).get("NIGHT_TUNE_LOOK") == ("1" if why == "off" else None)


def test_what_does_not_fit_gives_the_next_smaller_one_its_turn(here: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(T.LM, "files_of", lambda *_a: None)  # no trial with the data in memory: the disk is not known to be the limit
    monkeypatch.setenv("FAKE_RATES", json.dumps({**{k: v for k, v in RATES.items() if k not in ("18/8/-", "10/24/-")}, "14/8/-": 10.1, "10/16/-": 10.0}))
    assert T.main() == 0
    doc = json.loads((here / "run" / "report" / "tuning.json").read_text(encoding="utf-8"))
    rows = {r["trial"]["id"]: r for r in doc["rows"]}
    assert list(rows) == ["now", "now_again", "lean_off", "loaders_18", "loaders_14", "batch_24", "batch_16", "batch_1", "copy_ahead", "two"]
    assert doc["answered"] == {"loaders_6": "14 are as fast as now"}
    assert rows["batch_24"]["rate"] is None and "out of memory" in rows["batch_24"]["note"] and (here / "run" / "report" / "evaluator_batch_24.txt").is_file()
    text = (here / "run" / "report" / "tuning.txt").read_text(encoding="utf-8")
    assert "Copy to the GPU ahead is 20% faster. Not saved" in text and "Batch 16 fits: 900 MB" in text and "not clearly faster. Not saved." in text and "Batch 1 gives" in text


def test_a_disk_that_costs_a_little_is_not_the_limit() -> None:
    """The A6000 on 2026-12-31: 7 % with the data in memory, the GPU busy for a third of the time. "The disk is the limit" was wrong, and hid the other trials."""
    def rows(memory: float) -> list[T.Row]:
        load = {"gpu_pct": 36.0, "machine_cores": 5.0, "main_cores": 1.0, "wait_pct": 32.0}
        trials = {t.id: t for t in T.trials_of(5, 8, 10, lean=True)}
        return [T.Row(trials[k], seconds=200, rate=r, rounds=1, load=load, startup_s=108) for k, r in {"now": 28.2, "memory": memory, "now_again": 28.4}.items()]

    later = [t for t in T.trials_of(5, 8, 10, lean=True) if t.id in ("lean_off", "copy_ahead", "two")]
    v = T.judge(rows(30.2))
    assert v and v.disk == pytest.approx(0.07, abs=0.002) and [T.needless(t, rows(30.2)) for t in later] == ["", "", ""]
    assert T.bottleneck(v, rows(30.2), 10).startswith("the main process") and "does not set the speed" in T.disk_text(v, True)
    much = T.judge(rows(45))
    assert much and T.bottleneck(much, rows(45), 10).startswith("the disk") and [T.needless(t, rows(45)) for t in later] == ["the disk is the limit"] * 3


def test_the_board_keeps_the_best_and_the_last_speed_of_every_config(here: Path) -> None:
    def speed(rate: float, kind: str = "tune") -> NT.Speed:
        return NT.Speed(kind, "2026-12-31", "v1", rate, 8, 5, 36.0, 108.0, "run")

    assert NT.board() == {"rows": [], "problem": ""}
    a, b = NT.key_of("a", str(here)), NT.key_of("b", str(here))
    assert [NT.note_speed(speed(28.3), a), NT.note_speed(speed(20.0, "night"), a), NT.note_speed(speed(40.0), b)] == [True, False, True]
    assert [(r["config"], r["best"]["frames_s"], r["last"]["frames_s"], r["last"]["kind"]) for r in NT.board()["rows"]] == [("b", 40.0, 40.0, "tune"), ("a", 28.3, 20.0, "night")]
    file = NT.path().with_name(NT.BOARD_FILE)
    file.write_text("{", encoding="utf-8")
    assert "cannot be read" in NT.board()["problem"] and NT.note_speed(speed(1.0), a) and len(NT.board()["rows"]) == 1


def test_two_evaluators_are_left_out_when_the_gpu_is_busy() -> None:
    now, _memory, again, *_rest, two = T.trials_of(5, 8, 10)
    rows = [T.Row(now, rate=10.0, load={"gpu_pct": 97}), T.Row(again, rate=10.0)]
    assert T.needless(two, rows) == "the GPU is busy already"
    assert not T.needless(two, [T.Row(now, rate=10.0, load={"gpu_pct": 30}), T.Row(again, rate=10.0)])


def test_a_trial_says_how_far_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    now, said = [1000.0], []
    monkeypatch.setattr(T, "time", type("Clock", (), {"time": staticmethod(lambda: now[0])}))
    night = type("N", (), {"debug_lines": True, "debug": staticmethod(said.extend)})()
    meter = T.LM.Meter(lambda: (9000, 80), lambda: now[0], "", Path("/nowhere"))
    marks: list[float] = []
    p = T.Progress(night, T.trials_of(5, 8, 10)[0], meter, lambda: [marks])
    for step, count in ((10, 0), (30, 0), (60, 6), (90, 21)):  # seconds, marks so far
        now[0], marks[:] = 1000.0 + step, [float(i) for i in range(count)]
        meter.tick(1)
        p.tick()
    assert [x.split()[0] for x in said] == ["time", "30s", "1m00s", "1m30s"] and "starting" in said[1] and "first batches" in said[2]
    assert said[3].split() == ["1m30s", "timing", "20", "160", "4.0", "80.0", "9000", "?", "?", "?"] and len({len(x) for x in said}) == 1, said


def test_the_total_limit_leaves_out_the_less_important_trials(here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    now = [time.time()]
    monkeypatch.setattr(T, "time", type("Clock", (), {"time": staticmethod(lambda: now[0]), "strftime": staticmethod(time.strftime)}))
    rate = {"now": 10.0, "memory": 10.0, "now_again": 10.0, "lean_off": 8.0, "loaders_18": 14.0, "batch_24": 10.0}

    def trial(_n: object, t: T.Trial, _h: list[str], limit_s: int, *_a: object) -> T.Row:
        now[0] += 7 * 60
        assert limit_s <= T.TRIAL_LIMIT_S
        return T.Row(t, seconds=7 * 60, rate=rate[t.id], rounds=1, load={})

    monkeypatch.setattr(T, "run_trial", trial)
    monkeypatch.setenv("NIGHT_TUNE_MINUTES", "55")
    monkeypatch.setattr(T, "look_inside", lambda _n, t, _h, limit_s, *_a: ({}, f"{t.id} {limit_s}"))
    monkeypatch.setenv("RUN_LOG_LEVEL", "info")
    began = now[0]
    assert T.main() == 0 and now[0] - began <= 48 * 60, "7 minutes are kept for the look inside"
    doc = json.loads((here / "run" / "report" / "tuning.json").read_text(encoding="utf-8"))
    assert [r["trial"]["id"] for r in doc["rows"]] == list(rate) and doc["skipped"] == ["batch_1", "copy_ahead", "two"]
    assert doc["answered"] == {"loaders_14": "18 are faster than now", "loaders_6": "18 are faster than now", "batch_16": "batch 24 fits"}
    text = (here / "run" / "report" / "tuning.txt").read_text(encoding="utf-8")
    said = capsys.readouterr().out
    assert "DEBUG" not in said and "no look inside: loaders_18 720" in said, "it looks at the best setting"
    assert "Not tried, the time was not enough: batch 1 (10 loader processes), copy to the GPU ahead" in text and "batch 8, 18 loader processes" in text and "The disk is not the limit" in text


def test_a_night_takes_the_saved_number_only_for_auto(here: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def night() -> OV.Settings:
        s = OV.settings_from_env(False)
        OV.use_tuning(s)
        return s

    plain = night()
    assert (plain.tuning, OV.loader_workers(plain)) == ("", 10), "nothing saved: as before"
    data = str(here / "data")
    NT.save(NT.Tuning("2026-12-30", 14, 8), NT.key_of(plain.config, data))
    s = night()
    assert OV.loader_workers(s) == 14 and s.tuning == "settings from the tuning of 2026-12-30: batch 8, 14 loader processes"
    assert OV.signature(s, [], {"night": "x"}) == OV.signature(plain, [], {"night": "x"}) and OV.asked_key(s) == OV.asked_key(plain), "a night already begun goes on"
    assert OV.facts_workers(s) == OV.facts_workers(plain)
    NT.save(NT.Tuning("2026-12-31", 14, 24), NT.key_of(plain.config, data))
    s = night()
    assert (s.batch, s.chunk, s.tuning) == (24, 100, "settings from the tuning of 2026-12-31: batch 24, 14 loader processes"), "the best config is the default of a new night"
    assert "keeps what it began with: batch 8, 25" in OV.as_begun(s, {"batch": 8, "chunk": 25}) and (s.batch, s.chunk) == (8, 25)
    monkeypatch.setenv("NIGHT_BATCH", "8")
    monkeypatch.setenv("NIGHT_WORKERS", "4")
    s = night()
    assert (s.tuning, OV.loader_workers(s), s.batch) == ("", 4, 8) and OV.as_begun(s, {"batch": 6}) == "" and s.batch == 8, "what was chosen stays"
    monkeypatch.setenv("NIGHT_WORKERS", "auto")
    monkeypatch.setattr(NT, "gpu_name", lambda: "another")
    assert OV.loader_workers(night()) == 10, "tuned on another machine"
    NT.path().write_text('{"schema": "gtwb.over', encoding="utf-8")
    s = night()
    assert OV.loader_workers(s) == 10 and "cannot be read" in s.tuning and "Run Tune again" in s.tuning and "\n" not in s.tuning
    args = ([], "o", "d", "c", 8, 10)
    assert OV.evaluate_command(s, *args) == OV.evaluate_command(plain, *args), "exactly the command of before"


# ---------------------------------------------------------------- real processes
HOST = """
import os, sys
sys.path.insert(0, sys.argv[1])
import overnight as OV, tune as T
OV.doctor_keys = lambda s, n: ([f"{i:064x}" for i in range(40)], "")
T.trials_of = lambda now, batch, threads, lean=False: [T.Trial("two", "two", 2, batch, evaluators=2)]
raise SystemExit(T.main())
"""


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX only; the job runs on Linux")
def test_a_stop_ends_both_evaluators_with_their_children_and_removes_the_folder(here: Path) -> None:
    env = {**os.environ, "FAKE_HANG": "1", "TMPDIR": str(here / "tmp")}
    p = subprocess.Popen([sys.executable, "-c", HOST, str(TOOLS)], env=env, stdout=subprocess.PIPE, text=True, start_new_session=True)
    pids: list[int] = []
    try:
        assert wait_for(lambda: len([f for f in here.glob("pids_*") if len(f.read_text().split()) == 3]) == 2, 30)
        said = [f.read_text().split() for f in here.glob("pids_*")]
        pids = [int(x) for words in said for x in words[:2]]
        assert all(map(running, pids)) and all(str(here / "tmp") in words[2] for words in said)
        t = time.monotonic()
        KILLPG(p.pid, signal.SIGINT)
        out, _ = p.communicate(timeout=30)
        assert p.returncode == 130 and time.monotonic() - t < 18 and "STOPPED: nothing was saved" in out, out
        assert wait_for(lambda: not any(map(running, pids)), 3), "a process of the tuning is left"
        assert not list((here / "tmp").glob("overnight_tune_*")) and not NT.path().exists()  # torch leaves a folder of its own there
        assert (here / "run" / "report" / "tuning.txt").is_file()
    finally:
        for pid in [*pids, p.pid]:
            if running(pid):
                os.kill(pid, SIGKILL)


@pytest.mark.skipif(not importlib.util.find_spec("pytorch_lightning"), reason="needs a python with Lightning")
@pytest.mark.parametrize("profiler", ["", "empty"])  # "empty": the release configs give the Trainer a PassThroughProfiler
def test_the_real_lightning_is_asked_once_per_batch(tmp_path: Path, profiler: str) -> None:
    marks = tmp_path / "marks.txt"
    r = subprocess.run([sys.executable, "-B", str(TOOLS / "batch_marks.py"), str(Path(__file__).with_name("lightning_evaluator.py")), str(tmp_path / "pred.txt")],
                       env={**os.environ, "GTWB_BATCH_MARKS": str(marks), "SMALL_PROFILER": profiler}, capture_output=True, text=True, timeout=300, check=False, cwd=tmp_path)
    times = T.read_marks(marks)
    assert r.returncode == 0 and len((tmp_path / "pred.txt").read_text().splitlines()) == 40, r.stdout + r.stderr
    assert len(times) in (40, 41) and 0.04 < (times[-1] - times[4]) / (len(times) - 5) < 0.09, times


@pytest.mark.skipif(not importlib.util.find_spec("pytorch_lightning"), reason="needs a python with Lightning")
def test_a_profiler_of_the_config_itself_stays_and_the_log_says_so(tmp_path: Path) -> None:
    r = subprocess.run([sys.executable, "-B", str(TOOLS / "batch_marks.py"), str(Path(__file__).with_name("lightning_evaluator.py")), str(tmp_path / "pred.txt"), "short"],
                       env={**os.environ, "GTWB_BATCH_MARKS": str(tmp_path / "marks.txt"), "SMALL_PROFILER": "own"}, capture_output=True, text=True, timeout=300, check=False, cwd=tmp_path)
    assert r.returncode == 0 and "PROFILER: not possible here (the config has a profiler of its own: SimpleProfiler)" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize(("threads", "now", "tried"), [(20, 10, [18, 14, 6]), (10, 5, [8, 6, 3]), (4, 2, [1])])
def test_the_loader_counts_fit_the_machine(threads: int, now: int, tried: list[int]) -> None:
    assert [t.workers for t in T.trials_of(now, 8, threads) if t.id.startswith("loaders_")] == tried
