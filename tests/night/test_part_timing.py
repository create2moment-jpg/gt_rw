"""Where the time of a part goes (part_timing.py), and parts the loader of the project would cut."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import overnight as O  # pyrefly: ignore[missing-import]
import part_timing as PT  # pyrefly: ignore[missing-import]
from test_overnight import drive, state

MARK = "x WARNING Starting new iterator\n"


def watched(tmp_path: Path, use: dict[int, int | None], marks: tuple[int, ...] = (10, 100), saved: int | None = 160) -> dict:
    """A run of 170 s, looked at every 2 s: marks at these seconds, GPU use from these seconds on."""
    now = [1000.0]
    dump = tmp_path / "dump"
    dump.mkdir()
    log = tmp_path / "log.txt"
    log.write_text("+ evaluate.py\n", encoding="utf-8")
    t = PT.PartTiming(log, dump, lambda: (9, use[max(k for k in use if k <= now[0] - 1000)]), clock=lambda: now[0], proc=tmp_path / "none")
    for s in range(0, 170, 2):
        now[0] = 1000.0 + s
        if s in marks:
            with log.open("a", encoding="utf-8") as fh:
                fh.write(MARK)
        if s == saved:
            for i, name in enumerate(("predictions.parquet", "dataset_manifest.json")):
                (dump / name).write_bytes(b"x")
                os.utime(dump / name, (now[0] + 2 * i, now[0] + 2 * i))
        t.tick(1)
    now[0] = 1170.0
    return t.result()


def test_the_phases_come_from_the_last_mark_and_the_first_gpu_work(tmp_path: Path) -> None:
    r = watched(tmp_path, {0: 0, 12: 90, 20: 0, 120: 40})  # GPU work of the summary at 12 s does not count
    assert (r["startup_s"], r["warmup_s"], r["predict_s"], r["write_s"], r["rest_s"], r["total_s"]) == (100, 20, 40, 2, 8, 170)
    assert r["gpu_pct"] == 40, "the zeros while the loader starts are not part of the mean"
    assert r["cpu_cores"] is None, "no /proc: not known, never 0"
    assert "start-up 1m40s, first data 20s, predictions 40s (10.0 frames/s)" in PT.part_line(r, 400, 12)


def test_what_was_not_seen_is_not_known(tmp_path: Path) -> None:
    for name in ("mark", "saver"):
        (tmp_path / name).mkdir()
        r = watched(tmp_path / name, {0: 50}, marks=()) if name == "mark" else watched(tmp_path / name, {0: 50}, saved=None)
        assert r["predict_s"] is None and "not known" in PT.part_line(r, 0, 12), name
    (tmp_path / "gpu").mkdir()
    r = watched(tmp_path / "gpu", {0: None})
    assert (r["warmup_s"], r["predict_s"], r["gpu_pct"]) == (None, 60, None)
    assert "could not be read" in PT.limit_text({"a": {"timing": r, "status": "done", "batch": 8}}, batch=8, workers=4, cores=8, rehearsal=False)


def part(**kw: float) -> dict:
    t = {"startup_s": 20, "warmup_s": 5, "predict_s": 200, "write_s": 5, "rest_s": 5, "total_s": 235, "gpu_pct": 20, "cpu_cores": 3, "main_cores": 0.3, "machine_cores": 4}
    return {"status": "done", "batch": 8, "timing": {**t, **kw}}


@pytest.mark.parametrize(("numbers", "said"), [
    ({"gpu_pct": 85}, "rarely idle"),
    ({"gpu_pct": 60}, "no clear limit"),
    ({"cpu_cores": 11, "machine_cores": 23}, "The CPU is full (23.0 of 24 cores)"),
    ({"cpu_cores": 12, "machine_cores": 13}, "The 12 loader workers are busy all the time and 11 cores are free"),
    ({"main_cores": 1.0}, "The main process of the evaluator is busy"),
    ({}, "cannot tell"),
    ({"predict_s": 30}, "little to judge from"),
    ({"startup_s": 100, "total_s": 315}, "start-up takes 32 %"),
])
def test_the_limit_is_said_only_from_the_numbers(numbers: dict, said: str) -> None:
    assert said in PT.limit_text({"n_c000": part(**numbers)}, batch=8, workers=12, cores=24, rehearsal=False)


def test_second_tries_do_not_decide_and_a_rehearsal_gives_no_shares() -> None:
    chunks = {"n_c000": part(gpu_pct=85), "n_catch000": {**part(gpu_pct=5, startup_s=200), "batch": 1}}
    text = PT.limit_text(chunks, batch=8, workers=12, cores=24, rehearsal=False)
    assert "rarely idle" in text and "a second time take 50 %" in text
    assert "second time" not in PT.limit_text(chunks, batch=8, workers=12, cores=24, rehearsal=True)
    assert PT.limit_text({}, batch=8, workers=12, cores=24, rehearsal=False) == ""
    assert len(PT.table({f"n_c{i:03d}": part() for i in range(30)})) == PT.MAX_ROWS + 4
    assert "known" not in PT.table({"n_c000": {"timing": {"total_s": 2, "predict_s": None}}})[-1], "no row of zeros when nothing is known"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_the_cpu_of_the_loader_workers_is_counted(tmp_path: Path) -> None:
    code = "import subprocess,sys,time\np=subprocess.Popen([sys.executable,'-c','while True: pass'])\ntime.sleep(60)"
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        (tmp_path / "log.txt").write_text(MARK, encoding="utf-8")
        t = PT.PartTiming(tmp_path / "log.txt", tmp_path, lambda: (1, 50))
        end = time.time() + 14
        while time.time() < end:
            t.tick(proc.pid)
            time.sleep(0.5)
        r = t.result()
        assert 0.5 < r["cpu_cores"] < 1.4 and r["main_cores"] < 0.3 and r["machine_cores"] >= r["cpu_cores"] - 0.2, r
    finally:
        os.killpg(proc.pid, 9)  # pyrefly: ignore[missing-attribute]
        proc.wait()


def test_only_batch_1_fills_up_and_a_run_begun_before_goes_on() -> None:
    s = O.Settings()
    assert O.FILL in O.evaluate_overrides(s, [], "d", "c", 1, 4)
    assert O.FILL not in O.evaluate_overrides(s, [], "d", "c", 1, 4, fill=False)
    assert not [x for b in (0, 2, 8) for x in O.evaluate_overrides(s, [], "d", "c", b, 4) if "drop_last" in x], "0 is what asked_key uses"


def test_a_part_shows_its_time_and_filling_that_fails_is_left_out(tmp_path: Path) -> None:
    r = drive(tmp_path, NIGHT_BATCH="1", NIGHT_CHUNK="2", FAKE_SLOW="5", FAKE_FILL="1")
    out = r.stdout + r.stderr
    chunks = state(tmp_path)["chunks"]
    assert {c["status"] for c in chunks.values()} == {"done"}, out[-3000:]
    assert out.count("once more without filling up") == 1, "tried once, then known"
    assert all(c["timing"]["predict_s"] >= 2 for c in chunks.values()), chunks
    assert "time: start-up" in out and "TIME OF THE PARTS" in out and "WHAT LIMITS IT: " in out


def test_fewer_recordings_than_the_batch_are_evaluated_with_batch_1(tmp_path: Path) -> None:
    r = drive(tmp_path, NIGHT_BATCH="8", NIGHT_CHUNK="8")
    assert "fewer than the batch of 8: evaluated with batch 1" in r.stdout, r.stdout[-3000:]
    assert {c["batch"] for c in state(tmp_path)["chunks"].values()} == {1}


def test_the_debug_blocks_of_a_part() -> None:
    timing = {"startup_s": 40.0, "warmup_s": 5.0, "predict_s": 100.0, "write_s": 3.0, "rest_s": 1.0, "gpu_pct": 61.0, "cpu_cores": 7.5, "main_cores": 0.9, "machine_cores": 8.0}
    rec = {"status": "incomplete", "recordings": 24, "missing": ["a"], "frames": 1400, "boxes": 9, "gpu_peak_mb": 9000, "seconds": 149.0, "timing": timing}
    lines = O.part_result("RESULT night_c001", rec, [100.0, 200.0], 4)
    text = "\n".join(lines)
    assert "23 of 24" in text and "14.0 frames/s" in text and "4 parts, about" in text and "61.0 %" in text and "2m29s" in text
    empty = "\n".join(O.part_result("RESULT x", {**rec, "frames": 0, "gpu_peak_mb": 0, "timing": dict.fromkeys(timing)}, [], 0))
    assert "speed             ?" in empty and "still to do" not in empty
    block = O.part_block(O.Settings(), "PART 2 of 9: x", 5, 1, 5, True)
    assert "<- instead of 8" in block[2] and "filled up" in block[4]
