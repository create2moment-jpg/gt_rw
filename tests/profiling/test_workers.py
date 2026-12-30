"""The run time profiler in worker processes: their work is named, and a worker never notices it."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from profiling_helpers import WS, change, profiled, python, report, write

SLOW = """
import os, sys, time
def planted(x, s=2.5):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        sum(range(500))
    return x * 2
"""
POOL = SLOW + """
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
if __name__ == "__main__":
    with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
        print(list(pool.map(planted, range(3))))
"""


def _same(ws: Path, script: str) -> str:
    """Run it with and without the profiler: the same output and exit code; returns the line of the profiler."""
    plain, ours = python(ws, "-B", script), profiled(ws, script)
    assert (ours.returncode, ours.stdout) == (plain.returncode, plain.stdout), ours.stderr
    lines = [x for x in ours.stderr.splitlines() if x.startswith("profile: ")]
    assert len(lines) == 1 and len(ours.stderr.splitlines()) == len(plain.stderr.splitlines()) + 1, ours.stderr
    assert not (ws / "report" / "workers").exists()
    return lines[0]


def test_the_slow_function_in_a_pool_is_named(ws: Path) -> None:
    (ws / "report" / "workers").mkdir(parents=True)
    (ws / "report" / "workers" / "1_1.done").write_text('{"new": true, "wall_s": 9e9, "cpu_s": 0, "main": [[["old", "old", "", ""], 9e9]]}', encoding="utf-8")
    line = _same(ws, write(ws, "pool.py", POOL))
    text, doc = report(ws)
    assert line.startswith("profile: Most time: the main program waits for its workers; most work in the workers: "), text
    assert "app/pool.py:planted" in line and line.endswith(" % of their time; report: report/profile.txt")
    assert doc["workers"]["processes"] == 2 and 7 < doc["workers"]["wall_s"] < 100 and "WORKERS: 2 processes" in text and "old" not in text
    assert doc["workers_our_code"][0]["name"] == "app/pool.py:planted"
    assert abs(doc["workers_our_code"][0]["seconds"] - 7.5) < 1.5, text


def test_an_idle_worker_waits_and_a_child_of_a_child_is_seen(ws: Path) -> None:
    _same(ws, write(ws, "nested.py", SLOW + """
import multiprocessing as mp
def middle():
    p = mp.get_context("spawn").Process(target=planted, args=(1,))
    p.start(); p.join()
def idle(conn):
    print(conn.recv(), flush=True)
if __name__ == "__main__":
    a, b = mp.get_context("spawn").Pipe()
    p = mp.get_context("spawn").Process(target=idle, args=(b,)); p.start()
    q = mp.get_context("spawn").Process(target=middle); q.start(); q.join()
    a.send("task"); p.join()
"""))
    text, doc = report(ws)
    assert doc["workers"]["processes"] == 3 and doc["workers_our_code"][0]["name"] == "app/nested.py:planted", text
    assert any("app/nested.py:idle" in x["name"] for x in doc["workers_waiting"]) and not any(":idle" in x["name"] for x in doc["workers_our_code"]), text


def test_workers_that_crash_or_are_killed(ws: Path) -> None:
    _same(ws, write(ws, "crash.py", SLOW + """
import multiprocessing as mp
def dies():
    planted(1); os._exit(9)
def raises():
    raise ValueError("bad")
if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=t) for t in (dies, raises)] + [ctx.Process(target=planted, args=(1, 60))]
    [p.start() for p in ps]
    [p.join() for p in ps[:2]]
    time.sleep(1); ps[2].kill(); ps[2].join()
    print([p.exitcode for p in ps[:2]], ps[2].exitcode != 0)
"""))
    text, doc = report(ws)
    assert doc["workers"]["processes"] == 3 and doc["workers_our_code"][0]["name"] == "app/crash.py:planted", text


@pytest.mark.parametrize("put", ["raise RuntimeError('x')", "exec('x = = 1')", "import sys; sys.stdout.flush(); raise ImportError"])
def test_a_broken_start_leaves_the_worker_as_it_is(ws: Path, put: str) -> None:
    change(ws, "    module.Worker({folder!r}).start()\n", f"    {put}\n")
    _same(ws, write(ws, "pool.py", POOL))
    assert "WORKERS:" not in report(ws)[0]


def test_a_worker_whose_profiler_fails_says_nothing(ws: Path) -> None:
    change(ws, "        self.save_s = min(2 * self.save_s, WORKER_S)\n", "        raise RuntimeError('x')\n")
    _same(ws, write(ws, "pool.py", POOL))


def test_many_replaced_workers_leave_few_files(ws: Path) -> None:
    change(ws, "COLLECT_S, REFRESH_S, GPU_S = 10.0,", "COLLECT_S, REFRESH_S, GPU_S = 0.3,")
    change(ws, "MAX_FILES = 500 ", "MAX_FILES = 8 ")
    script = write(ws, "many.py", SLOW + """
import multiprocessing as mp
if __name__ == "__main__":
    most = 0
    for _ in range(12):
        ps = [mp.get_context("spawn").Process(target=planted, args=(1, .2)) for _ in range(2)]
        [p.start() for p in ps]; [p.join() for p in ps]
        if len(sys.argv) > 1: most = max(most, len(os.listdir(sys.argv[1])))
    print(most)
""")
    r = profiled(ws, script, str(ws / "report" / "workers"))
    text, doc = report(ws)
    assert r.returncode == 0 and int(r.stdout) <= 8, r.stdout + r.stderr
    assert doc["workers"]["processes"] == 24 and abs(doc["workers_our_code"][0]["seconds"] - 4.8) < 1.5, text


def test_sums_are_counted_once_when_they_are_taken_from_a_living_worker(ws: Path) -> None:
    change(ws, "GONE_S = 60.0 ", "GONE_S = 0.2 ")   # every file is soon 'of a killed worker', and the worker goes on
    change(ws, "COLLECT_S, REFRESH_S, GPU_S = 10.0,", "COLLECT_S, REFRESH_S, GPU_S = 0.3,")
    _same(ws, write(ws, "pool.py", POOL))
    text, doc = report(ws)
    assert doc["workers"]["processes"] == 2 and abs(doc["workers_our_code"][0]["seconds"] - 7.5) < 1.5, text


def test_the_pool_of_sensor_state(ws: Path) -> None:
    _same(ws, write(ws, "facts.py", f"import sys\nsys.path.insert(0, {str(WS / 'modules' / 'sensor_state' / 'src')!r})\n" + SLOW + """
from sensor_state.runtime.pool import WorkerPool
def task(init, key):
    if key == "bad": os._exit(3)
    return planted(int(key), init)
if __name__ == "__main__":
    out = {}
    WorkerPool(task, 1.0, workers=2, recycle_after=1).run(["1", "2", "bad", "3"], lambda k, v, f: out.update({k: v if f is None else f.code}))
    print(sorted(out.items()))
"""))
    text, doc = report(ws)
    seconds = {x["name"]: x["seconds"] for x in doc["workers_our_code"]}   # with a new process for every task the imports may take longer than the task
    assert abs(seconds["app/facts.py:planted"] - 3) < 0.8 and doc["workers"]["processes"] == 5, text   # 4 tasks and one more try


def test_fork_is_left_alone(ws: Path) -> None:
    if os.name != "posix":
        pytest.skip("needs fork")
    _same(ws, write(ws, "fork.py", POOL.replace('"spawn"', '"fork"')))
    assert "WORKERS:" not in report(ws)[0]


def test_the_loader_of_torch(ws: Path) -> None:
    if python(ws, "-c", "import torch").returncode:
        pytest.skip("needs torch")
    _same(ws, write(ws, "loader.py", SLOW + """
import torch
class Data(torch.utils.data.Dataset):
    def __len__(self): return 6
    def __getitem__(self, i): return planted(i, 1.0)
if __name__ == "__main__":
    print([x.tolist() for x in torch.utils.data.DataLoader(Data(), batch_size=1, num_workers=2, multiprocessing_context="spawn")])
"""))
    text, doc = report(ws)
    seconds = {x["name"]: x["seconds"] for x in doc["workers_our_code"]}
    assert "in the workers: " in doc["sentence"] and abs(seconds["app/loader.py:planted"] - 6) < 1.5, text   # importing torch may take longer
