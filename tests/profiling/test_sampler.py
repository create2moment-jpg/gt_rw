"""tools/profiling/sampler.py: the program runs as python itself would run it, and the report names where its time went."""
from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import pytest
from profiling_helpers import change, profiled, python, report, without_profile_line, write

SHOW = """
import json, sys
if __name__ == "__main__":
    m = sys.modules["__main__"]
    print(json.dumps([sys.argv, sys.path, __file__, __name__, m.__dict__ is globals(), __spec__ and __spec__.name, __package__,
                      type(__loader__).__name__, sorted(k for k in globals() if k not in ("json", "sys", "m"))]))
"""


@pytest.mark.parametrize("flags", [("-B",), ("-I", "-B"), ("-P", "-B")])
@pytest.mark.parametrize("program", [("app/show.py", "a b", "--x=1", ""), ("-m", "app.show", "a b", "--", "-m")])
def test_the_program_sees_what_python_itself_gives_it(ws: Path, flags: tuple[str, ...], program: tuple[str, ...]) -> None:
    write(ws, "show.py", SHOW)
    plain, ours = python(ws, *flags, *program), profiled(ws, *program, flags=flags)
    assert (ours.returncode, ours.stdout) == (plain.returncode, plain.stdout), ours.stderr
    assert without_profile_line(ours.stderr) == plain.stderr


@pytest.mark.parametrize("body", [
    "raise SystemExit(7)", "raise SystemExit('a reason')", "import sys; sys.exit()", "import os; os._exit(5)",
    "def f():\n    raise ValueError('bad')\ntry:\n    f()\nexcept ValueError as e:\n    raise RuntimeError('worse') from e",
    "raise KeyboardInterrupt", "x = = 1",
    "import atexit, threading, time\natexit.register(print, 'bye')\nthreading.Thread(target=lambda: (time.sleep(.3), print('thread'))).start()\nprint('main')",
    "import sys\nsys.excepthook = lambda k, v, tb: print('mine', k.__name__, tb.tb_frame.f_code.co_name, tb.tb_lineno)\n1 / 0"])
def test_exit_code_output_and_traceback_stay(ws: Path, body: str) -> None:
    script = write(ws, "end.py", body + "\n")
    for program in ((script,), ("-m", "app.end")):
        plain, ours = python(ws, *program), profiled(ws, *program)
        assert (ours.returncode, ours.stdout) == (plain.returncode, plain.stdout)
        assert without_profile_line(ours.stderr) == plain.stderr


@pytest.mark.parametrize("program", [("app/none.py",), ("-m", "app.none")])
def test_a_missing_program_is_reported_as_python_does(ws: Path, program: tuple[str, ...]) -> None:
    plain, ours = python(ws, *program), profiled(ws, *program)
    assert ours.returncode == plain.returncode != 0
    assert without_profile_line(ours.stderr) == plain.stderr


def test_the_slow_function_is_named_and_a_library_counts_for_its_caller(ws: Path) -> None:
    script = write(ws, "slow.py", """
import statistics, time
def planted(until):
    while time.perf_counter() < until:
        statistics.pvariance(range(300))
def quick():
    return sum(range(1000))
quick()
planted(time.perf_counter() + 3)
""")
    r = profiled(ws, script, "secret_recording")
    text, doc = report(ws)
    assert r.returncode == 0 and r.stderr.startswith("profile: Most time: ") and r.stderr.endswith("; report: report/profile.txt\n")
    assert text.splitlines()[0] == doc["sentence"] and "app/slow.py:planted" in doc["sentence"]
    assert doc["our_code"][0]["name"] == "app/slow.py:planted" and doc["our_code"][0]["share"] > 0.8
    assert doc["innermost"][0]["name"].split(" in ")[-1].startswith(("statistics.py:", "fractions.py:"))
    assert doc["finished"] and doc["cpu_s"] > 1
    for private in (str(ws), ws.as_posix(), str(Path.home()), "secret_recording"):
        assert private not in text and private not in json.dumps(doc)


def test_waiting_is_shown_as_waiting_and_the_work_beside_it_is_named(ws: Path) -> None:
    script = write(ws, "waits.py", """
import subprocess, sys, threading, time
lock = threading.Lock()
def pause():
    time.sleep(1.2)
def child():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"], stdout=subprocess.PIPE)
    for _ in p.stdout:
        pass
    p.wait()
def locked():
    lock.acquire()
    threading.Timer(1, lock.release).start()
    with lock:
        pass
def busy():
    end = time.perf_counter() + 1
    while time.perf_counter() < end:
        pass
pause(); child(); locked()
t = threading.Thread(target=busy); t.start(); t.join()
""")
    assert profiled(ws, script).returncode == 0
    text, doc = report(ws)
    waits = " | ".join(x["name"] for x in doc["waiting"])
    for expected in ("a pause (sleep): time.sleep in app/waits.py:pause", "a child process: next(p.stdout) in app/waits.py:child",
                     "with lock in app/waits.py:locked", "threading.py:Thread.join"):
        assert expected in waits, text
    assert sum(x["share"] for x in doc["our_code"]) < 0.3, text
    assert doc["sentence"].startswith("Most time: waiting for ") and "most work in another thread: " in doc["sentence"] and "waits.py:busy" in doc["sentence"]


def test_spawned_children_get_the_real_program(ws: Path) -> None:
    script = write(ws, "spawn.py", """
import multiprocessing, sys
def work(x):
    import __main__
    return x * 2, __main__.__file__.endswith("spawn.py"), sys.argv[1:], "profiling" in str(sys.path), [k for k in vars(__main__) if "spec" in k or k == "module"]
if __name__ == "__main__":
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        print(pool.map(work, [21]))
""")
    for program in ((script,), ("-m", "app.spawn")):
        for flags in (("-B",), ("-I", "-B")):
            if flags[0] == "-I" and program[0] == "-m":
                continue   # python -I does not find a module of the current folder
            r = profiled(ws, *program, "a b", flags=flags)
            assert r.stdout == "[(42, True, ['a b'], False, ['__spec__'])]\n", r.stderr
            assert r.stderr.count("profile: ") == 1


@pytest.mark.skipif(os.name != "posix", reason="needs fork and signals")
def test_a_forked_child_and_a_terminated_run(ws: Path) -> None:
    script = write(ws, "fork.py", "import os\nif os.fork():\n    os.wait()\nprint('x', flush=True)\n")
    r = profiled(ws, script)
    assert (r.stdout, r.stderr.count("profile: ")) == ("x\nx\n", 1)
    script = write(ws, "term.py", "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n")
    assert profiled(ws, script).returncode == -signal.SIGTERM


@pytest.mark.parametrize(("find", "put"), [
    ("    call = called(frame.f_code, frame.f_lasti)\n", "    raise RuntimeError('/home/someone/x')\n"),
    ("        self.workers = Workers(self.out / \"workers\")\n", "        raise OSError('/home/someone/x')\n"),
    ('        """Write both files (each replaced in one step) and return the sentence."""\n', "        raise KeyError('/home/someone/x')\n")])
def test_a_broken_profiler_says_so_once_and_the_program_goes_on(ws: Path, find: str, put: str) -> None:
    change(ws, find, put)
    r = profiled(ws, write(ws, "ok.py", "import time\ntime.sleep(.5)\nprint('done')\nraise SystemExit(3)\n"))
    assert (r.returncode, r.stdout) == (3, "done\n")
    assert r.stderr.count("profile: switched off (") == 1 and len(r.stderr.splitlines()) == 1 and "someone" not in r.stderr


def test_a_short_run_says_nothing_and_a_running_one_has_a_report(ws: Path) -> None:
    assert "profile: too short to say (" in profiled(ws, write(ws, "short.py", "pass\n")).stderr
    change(ws, "COLLECT_S, REFRESH_S, GPU_S = 10.0, 60.0,", "COLLECT_S, REFRESH_S, GPU_S = 2.2, 2.2,")
    r = profiled(ws, write(ws, "killed.py", "import os, time\ntime.sleep(3)\nos._exit(9)\n"))
    text, doc = report(ws)
    assert r.returncode == 9 and not doc["finished"] and "stopped before its end" in text and "waiting for a pause" in text
    assert not list((ws / "report").glob("*.tmp"))


def test_the_report_stays_small_whatever_the_program_does(ws: Path) -> None:
    change(ws, "MAX_KEYS = 5000 ", "MAX_KEYS = 20 ")
    many = "import time\n" + "".join(f"def f{i}():\n    end = time.perf_counter() + .05\n    while time.perf_counter() < end: pass\n" for i in range(60))
    r = profiled(ws, write(ws, "many.py", many + "".join(f"f{i}()\n" for i in range(60))))
    text, doc = report(ws)
    assert r.returncode == 0 and "(other functions)" in text and " more, " in text
    assert len(doc["our_code"]) == 15 and len(text.splitlines()) < 80
