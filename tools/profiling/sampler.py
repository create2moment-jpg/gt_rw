"""Run time profiler for any Python command: where does the time go? Standard library only, nothing to install.

    python <flags> tools/profiling/sampler.py --out <folder> -- <script.py | -m module> <arguments>

runs the program as python itself would (``__main__``, ``sys.argv``, ``sys.path``, exit code, traceback) and looks about 50 times a second at the
line every thread is in. It writes ``profile.txt`` (for a person) and ``profile.json`` into the folder, again every minute, so that a stopped run
has a report too. ``logged()`` in commands/_common.sh puts it in front of a command when RUN_PROFILER=1 (features/profiling.md).

Time is given to the nearest function of our own code (this workspace or the model project), also when a library does the work. Only sums are kept,
never the samples. Worker processes look at themselves and are added up (sampler_watch.py). An error in here switches the profiler off with one line; the program goes on. The report has names of files and functions, no
arguments and no folders outside the project."""
from __future__ import annotations

import builtins
import contextlib
import importlib.machinery
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I leaves this folder out; taken out again: the program must not see it
from sampler_watch import (
    INTERVAL_S,
    NONE_OF_OURS,
    Key,
    Watcher,
    Workers,
    measure_workers,
    place,
    replace_file,
)

del sys.path[0]

COLLECT_S, REFRESH_S, GPU_S = 10.0, 60.0, 5.0
SHORT_S = 2.0       # a shorter run says nothing
ROWS = 15
_ME = sys._getframe().f_code.co_filename
_FOR_WORKERS = ("a worker, another thread or a lock", "another process", "a queue", "a pause (sleep)")
_ACTIVITY = ((r"importlib", "loading Python modules"), (r"\bjson\b", "reading or writing JSON"), (r"\b(un)?pickle|\bpickle", "packing or unpacking objects"),
             (r"compress\w*$|\b(zlib|gzip|lz4|zstd)", "packing or unpacking compressed data"),
             (r"\b(read\w*|fromfile|open|pread|stat|scandir|listdir)$", "reading files"),
             (r"\b(write\w*|fsync|flush|tofile|os\.replace)$", "writing files"), (r"\b(execute|fetch\w*)$|\bduckdb\b", "database queries"),
             (r"\btorch\b", "PyTorch"), (r"\b(np|numpy)\b", "NumPy calculations"))


def _length(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s // 3600:.0f} h {s % 3600 // 60:.0f} min"


def _top(sums: dict[Key, float], of: Any) -> list[tuple[Any, float]]:
    """The sums by ``of(key)`` (None = leave out), largest first."""
    out: dict[Any, float] = {}
    for key, s in sums.items():
        if (name := of(key)) is not None:
            out[name] = out.get(name, 0.0) + s
    return sorted(out.items(), key=lambda x: -x[1])


def _inner(key: Key) -> str:
    return key[1] if not key[2] else f"{key[2]} in {key[1]}"


def _at_work(key: Key) -> str | None:
    return None if key[3] else key[0]


def _innermost(key: Key) -> str | None:
    return None if key[3] else _inner(key)


def _waiting(key: Key) -> str | None:
    return f"{key[3]}: {_inner(key)}{'' if key[0] in (key[1], NONE_OF_OURS) else f', called from {key[0]}'}" if key[3] else None


def _phrase(sums: dict[Key, float], ours: str, why: str) -> tuple[str, float]:
    """(what is done for this function of ours, seconds): its one big call when there is one, else the function as a whole."""
    parts = {k: s for k, s in sums.items() if k[0] == ours and k[3] == why}
    total, (key, most) = sum(parts.values()), max(parts.items(), key=lambda x: x[1])
    if most < total / 2:
        many = f"start-up and imports of {ours.split(':')[0]}" if ours.endswith(":(top level)") else f"{ours}, in many small steps"
        return (f"waiting for {why} in {ours}" if why else many), total
    inner = key[2] or key[1]
    detail = inner if ours == NONE_OF_OURS else f"{inner} called from {ours}"
    if why:
        return f"waiting for {why} ({detail})", most
    if inner == ours:
        return f"the code of {ours} itself", most
    activity = next((words for pattern, words in _ACTIVITY if re.search(pattern, key[2]) or re.search(pattern, key[1])), "")
    return (f"{activity} ({detail})" if activity else detail), most


class Profiler(Watcher):
    """Looks at the program, adds what its workers found and writes the report."""

    save_s = COLLECT_S

    def __init__(self, out: str, program: str) -> None:
        super().__init__()
        self.out, self.program = Path(out), program
        self.gpu_samples, self.gpu_sum, self.refresh = 0, 0.0, self.t0 + REFRESH_S
        self.workers: Workers | None = None

    def start(self) -> None:
        self.workers = Workers(self.out / "workers")
        measure_workers(str(self.workers.folder.absolute()), lambda: not self.off)
        self.thread.start()
        if shutil.which("nvidia-smi"):
            threading.Thread(target=self._gpu, name="run-time-profiler-gpu", daemon=True).start()

    def save(self, done: bool) -> None:
        assert self.workers is not None
        if done:
            sentence = self.write(True)
            self.workers.remove()
            print(f"profile: {sentence}; report: report/profile.txt", file=sys.stderr, flush=True)
        elif time.perf_counter() >= self.refresh:
            self.refresh = time.perf_counter() + REFRESH_S
            self.write(False)
        else:
            self.workers.collect()

    def failed(self, e: Exception) -> None:
        with contextlib.suppress(Exception):   # only the kind of the error: its text may hold a path
            print(f"profile: switched off ({type(e).__name__} in the profiler); the command goes on without it", file=sys.stderr, flush=True)
        if self.workers is not None:
            self.workers.remove()

    def _gpu(self) -> None:
        self.mine.add(threading.get_ident())
        with contextlib.suppress(Exception):   # no answer: no GPU number, nothing else changes
            while not self.stop.wait(GPU_S):
                r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL, timeout=GPU_S, check=True)
                self.gpu_sum += max(int(x) for x in r.stdout.split())
                self.gpu_samples += 1

    def sentence(self, workers: dict[str, Any]) -> str:
        wall = time.perf_counter() - self.t0
        if wall < SHORT_S or not self.main:
            return f"too short to say ({wall:.1f} s)"
        total = sum(self.main.values())
        (ours, why), _ = _top(self.main, lambda k: (k[0], k[3]))[0]
        own, others, theirs = (_top(x, _at_work) for x in (self.main, self.others, workers["main"]))
        waits = sum(s for k, s in self.main.items() if k[3] in _FOR_WORKERS)
        if why and theirs and waits > total / 2 and theirs[0][1] > max([s for _, s in own[:1] + others[:1]], default=0.0):
            words, s = _phrase(workers["main"], theirs[0][0], "")
            return (f"Most time: the main program waits for its workers; most work in the workers: {words}, "
                    f"{100 * s / sum(workers['main'].values()):.0f} % of their time")
        words, s = _phrase(self.main, ours, why)
        text = f"Most time: {words}, {100 * s / total:.0f} % of {_length(wall)}"
        if why and (own or others):   # the main thread only waits: what is worked on, and in which thread?
            here = not others or (own and own[0][1] >= others[0][1])
            words, s = _phrase(self.main if here else self.others, (own if here else others)[0][0], "")
            text += f"; most work{'' if here else ' in another thread'}: {words}, {_length(s)}"
        return text

    def write(self, done: bool) -> str:
        """Write both files (each replaced in one step) and return the sentence."""
        assert self.workers is not None
        workers, wall, cpu = self.workers.total(), time.perf_counter() - self.t0, time.process_time() - self.cpu0
        sentence = self.sentence(workers)
        total, theirs = sum(self.main.values()), sum(workers["main"].values())
        gpu = self.gpu_sum / self.gpu_samples if self.gpu_samples else None
        idle = sum(s for k, s in self.others.items() if k[3])
        sections = [("our_code", "OUR CODE: functions at work (time in a library counts for the function of ours that called it)", _top(self.main, _at_work), total),
                    ("innermost", "INNERMOST: where exactly (the function called last)", _top(self.main, _innermost), total),
                    ("waiting", "WAITING: not work", _top(self.main, _waiting), total)]
        if self.others:
            sections.append(("other_threads", f"OTHER THREADS at work (up to {self.most_threads} at once; they waited {_length(idle)} in all)",
                             _top(self.others, lambda k: None if k[3] else f"{k[0]} ({_inner(k)})"), total))
        if workers["processes"]:
            head = f"WORKERS: {workers['processes']} processes, {_length(workers['wall_s'])} of time in all, CPU time {_length(workers['cpu_s'])}"
            sections += [("workers_our_code", f"{head}\nWORKERS, our code at work (shares are of the workers' time)", _top(workers["main"], _at_work), theirs),
                         ("workers_innermost", "WORKERS, innermost", _top(workers["main"], _innermost), theirs),
                         ("workers_waiting", "WORKERS, waiting (for their next task too): not work", _top(workers["main"], _waiting), theirs)]
        doc: dict[str, Any] = {
            "schema": 1, "sentence": sentence, "program": self.program, "finished": done, "wall_s": round(wall, 2), "cpu_s": round(cpu, 2),
            "gpu_percent": gpu if gpu is None else round(gpu, 1), "samples": self.samples, "most_other_threads": self.most_threads,
            "other_threads_waiting_s": round(idle, 2), "workers": {k: round(workers[k], 2) for k in ("processes", "wall_s", "cpu_s")}}
        text = [sentence, "", f"{self.program}: {'ended after' if done else 'still running, or stopped before its end; so far'} {_length(wall)}",
                f"CPU time {_length(cpu)}: {cpu / max(wall, 0.01):.1f} cores on average" + (", without the workers" if workers["processes"] else "")
                + ("" if gpu is None else f"; the GPU was busy {gpu:.0f} % of the time (all programs together)")]
        for name, title, table, whole in sections:
            doc[name] = [{"name": n, "share": round(s / (whole or 1.0), 4), "seconds": round(s, 2)} for n, s in table[:ROWS]]
            text += ["", title, *(f"  {100 * r['share']:5.1f} %  {r['seconds']:9.1f} s  {r['name']}" for r in doc[name])]
            if not table:
                text.append("  nothing")
            elif len(table) > ROWS:
                text.append(f"  and {len(table) - ROWS} more, {sum(s for _, s in table[ROWS:]):.1f} s")
        text += ["", "NOT SHOWN",
                 "  Child processes that are programs of their own, and workers made with fork: the time they take is 'waiting' here.",
                 "  Workers of multiprocessing (spawn) have a section of their own; of one that was killed, the last 10 seconds are missing.",
                 "  The GPU: a call that starts or awaits GPU work counts as that call. Code in C: only the line that calls it.",
                 f"  Shares are of the main thread's time, from {self.samples} looks, about {1 / INTERVAL_S:.0f} a second; a few looks more or less are chance."]
        replace_file(self.out / "profile.txt", "\n".join(text) + "\n")
        replace_file(self.out / "profile.json", json.dumps(doc, indent=1) + "\n")
        return sentence


def run_program(args: list[str]) -> None:
    """Run ``script args`` or ``-m module args`` as python would. Whatever it raises goes on to the interpreter, which sets the exit code."""
    safe = sys.flags.isolated or getattr(sys.flags, "safe_path", False)   # python -I / -P puts no folder in front of sys.path
    main: Any = types.ModuleType("__main__")
    main.__builtins__ = builtins
    if sys.version_info < (3, 14):   # later versions make it when it is asked for
        main.__annotations__ = {}
    sys.modules["__main__"] = main   # multiprocessing gives its file or module name to spawned children: they never see the profiler
    try:
        if args[0] == "-m":
            sys.argv = args[:1] + args[2:]
            if not safe:
                sys.path[0] = os.getcwd()
            runpy._run_module_as_main(args[1])  # pyrefly: ignore[missing-attribute]  # what the interpreter itself calls for -m
            return
        sys.argv = args
        if not safe:
            sys.path[0] = os.path.dirname(os.path.realpath(args[0]))
        path = os.path.abspath(args[0])
        try:
            with io.open_code(path) as f:
                source = f.read()
        except OSError as e:
            print(f"{sys.executable}: can't open file {path!r}: [Errno {e.errno}] {e.strerror}", file=sys.stderr)
            raise SystemExit(2) from None
        main.__file__, main.__cached__ = path, None
        main.__loader__ = importlib.machinery.SourceFileLoader("__main__", path)
        exec(compile(source, path, "exec", dont_inherit=True), main.__dict__)
    except SystemExit:
        raise
    except BaseException:
        shown = sys.excepthook

        def without_us(kind: Any, value: Any, tb: Any) -> None:
            while tb is not None and tb.tb_frame.f_code.co_filename == _ME:
                tb = tb.tb_next
            shown(kind, value.with_traceback(tb), tb)

        sys.excepthook = without_us
        raise


def main(argv: list[str]) -> None:
    if len(argv) < 4 or argv[0] != "--out" or argv[2] != "--" or argv[3:] == ["-m"]:
        raise SystemExit("usage: sampler.py --out <folder> -- <script.py | -m module> <arguments>")
    args = argv[3:]
    profiler = Profiler(argv[1], f"python -m {args[1]}" if args[0] == "-m" else place(args[0], "")[0].rstrip(":"))
    profiler._guard(profiler.start)
    run_program(args)


if __name__ == "__main__":
    main(sys.argv[1:])
