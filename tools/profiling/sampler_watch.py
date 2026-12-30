"""The looking part of the run time profiler (sampler.py): what every thread does at this moment, in the program and in its worker processes.

Worker processes: ``measure_workers(folder)`` puts a few words in front of what a process started by multiprocessing with ``spawn`` runs, so that it
looks at itself too (and at the workers it starts). It leaves its sums in the folder: ``<name>.live`` every 10 seconds, ``<name>.done`` at its end.
``Workers`` in the program adds them up and removes what has ended. Not covered: workers made with fork (a thread started in a forked child may
meet locks that nobody will ever open) and programs started with subprocess. Standard library only."""
from __future__ import annotations

import atexit
import contextlib
import dis
import functools
import itertools
import json
import linecache
import os
import re
import shutil
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

INTERVAL_S = 0.02
WORKER_S = 10.0     # a worker leaves its sums so often (the first ones sooner: 1, 2, 4, 8 s)
GONE_S = 60.0       # a worker that left nothing for so long was killed
MAX_FILES = 500     # more in the folder means that nobody collects them: further workers are not measured
MAX_KEYS = 5000     # different (function, call) pairs that are kept apart; the rest is one row
WORKER_KEYS = 500   # the same for the file of one worker
MAX_DEPTH = 300     # frames looked at to find a function of ours
NONE_OF_OURS = "(no function of ours)"
Key = tuple[str, str, str, str]    # function of ours, innermost function, C function it called, what it waits for ("" = it works)

_US = os.path.join("tools", "profiling") + os.sep
_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_STDLIB = os.path.dirname(os.path.abspath(os.__file__))
_MODEL = os.environ.get("GTDEBUG_REFERENCE_PATH") or os.environ.get("NIGHT_REFERENCE") or ""
_ROOTS = [(os.path.normcase(p).rstrip("\\/") + os.sep, prefix) for d, prefix in ((_WS, ""), (_MODEL, "model project/")) if d
          for p in dict.fromkeys((os.path.abspath(d), os.path.realpath(d)))]

# a thread whose innermost Python code is one of these files does nothing but wait
_WAIT_FILES = re.compile(r"(threading|queue|selectors|subprocess|multiprocessing/(connection|popen_\w+|synchronize)|concurrent/futures/(thread|_base))\.py:")
_WAIT_CALLS = {"sleep", "acquire", "wait", "select", "poll", "recv", "recv_bytes", "recv_into", "accept", "waitpid", "WaitForSingleObject",
               "WaitForMultipleObjects"}
_WHY = ((r"\bsleep$", "a pause (sleep)"), (r"^multiprocessing/", "another process"),
        (r"subprocess\.py|waitpid|\bstdout\b|\bstderr\b", "a child process"), (r"\bqueue\.py", "a queue"),
        (r"threading\.py|concurrent/|\bacquire$|^with ", "a worker, another thread or a lock"), (r"", "input from the network or a pipe"))


@functools.lru_cache(20000)
def place(filename: str, function: str) -> tuple[str, bool]:
    """("file:function", is it our own code), with the file relative to its project or library: never a folder of this computer."""
    function = "(top level)" if function == "<module>" else function
    if filename.startswith("<"):
        return f"{filename if re.fullmatch(r'<[\w. ]{1,60}>', filename) else '<code>'}:{function}", False
    full = os.path.abspath(filename)
    library = re.split(r"[\\/](?:site|dist)-packages[\\/]", full)
    if len(library) > 1:
        return f"{library[-1].replace(os.sep, '/')}:{function}", False
    norm = os.path.normcase(full)
    if norm.startswith(os.path.normcase(_STDLIB) + os.sep):
        return f"{full[len(_STDLIB) + 1:].replace(os.sep, '/')}:{function}", False
    for root, prefix in _ROOTS:
        if norm.startswith(root):
            return f"{prefix}{full[len(root):].replace(os.sep, '/')}:{function}", not full[len(root):].startswith(_US)
    return f"{os.path.basename(full)}:{function}", False


@functools.lru_cache(20000)
def called(code: types.CodeType, at: int) -> str:
    """The name of the C function that the instruction ``at`` calls, "" for none. Such a function has no frame of its own, so its name is read from
    the source line: ``os.read``, ``with lock`` (waits to enter), ``next(proc.stdout)`` (a loop over it). Never the arguments."""
    op = dis.opname[code.co_code[at]] if at >= 0 else ""
    if not op.startswith(("CALL", "BEFORE_WITH", "FOR_ITER")) or not hasattr(code, "co_positions"):
        return ""
    first, last, start, end = next(itertools.islice(code.co_positions(), at // 2, None))
    if first is None or last is None or start is None or end is None:
        return ""
    if last > first and not op.startswith("CALL"):   # Python 3.12 gives the whole for / with statement: only its first line
        last, end = first, None
    if last - first > 50:
        return ""
    lines = [linecache.getline(code.co_filename, n).encode() for n in range(first, last + 1)]
    lines[-1] = lines[-1][:end]
    lines[0] = lines[0][start:]
    text = re.sub(r"'[^'\n]*'|\"[^\"\n]*\"", "''", b"".join(lines).decode(errors="replace")).strip()
    if head := re.match(r"(?:for\s.+?\sin|with)\s+(.+?)(?:\s+as\s.+?)?:(?:\s|$)", text):
        text = head[1]
    if re.fullmatch(r"[\w.]+", text):
        return f"next({text})" if op.startswith("FOR_ITER") else f"with {text}"
    depth = 0
    for i in range(len(text) - 1, -1, -1) if text.endswith(")") else ():   # the bracket that opens the arguments
        depth += (text[i] == ")") - (text[i] == "(")
        if depth <= 0:
            name = re.search(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*\s*$", text[:i])
            return ".".join(name.group().strip().split(".")[-2:]) if name else ""
    return ""


def look(frame: types.FrameType) -> Key:
    """What one thread does at this moment."""
    call = called(frame.f_code, frame.f_lasti)
    inner = place(frame.f_code.co_filename, frame.f_code.co_qualname)[0]
    ours, libraries = NONE_OF_OURS, []
    f: types.FrameType | None = frame
    for _ in range(MAX_DEPTH):
        if f is None:
            break
        entry, own = place(f.f_code.co_filename, f.f_code.co_qualname)
        if own:
            ours = entry
            break
        libraries.append(entry)
        f = f.f_back
    pipe = re.search(r"\b(stdout|stderr)\b", call) and "sys." not in call
    waits = (_WAIT_FILES.match(inner) and not call.endswith(("loads", "dumps"))) or call.split(".")[-1] in _WAIT_CALLS or call.startswith("with ") or pipe
    if not waits:
        return ours, inner, call, ""
    why = next(words for pattern, words in _WHY if re.search(pattern, call) or any(re.search(pattern, x) for x in libraries))
    return (ours, libraries[-1], "", why) if libraries else (ours, inner, call, why)   # the library function we called says more than its inside


def add(sums: dict[Key, float], key: Key, seconds: float) -> None:
    if key not in sums and len(sums) >= MAX_KEYS:
        key = ("(other functions)", "(other functions)", "", key[3])
    sums[key] = sums.get(key, 0.0) + seconds


class Watcher:
    """Looks at all threads of this process from a thread of its own. ``save`` is called ``save_s`` seconds after the start and then again and again,
    ``finish`` at the end of the process. An error switches it off and goes to ``failed``; the process goes on."""

    save_s = 60.0

    def __init__(self) -> None:
        self.main: dict[Key, float] = {}
        self.others: dict[Key, float] = {}
        self.samples = self.most_threads = 0
        self.pid, self.main_id = os.getpid(), threading.get_ident()
        self.mine: set[int] = set()
        self.off, self.stop = False, threading.Event()
        self.t0, self.cpu0 = time.perf_counter(), time.process_time()
        self.last = self.t0
        self.seen: Key | None = None   # what the main thread did at the last look
        self.thread = threading.Thread(target=self._guard, args=(self._look,), name="run-time-profiler", daemon=True)
        atexit.register(self.finish)   # made before the program runs, so called last: after the program's own exit functions

    def save(self, done: bool) -> None:
        raise NotImplementedError

    def failed(self, e: Exception) -> None:
        """Nothing is said in a worker."""

    def finish(self) -> None:
        if self.off or self.thread.ident is None or os.getpid() != self.pid:   # never started, or a forked child
            return
        end = time.perf_counter()   # what follows is the profiler's own time
        self.stop.set()
        self.thread.join(5)
        if not self.off:
            if self.seen is not None:   # the first look is slow (it reads source files): in a short process much time lies behind the last one
                add(self.main, self.seen, max(0.0, end - self.last))
            self._guard(lambda: self.save(True))

    def _guard(self, step: Any) -> None:
        try:
            step()
        except Exception as e:
            self.off = True
            self.stop.set()
            self.failed(e)

    def _look(self) -> None:
        self.mine.add(threading.get_ident())
        self.last, save = time.perf_counter(), self.t0 + self.save_s   # not from t0: getting ready is not the program's time
        while not self.stop.wait(INTERVAL_S):
            now = time.perf_counter()
            frame, count = None, 0
            for ident, frame in sys._current_frames().items():
                if ident not in self.mine:
                    count += ident != self.main_id
                    key = look(frame)
                    add(self.main if ident == self.main_id else self.others, key, now - self.last)
                    if ident == self.main_id:
                        self.seen = key
            del frame   # else the objects of the program live until the next look
            self.last, self.samples, self.most_threads = now, self.samples + 1, max(self.most_threads, count)
            if now >= save:
                with contextlib.suppress(OSError):   # disk full, file open elsewhere: the next time tries again
                    self.save(False)
                save = now + self.save_s


def replace_file(path: Path, text: str) -> None:
    part = path.with_name(path.name + ".tmp")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


# ---------------------------------------------------------------- worker processes
_START = "from multiprocessing.spawn import spawn_main; spawn_main("
_FIRST = """try:
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("sampler_watch", {me!r})
    sys.modules["sampler_watch"] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Worker({folder!r}).start()
except Exception:
    pass
"""


def measure_workers(folder: str, wanted: Any = lambda: True) -> None:
    """From now on processes that multiprocessing spawns here measure themselves into ``folder``, as long as ``wanted()``."""
    from multiprocessing import spawn

    plain = spawn.get_command_line

    def with_profiler(**kwds: Any) -> list[str]:
        cmd = plain(**kwds)
        if wanted() and len(cmd) > 3 and cmd[-3] == "-c" and cmd[-2].startswith(_START):   # any other form is left alone
            first = _FIRST.format(me=os.path.abspath(__file__), folder=folder)
            cmd[-2] = f"exec(bytes.fromhex('{first.encode().hex()}'), {{}}); {cmd[-2]}"   # hex: Windows gets this line without any escaping
        return cmd

    spawn.get_command_line = with_profiler


class Worker(Watcher):
    """One worker process. Its file holds what was not collected yet: a missing file means that the program has taken the sums in it."""

    save_s = 0.5

    def __init__(self, folder: str) -> None:
        super().__init__()
        self.folder = Path(folder)
        self.live = self.folder / f"{self.pid}_{time.time_ns()}.live"
        self.left: dict[str, Any] | None = None
        self.taken: dict[Key, float] = {}
        self.taken_wall = self.taken_cpu = 0.0

    def start(self) -> None:
        if len(os.listdir(self.folder)) < MAX_FILES:
            measure_workers(str(self.folder))
            self.save(False)   # now, so that a worker that dies at once is counted; the next ones after 1, 2, 4, 8, 10 s
            self.thread.start()
        else:
            self.off = True

    def save(self, done: bool) -> None:
        self.save_s = min(2 * self.save_s, WORKER_S)
        if self.left and not self.live.exists():
            self.taken_wall, self.taken_cpu = self.taken_wall + self.left["wall_s"], self.taken_cpu + self.left["cpu_s"]
            for key, s in self.left["main"]:
                add(self.taken, key, s)
        rest = sorted(((k, s - self.taken.get(k, 0.0)) for k, s in self.main.items()), key=lambda x: -x[1])
        doc = {"new": not self.taken_wall, "wall_s": time.perf_counter() - self.t0 - self.taken_wall,
               "cpu_s": time.process_time() - self.cpu0 - self.taken_cpu, "main": rest[:WORKER_KEYS]}
        for i in range(5):   # on Windows a file that is being read cannot be replaced
            try:
                replace_file(self.live, json.dumps(doc))
                self.left = doc
                if done:
                    os.replace(self.live, self.live.with_suffix(".done"))
                return
            except OSError:   # or the program has ended and its folder is gone
                if i == 4 or not self.folder.is_dir():
                    return
                time.sleep(0.05)


class Workers:
    """The sums of all worker processes, for the program that started them."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.ended = self._nothing()
        shutil.rmtree(folder, ignore_errors=True)   # of an earlier run
        folder.mkdir(parents=True)

    @staticmethod
    def _nothing() -> dict[str, Any]:
        return {"processes": 0, "wall_s": 0.0, "cpu_s": 0.0, "main": {}}

    @staticmethod
    def _add(total: dict[str, Any], doc: dict[str, Any]) -> None:
        total["processes"] += bool(doc["new"])
        for name in ("wall_s", "cpu_s"):
            total[name] += doc[name]
        for key, s in doc["main"].items() if isinstance(doc["main"], dict) else doc["main"]:
            add(total["main"], tuple(key), s)

    def collect(self) -> None:
        """Take the files of workers that have ended or were killed, so that the folder stays small when a pool replaces its workers."""
        for path in self.folder.iterdir():
            with contextlib.suppress(OSError, ValueError, KeyError):
                if path.suffix == ".done" or (path.suffix == ".live" and time.time() - path.stat().st_mtime > GONE_S):
                    mine = path.with_suffix(".taken")   # first out of the worker's hands, then read
                    os.replace(path, mine)
                    try:
                        self._add(self.ended, json.loads(mine.read_text(encoding="utf-8")))
                    finally:
                        mine.unlink()

    def total(self) -> dict[str, Any]:
        """All workers so far: those that have ended and those at work."""
        self.collect()
        total = {**self.ended, "main": dict(self.ended["main"])}
        for path in self.folder.glob("*.live"):
            with contextlib.suppress(OSError, ValueError, KeyError):
                self._add(total, json.loads(path.read_text(encoding="utf-8")))
        return total

    def remove(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
