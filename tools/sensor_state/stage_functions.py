"""Which functions the main thread of an evaluator is in, per stage of a batch (``profile_run.py`` knows the stage). Standard library only.

A thread of its own looks about 50 times a second at the stack of the main thread and adds the time since its last look to what it sees. It keeps sums, never the
looks. The stack is cut to what helps: from the loop of Lightning inwards, only functions of the project and of this workspace, and the library call they are in.
What it cannot see: while C code keeps the interpreter to itself, no other thread runs. The next look then comes late; of that time only two intervals go to
what is seen, the rest is ``NOT_SEEN``. The exact time of a stage comes from the stages themselves, ``tree`` scales the functions to it.
Start it only after the loader processes were forked: a forked child must not inherit a running thread."""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

INTERVAL_S = 0.02
MAX_NODES, MAX_DEPTH, MAX_FRAMES = 3000, 14, 300
LOOP = re.compile(r"^(pytorch_lightning|lightning/pytorch)/loops/")
PROJECT = re.compile(r"^(xtorch|xusecases|xcontract|loomy|evil)[\w]*/")  # packages of the project, also when they are installed
OWN_CODE, NOT_SEEN, OTHER, GPU_WAIT = "~(its own code)", "~(not seen: C code kept the interpreter)", "~(other functions)", "~waiting for the GPU"  # ~: no function of ours
BETWEEN = "between the stages"
_PROFILER = ("profile_run.py", "stage_functions.py")


def _sampler_watch() -> Any:
    """tools/profiling/sampler_watch.py, by its place: that folder is not on the path of the model python."""
    name = "gtwb_sampler_watch"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent.parent / "profiling" / "sampler_watch.py")
        assert spec is not None and spec.loader is not None
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


class Node:
    __slots__ = ("children", "seconds")

    def __init__(self) -> None:
        self.seconds = 0.0  # that ended here
        self.children: dict[str, Node] = {}

    def total(self) -> float:
        return self.seconds + sum(c.total() for c in self.children.values())


class Functions:
    """``start`` / ``stop`` from the main thread; ``stage()`` names the stage it is in."""

    def __init__(self, stage: Callable[[], str], clock: Callable[[], float] = time.perf_counter) -> None:
        self.stage, self.clock = stage, clock
        self.watch = _sampler_watch()
        self.main_id = threading.get_ident()
        self.root = Node()
        self.nodes = self.looks = 0
        self.seconds = self.late = 0.0
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="evaluator-functions", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def _run(self) -> None:
        try:
            last, before = self.clock(), self.stage()
            while not self._stop.wait(INTERVAL_S):
                stage, frame = self.stage(), sys._current_frames().get(self.main_id)
                now = self.clock()
                if frame is not None:
                    path = self.path(frame)
                    del frame  # else the objects of the program live until the next look
                    passed = now - last
                    self.add(before, (NOT_SEEN,), late := max(0.0, passed - 2 * INTERVAL_S))
                    self.add(stage, path, passed - late)
                    self.late, self.seconds, self.looks = self.late + late, self.seconds + passed, self.looks + 1
                last, before = now, stage
        except Exception as e:  # its text may hold a path
            self.error = type(e).__name__

    def path(self, frame: Any) -> tuple[str, ...]:
        """From the outermost to the innermost function that helps."""
        call = self.watch.called(frame.f_code, frame.f_lasti)
        names: list[tuple[str, bool]] = []  # innermost first
        f, gpu = frame, False
        for _ in range(MAX_FRAMES):
            if f is None:
                break
            code = f.f_code
            if os.path.basename(code.co_filename) in _PROFILER:
                gpu = gpu or code.co_name == "wait"  # the profiler waits for the GPU here, so the GPU is at work
            else:
                name, own = self.watch.place(code.co_filename, getattr(code, "co_qualname", code.co_name))
                if LOOP.match(name):
                    break
                names.append((name, bool(own or PROJECT.match(name))))
            f = f.f_back
        first = next((i for i, (_n, own) in enumerate(names) if own), len(names))
        path = [n for n, own in reversed(names[first:]) if own]
        path = [n for i, n in enumerate(path) if i == 0 or n != path[i - 1]][:MAX_DEPTH]
        if gpu:
            return (*path, GPU_WAIT)
        if first:  # in a library: what we called, and where in it
            path.append("~" + names[first - 1][0])
            if first > 1 or call:
                path.append("~" + (call or names[0][0]))
        elif call:
            path.append("~" + call)
        return tuple(path) or (OWN_CODE,)

    def add(self, stage: str, path: tuple[str, ...], seconds: float) -> None:
        if seconds <= 0:
            return
        node = self.root
        for name in (stage, *path):
            if name not in node.children:
                if self.nodes >= MAX_NODES:
                    name = OTHER
                if name not in node.children:
                    node.children[name] = Node()
                    self.nodes += 1
            node = node.children[name]
            if name == OTHER:
                break
        node.seconds += seconds

    def document(self) -> dict[str, Any]:
        """``stages``: per stage the tree of its functions in seconds, as ``[name, seconds that ended here, children]``;
        a name with ~ in front is a call into a library or a remark, not a function of the project or of ours."""
        def pack(name: str, n: Node) -> list[Any]:
            return [name, round(n.seconds, 4), [pack(k, c) for k, c in sorted(n.children.items(), key=lambda x: -x[1].total())]]

        return {"looks": self.looks, "seconds": round(self.seconds, 2), "late_share": round(self.late / self.seconds, 4) if self.seconds else None,
                "error": self.error, "stages": [pack(k, c) for k, c in self.root.children.items()]}
