"""Run time profiler of one evaluator run: which stage costs the time per batch. Two halves in one file, joined by a small JSON document:

* ``profile_run.py <evaluate.py> <its options...>``, run by the model python with ``GTWB_PART_PROFILE=<file>``: runs the script as python would, and gives
  Lightning's Trainer a profiler that notes how long each of its own stages takes. The project is not changed, the predictions neither.
* ``report(doc)`` / ``headline(doc)``: the document in words, for the program that started it. They need neither torch nor Lightning.

GPU work goes on beside the program, so without waiting for it the time of the model would be charged to whoever reads its result first. The profiler
therefore waits for the GPU after moving a batch, and before and after the model. For ten batches it also does so around the blocks of the model.
After that ``stage_functions.py`` notes which functions the main thread is in. With ``GTWB_PROFILE_SECONDS`` the document is written after so many seconds of
counted batches (who started this then ends the evaluator), else at the end of the predictions.
Whatever goes wrong in here switches the profiler off; the evaluator goes on."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import runpy
import sys
import time
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves this folder out
import stage_functions as SF  # pyrefly: ignore[missing-import]

del sys.path[0]

ENV_OUT = "GTWB_PART_PROFILE"
ENV_SECONDS = "GTWB_PROFILE_SECONDS"
SHORT_S = 120  # a short look: enough batches for the functions, a small part of a night
ENV_SKIP = "GTWB_PROFILE_SKIP"  # count only after so many batches: the loader's stock from before the first one is used up by then
MAX_BATCHES = 5000  # kept one by one; the sums go on
WARMUP = 5  # batches: kernels, caches and the loader's start
BLOCKS_TO = 15  # batches WARMUP..BLOCKS_TO-1 measure the blocks of the model; the one after it settles
BLOCK_DEPTH = 2
NEXT, STEP, TO_GPU = "predict_next", "predict_step", "batch_to_device"
MODEL, METRICS = "[model]", "[metrics]"
COPY = (TO_GPU, "transfer_batch_to_device")
GPU_WAIT = (STEP, TO_GPU)  # wait for the GPU when these end

_NAMES = {NEXT: "waiting for the next batch (data loader)", TO_GPU: "moving the batch to the GPU", "transfer_batch_to_device": "moving the batch to the GPU",
          STEP: "rest of the predict step (state of the sequences)", MODEL: "model", METRICS: "the project's metrics, per batch"}


def clean(action: str) -> str:
    """The name of a stage without what a callback adds about itself in {...}: it may hold paths."""
    return re.sub(r"\{.*\}", "", action)


class Stages:
    """Self time of nested stages, per batch. A batch lasts from one request for data to the next."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter, skip: int = BLOCKS_TO) -> None:
        self.clock, self.skip = clock, max(BLOCKS_TO, skip)
        self.rows: list[tuple[float, float, float, float]] = []  # counted batches: start, whole, waiting for data, model and copy (seconds)
        self.batch = -1  # number of the batch that is running
        self.seconds: dict[str, float] = {}  # of the counted batches
        self.counted = 0
        self.whole = 0.0
        self._now: dict[str, float] = {}
        self._began = 0.0
        self._stack: list[list[Any]] = []  # [name, start, seconds of the stages inside]

    def counts(self) -> bool:
        return self.batch > self.skip

    def start(self, name: str) -> None:
        t = self.clock()
        if name.endswith(NEXT):
            if self.batch >= 0 and self.counts():
                self.counted += 1
                self.whole += t - self._began
                if len(self.rows) < MAX_BATCHES:
                    self.rows.append((self._began, t - self._began, self._sum((NEXT,)), self._sum((MODEL, *COPY))))
                for k, v in self._now.items():
                    self.seconds[k] = self.seconds.get(k, 0.0) + v
            self.batch, self._now, self._began, self._stack = self.batch + 1, {}, t, []
        self._stack.append([name, t, 0.0])

    def _sum(self, ends: tuple[str, ...]) -> float:
        return sum(v for k, v in self._now.items() if k.endswith(ends))

    def current(self) -> str:
        """The stage that is open; asked from another thread too."""
        try:
            return str(self._stack[-1][0])
        except IndexError:
            return SF.BETWEEN

    def stop(self, name: str) -> None:
        t = self.clock()
        while self._stack:
            top, began, inside = self._stack.pop()
            if top == name:
                self._now[name] = self._now.get(name, 0.0) + (t - began) - inside
                if self._stack:
                    self._stack[-1][2] += t - began
                return


class Watch:
    """What the profiler does at each stage; knows torch and the project's inference module, both looked at carefully: any of it may be missing."""

    def __init__(self, out: str, began: float, clock: Callable[[], float] = time.perf_counter) -> None:
        self.out, self.began, self.clock = out, began, clock
        self.stages = Stages(clock, int(os.environ.get(ENV_SKIP) or 0))
        self.limit_s = float(os.environ.get(ENV_SECONDS) or 0)
        self.functions: SF.Functions | None = None
        self.counted_from: float | None = None  # time.time()
        self._cpu = 0.0
        self.on = True
        self.trainer_s: float | None = None
        self.ready_s: float | None = None
        self.module: Any = None
        self.blocks: dict[str, list[float]] = {}  # name -> [seconds, calls]
        self.model_found = False
        self._block_hooks: list[Any] = []
        self._open: dict[str, list[float]] = {}
        self._written = False

    def guard(self, fn: Callable[..., None], *args: Any) -> None:
        if self.on:
            try:
                fn(*args)
            except Exception as e:
                self.on = False
                print(f"PROFILER: switched off ({type(e).__name__})", flush=True)  # the text of an error may hold paths

    def guard_functions(self, fn: Callable[[], None]) -> None:
        """Without the functions the stages are still worth having."""
        try:
            fn()
        except Exception as e:
            self.functions = None
            print(f"PROFILER: without the functions ({type(e).__name__})", flush=True)

    def _look_at_functions(self) -> None:
        self.functions = SF.Functions(self.stages.current, self.clock)
        self.functions.start()

    def wait(self) -> None:
        import torch  # pyrefly: ignore[missing-import]

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def start(self, action: str) -> None:
        name = clean(action)
        if name.endswith(NEXT):
            if self.ready_s is None:
                self.ready_s = self.clock() - self.began
                self._look_at_the_module()
            self.stages.start(name)
            if self.stages.batch == WARMUP:
                self._add_blocks()
            elif self.stages.batch == BLOCKS_TO:
                self._remove_blocks()
            if self.stages.counts() and self.counted_from is None:
                self.counted_from, self._cpu = time.time(), time.thread_time()
                self.guard_functions(self._look_at_functions)
            if self.limit_s and self.stages.whole >= self.limit_s:
                self.write()
                self._remove_blocks()
                self.on = False  # from here on nothing waits for the GPU any more
                print(f"PROFILER: done after {self.limit_s:.0f} s, the rest runs without it", flush=True)
        elif name.endswith("on_predict_epoch_end"):
            self.write()  # before the saver writes: who started this process may end it soon after that
        elif self.stages.batch >= 0:
            self.stages.start(name)

    def stop(self, action: str) -> None:
        name = clean(action)
        if self.stages.batch >= 0 and not name.endswith("on_predict_epoch_end"):
            if name.endswith(GPU_WAIT):
                self.wait()
            self.stages.stop(name)

    def _inner(self, name: str, begins: bool) -> None:
        self.wait()
        (self.stages.start if begins else self.stages.stop)(name)

    def _models(self) -> list[Any]:
        found = [getattr(b, "_model", None) for b in getattr(self.module, "_backends", None) or []]  # xtorch/inference/backend.py, TorchBackend
        return [m for m in found if hasattr(m, "register_forward_pre_hook")]

    def _look_at_the_module(self) -> None:
        for m in self._models():
            self.model_found = True
            m.register_forward_pre_hook(lambda *_a: self.guard(self._inner, MODEL, True))
            m.register_forward_hook(lambda *_a: self.guard(self._inner, MODEL, False))
        metrics = getattr(self.module, "_metrics", None)
        update = getattr(metrics, "update", None)
        if callable(update):

            @functools.wraps(update)
            def timed(*args: Any, **kwargs: Any) -> Any:
                self.guard(self._inner, METRICS, True)
                try:
                    return update(*args, **kwargs)
                finally:
                    self.guard(self._inner, METRICS, False)

            with contextlib.suppress(AttributeError, TypeError):
                setattr(metrics, "update", timed)  # noqa: B010  (an object of the project, of unknown type)

    def _add_blocks(self) -> None:
        def add(parent: Any, path: str, depth: int) -> None:
            for name, child in parent.named_children():
                here = f"{path}{name}"
                if type(child).__name__ not in ("ModuleList", "ModuleDict"):  # these are never called themselves
                    self.blocks[here] = [0.0, 0]
                    self._block_hooks.append(child.register_forward_pre_hook(lambda *_a, n=here: self.guard(self._block, n, True)))
                    self._block_hooks.append(child.register_forward_hook(lambda *_a, n=here: self.guard(self._block, n, False)))
                if depth < BLOCK_DEPTH:
                    add(child, here + ".", depth + 1)

        for m in self._models():
            add(m, "", 1)

    def _block(self, name: str, begins: bool) -> None:
        self.wait()
        t = self.clock()
        if begins:
            self._open.setdefault(name, []).append(t)
        elif self._open.get(name):
            self.blocks[name][0] += t - self._open[name].pop()
            self.blocks[name][1] += 1

    def _remove_blocks(self) -> None:
        for h in self._block_hooks:
            h.remove()
        self._block_hooks = []

    def write(self) -> None:
        if self._written:
            return
        self._written = True
        if self.functions is not None:
            self.functions.stop()
        s = self.stages
        n = max(1, s.counted)
        doc = {"schema": 1, "batches": s.batch + 1, "counted": s.counted, "batch_ms": 1000 * s.whole / n,
               "stages_ms": {k: 1000 * v / n for k, v in s.seconds.items()}, "trainer_s": self.trainer_s, "ready_s": self.ready_s, "model_found": self.model_found,
               "block_batches": BLOCKS_TO - WARMUP, "blocks_ms": {k: 1000 * v / (BLOCKS_TO - WARMUP) if c else None for k, (v, c) in self.blocks.items()}
               if s.batch >= BLOCKS_TO else {},
               "counted_from": self.counted_from, "counted_to": time.time(), "thread_s": time.thread_time() - self._cpu if self.counted_from else None,
               "rows_ms": [[round(b - s.rows[0][0], 3), *(round(1000 * x, 2) for x in rest)] for b, *rest in s.rows],
               "functions": self.functions.document() if self.functions else None}
        tmp = self.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
        os.replace(tmp, self.out)


def install(watch: Watch) -> None:
    """Give every Trainer that has no profiler ours. Lightning's PassThroughProfiler measures nothing and counts as none: the release configs set it."""
    import pytorch_lightning as pl  # pyrefly: ignore[missing-import]
    from pytorch_lightning.profilers import PassThroughProfiler, Profiler  # pyrefly: ignore[missing-import]

    class StageProfiler(Profiler):  # type: ignore[misc]
        def start(self, action_name: str) -> None:
            if watch.module is None:
                watch.module = getattr(self, "_lightning_module", None)
            watch.guard(watch.start, action_name)

        def stop(self, action_name: str) -> None:
            watch.guard(watch.stop, action_name)

    real = pl.Trainer.__init__

    @functools.wraps(real)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        own = kwargs.get("profiler")
        if own is None or type(own) is PassThroughProfiler:
            kwargs["profiler"] = StageProfiler()
        else:
            print(f"PROFILER: not possible here (the config has a profiler of its own: {own if isinstance(own, str) else type(own).__name__})", flush=True)
        real(self, *args, **kwargs)
        if watch.trainer_s is None:
            watch.trainer_s = watch.clock() - watch.began

    pl.Trainer.__init__ = init


def main() -> None:
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    sys.path[0] = os.path.dirname(script)  # as python itself does it for a script
    try:
        install(Watch(os.environ[ENV_OUT], time.perf_counter()))
        print("PROFILER: on for this run", flush=True)
    except Exception as e:
        print(f"PROFILER: not possible here ({type(e).__name__}); the evaluator runs as always", flush=True)
    runpy.run_path(script, run_name="__main__")


# ------------------------------------------------------------------------------------------------ in words
def stage_name(name: str) -> str:
    """What a stage is, in words."""
    for end, text in _NAMES.items():
        if name.endswith(end):
            return text
    m = re.match(r"\[Callback\](\w+)\.(\w+)", name)
    if m:
        what = "decoding and collecting the boxes" if "PredictionAndGroundtruthSaver" in m[1] and m[2] == "on_predict_batch_end" else m[2]
        return f"{m[1]}: {what}"
    return name


def shares(doc: dict[str, Any]) -> list[tuple[str, float, float]]:
    """(stage, ms per batch, share in per cent), the largest first; what no stage explains is a row of its own."""
    whole = float(doc.get("batch_ms") or 0)
    if not doc.get("counted") or whole <= 0:
        return []
    rows: dict[str, float] = {}
    for k, v in doc["stages_ms"].items():
        rows[stage_name(k)] = rows.get(stage_name(k), 0.0) + float(v)
    rows["between the stages"] = max(0.0, whole - sum(rows.values()))
    return sorted(((k, v, 100 * v / whole) for k, v in rows.items()), key=lambda r: -r[1])


def headline(doc: dict[str, Any]) -> str:
    """The largest cost in one sentence."""
    rows = shares(doc)
    if not rows:
        return f"too few batches to say something ({doc.get('batches', 0)}; it counts from batch {BLOCKS_TO + 2} on)"
    name, ms, pct = rows[0]
    return f"most time per batch: {name}, {pct:.0f} % ({ms:.0f} of {doc['batch_ms']:.0f} ms)"


def report(doc: dict[str, Any], what: str) -> str:
    """The report as plain text."""
    rows = shares(doc)
    out = [f"RUN TIME PROFILE of {what}", "", headline(doc)[0].upper() + headline(doc)[1:] + ".", ""]
    if rows:
        out += [f"TIME PER BATCH  (mean of {doc['counted']} batches, after a warm-up)", f"  {'ms':>9} {'share':>7}  stage"]
        out += [f"  {ms:9.1f} {pct:6.1f}%  {name}" for name, ms, pct in rows if pct >= 0.05]
        out += [f"  {doc['batch_ms']:9.1f} {100:6.1f}%  one batch", ""]
    blocks = {k: v for k, v in (doc.get("blocks_ms") or {}).items() if v is not None}
    unseen = sorted(k for k, v in (doc.get("blocks_ms") or {}).items() if v is None)
    if blocks:
        out += [f"BLOCKS OF THE MODEL  (mean of {doc['block_batches']} other batches; 'a.b' is a part of 'a', so do not add them up)", f"  {'ms':>9}  block"]
        out += [f"  {v:9.1f}  {k}" for k, v in sorted(blocks.items(), key=lambda r: -r[1])[:25]]
        out += ["  They are measured one by one, each with a wait for the GPU: compare them with each other, not with the table above.", ""]
    if unseen:
        out += [f"Not measured, because they were not called one by one (compiled, or not used at all): {', '.join(unseen[:20])}{' ...' if len(unseen) > 20 else ''}", ""]
    if not doc.get("model_found"):
        out += ["The model was not found in this version of the project: its time is part of 'rest of the predict step'.", ""]
    if doc.get("trainer_s") is not None and doc.get("ready_s") is not None:
        out += ["START-UP", f"  {doc['trainer_s']:9.1f} s  imports, config, building the model",
                f"  {doc['ready_s'] - doc['trainer_s']:9.1f} s  weights, list of the data, until the first batch is ready", ""]
    return "\n".join([*out, "WHAT THIS DOES NOT SHOW",
                      "  What the loader workers do inside (reading, decoding images): only how long the evaluator waits for them.",
                      "  Writing the predictions: it comes after the last batch.",
                      "  The profiler waits for the GPU at each stage, so this run was a little slower than one without it.", ""])


if __name__ == "__main__":
    main()
