"""Time and peak memory of ``scenarios`` on made-up data: N recordings of 40 frames with 50 objects, and four models. Each step runs in a process of its own, at low priority.

    python bench/bench_scenarios.py make STORE 500 4      # 1 million labels, 4 models: build, add-run, match (no GPU)
    python bench/bench_scenarios.py ask  STORE 4          # one answer: seconds and peak memory

STORE: a new folder outside the repository. Needs sensor_state on the Python path (PYTHONPATH=<module>/src).
"""

from __future__ import annotations

import ctypes
import sys
import time


def low_priority() -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal; child processes inherit it


def make(store: str, recordings: int, models: int) -> None:
    from sensor_state import app

    def step(name: str, res) -> None:
        nonlocal t0
        print(f"{name}: exit {res.exit_code}, {time.perf_counter() - t0:.0f} s {[p.text for p in res.problems][:3]}", flush=True)
        t0 = time.perf_counter()

    t0 = time.perf_counter()
    step("build", app.build(out=store, reader="synthetic", data=f"scale:{recordings}:40:50", overrides=["build.workers=3"]))
    for m in range(models):
        name = "ABCD"[m]
        step(f"add-run {name}", app.add_run(store=store, data=store, reader="synthetic", run_name=name, reader_options=[f"seed={m + 1}", f"miss_rate={0.05 * (m + 1)}", "false_per_frame=5", "sideways_rate=0.02"]))
        step(f"match {name}", app.match(store=store, run=name, workers=3))
    step("compact", app.compact(store=store))


def ask(store: str, models: int) -> None:
    from sensor_state.metrics import scenarios
    from sensor_state.runtime.resources import peak_memory_mb

    for what in ("1 model, no condition", f"{models} models, 6 bands, no condition"):
        t0 = time.perf_counter()
        one = what.startswith("1 ")
        out = scenarios.compute(store, runs=list("ABCD"[:1 if one else models]), split="none" if one else "distance", case_run=0)
        print(f"{what}: {time.perf_counter() - t0:.0f} s, peak so far {peak_memory_mb():.0f} MB; {out['scenario']}, ground {out['ground']}, false boxes {[f['per_100_frames']['value'] for f in out['false_boxes']]}", flush=True)


if __name__ == "__main__":
    low_priority()
    if sys.argv[1] == "make":
        make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        ask(sys.argv[2], int(sys.argv[3]))
