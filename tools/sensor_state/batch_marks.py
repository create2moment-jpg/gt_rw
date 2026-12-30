"""Notes when an evaluator asks for each batch, for the tuning (``tune.py``): ``batch_marks.py <evaluate.py> <its options...>``, run by the model python
with ``GTWB_BATCH_MARKS=<file>``. One line per request, the time in seconds. The script runs as python itself would run it.

Line k (from 0) is the request for batch k, so batch k was worked on before line k + 1. Unlike the run time profiler (``profile_run.py``, whose way
into the Trainer is used here) it never waits for the GPU, so the speed stays that of a normal run. An error in here switches it off; the evaluator goes on."""

from __future__ import annotations

import os
import runpy
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_run as PR  # pyrefly: ignore[missing-import]

ENV_OUT = "GTWB_BATCH_MARKS"


class Marks(PR.Watch):
    """A profiler that only looks at the requests for data."""

    def start(self, action: str) -> None:
        if PR.clean(action).endswith(PR.NEXT):
            with open(self.out, "a", encoding="ascii") as fh:
                fh.write(f"{time.time():.4f}\n")

    def stop(self, action: str) -> None:
        pass


def main() -> None:
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    try:
        PR.install(Marks(os.environ[ENV_OUT], time.perf_counter()))
    except Exception as e:
        print(f"PROFILER: not possible here ({type(e).__name__}); the evaluator runs as always", flush=True)
    sys.path[0] = os.path.dirname(script)  # as python itself does it for a script
    if (here := os.path.dirname(os.path.abspath(__file__))) in sys.path[1:]:
        sys.path.remove(here)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
