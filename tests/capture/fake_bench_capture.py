"""A stand-in for ``python -m gtdebug_capture.run_capture`` for the bench tests (no torch, no model): takes the
options the bench passes, drives the real L0 Profiler with sleeps that scale with the batch and the workers, and
writes a bundle with a manifest, some "heavy" files and ``profile/``.

Batching model (as run_capture): the dataset has 8 recordings; each batch slot is one recording stream, so a wave of
``--batch`` recordings runs side by side. Only the first ``--sequences`` recordings (a number) are kept; the other
slots of a wave still go through the model (counter frames.discarded.not_kept) and no wave is run after the last
selected recording. Every recording has a TAIL of frames beyond ``--max_frames`` (FAKE_TAIL, default 3) that the loader
reads and the capture discards: a batch with no kept frame is only read (the cost of the data wait), and that time is
charged to the next kept forward. With FAKE_SHORT=1 recording 3 is short (max_frames // 2 frames, no tail), so its slot
is empty for the rest of its wave. The time of such reads is reported with the real ``prof.skip()``, so it lands in the
``skip`` stage of the next forward; FAKE_NO_SKIP_STAGE=1 does not report it (an older capture: it stays in ``data``). With batch 1 the discards are counted as frames.discarded.over_max_frames (as the one-frame path does).
Cost per forward (ms): data = 8 * batch / (1 + workers), forward = 10 + 5 * batch, sink = 2.
Test switches (environment): FAKE_FAIL_BATCH=<n> exits 3 for that batch size, FAKE_HANG_BATCH=<n> sleeps 60 s,
FAKE_PID_FILE=<path> writes the process id first (to check that a stop kills the capture).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from gtdebug_capture import perf_gate as G

RECORDINGS = 8


def ms(x: float) -> None:
    time.sleep(x / 1000.0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_frames", type=int, default=12)
    p.add_argument("--sequences", default=str(RECORDINGS))
    p.add_argument("--out", required=True)
    p.add_argument("--run_id", default="fake")
    p.add_argument("--profile", default="off")
    p.add_argument("--level", default="minimal")
    p.add_argument("--device", default="cpu")
    p.add_argument("--random_weights", action="store_true")
    a, _unknown = p.parse_known_args()
    if os.environ.get("FAKE_PID_FILE"):
        Path(os.environ["FAKE_PID_FILE"]).write_text(str(os.getpid()), encoding="utf-8")
    if os.environ.get("FAKE_FAIL_BATCH") == str(a.batch):
        print("fake capture: out of memory (injected)", file=sys.stderr)
        return 3
    if os.environ.get("FAKE_HANG_BATCH") == str(a.batch):
        time.sleep(60)
    kept_n = min(int(a.sequences) if a.sequences.isdigit() else len(a.sequences.split(",")), RECORDINGS)
    tail = int(os.environ.get("FAKE_TAIL", "3"))
    short = os.environ.get("FAKE_SHORT") == "1"
    emulate_skip = os.environ.get("FAKE_NO_SKIP_STAGE") != "1"
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "tensors.bin").write_bytes(b"x" * 4096)
    prof = G.make_profiler(a.profile, "cli", {}, run_id=a.run_id, batch=a.batch, workers=a.num_workers)
    prof.attach(out / "profile")
    prof.lap("config")
    waves = math.ceil(kept_n / a.batch)

    def kept_len(r: int) -> int:     # frames that are kept, and the frames the loader reads in all
        n = a.max_frames // 2 if short and r == 3 else a.max_frames
        return n

    def total_len(r: int) -> int:
        return kept_len(r) + (0 if short and r == 3 else tail)

    def gen():
        for w in range(waves):
            members = list(range(w * a.batch, min((w + 1) * a.batch, RECORDINGS)))
            for t in range(max(total_len(r) for r in members)):
                t0 = time.perf_counter()
                ms(8.0 * a.batch / (1 + a.num_workers))
                kept = sum(1 for r in members if r < kept_n and t < kept_len(r))
                prof.count("frames.read", len(members))
                if kept == 0:      # only discarded frames: read, not processed; the next forward's wait holds the time
                    if emulate_skip:
                        prof.skip(time.perf_counter() - t0)
                    prof.count("frames.discarded.over_max_frames" if a.batch == 1 else "frames.discarded.not_kept", a.batch)
                    continue
                prof.count("frames.discarded.not_kept", a.batch - kept)
                yield (w, t, kept)

    for idx, (_wave, _t, kept) in enumerate(prof.instrument_iter(gen())):
        prof.begin_forward(idx, kept)
        ms(1)
        prof.mark("transfer")
        ms(10 + 5 * a.batch)
        prof.mark("forward")
        ms(2)
        (out / "frames" / f"{idx:05d}.json").write_text("{}", encoding="utf-8")
        prof.mark("sink")
        prof.end_forward()
    (out / "manifest.json").write_text(json.dumps({"run_id": a.run_id, "frames": sum(kept_len(r) for r in range(kept_n))}), encoding="utf-8")
    prof.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
