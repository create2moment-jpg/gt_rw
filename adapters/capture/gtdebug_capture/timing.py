"""Per-frame timing of a capture (W33): where does a frame's time go?

Stages (the W31 vocabulary, coarse): ``data`` = waiting for the next batch from the loader (Loomy read, decode,
worker queue, the datamodule's batch hook), ``h2d`` = transfer to the GPU, ``forward`` = the model forward,
``capture`` = hooks, conversion, cameras, points and writing the bundle. On CUDA each stage ends with a synchronise,
so GPU time is not hidden in the next stage (the sync costs well under a millisecond per frame here).

``FrameTimer`` keeps every frame's stages, prints a short rolling line now and then, a summary at the end, and writes
``_env/timing.json`` into the bundle. Pure Python (tested without torch).
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

STAGES = ("data", "h2d", "forward", "capture")
LABELS = {"data": "data wait", "h2d": "to GPU", "forward": "forward", "capture": "capture + write"}


class FrameTimer:
    def __init__(self, sync: Callable[[], None] | None = None, clock: Callable[[], float] = time.perf_counter) -> None:
        self.sync = sync or (lambda: None)
        self.clock = clock
        self.frames: list[dict[str, float]] = []
        self.cur: dict[str, float] = {}
        self.t = clock()
        self.t_start = self.t

    def start_frame(self) -> None:
        """Call when the loader returned the next batch: the time since the last mark is the data wait."""
        now = self.clock()
        self.cur = {"data": now - self.t}
        self.t = now

    def mark(self, stage: str) -> None:
        """End of ``stage`` for the current frame (synchronises the GPU first)."""
        self.sync()
        now = self.clock()
        self.cur[stage] = self.cur.get(stage, 0.0) + (now - self.t)
        self.t = now

    def end_frame(self) -> None:
        self.mark("capture")
        self.frames.append(dict(self.cur))
        self.cur = {}

    # ------------------------------------------------------------------ reporting
    def totals(self, frames: list[dict[str, float]] | None = None) -> dict[str, float]:
        fs = self.frames if frames is None else frames
        return {s: sum(f.get(s, 0.0) for f in fs) for s in STAGES}

    def dominant(self, frames: list[dict[str, float]] | None = None) -> tuple[str, float]:
        tot = self.totals(frames)
        all_s = sum(tot.values())
        if all_s <= 0:
            return "data", 0.0
        s = max(tot, key=lambda k: tot[k])
        return s, tot[s] / all_s

    def line(self, last: int = 10) -> str:
        """Rolling average over the last frames: 'timing (last 10): data wait 2.10 s · ... (data wait 81 %)'."""
        fs = self.frames[-last:]
        if not fs:
            return "timing: no frames yet"
        tot = self.totals(fs)
        n = len(fs)
        parts = " · ".join(f"{LABELS[s]} {tot[s] / n:.2f} s" for s in STAGES)
        dom, share = self.dominant(fs)
        per = sum(tot.values()) / n
        return f"timing (last {n} frames, per frame): {parts} = {per:.2f} s ({LABELS[dom]} {share:.0%})"

    def summary(self) -> dict:
        n = len(self.frames)
        tot = self.totals()
        wall = self.clock() - self.t_start
        dom, share = self.dominant()
        return {"frames": n, "wall_s": round(wall, 3), "frames_per_s": round(n / wall, 4) if wall > 0 else None,
                "per_frame_s": {s: round(tot[s] / n, 4) if n else None for s in STAGES},
                "total_s": {s: round(tot[s], 3) for s in STAGES},
                "dominant": dom, "dominant_share": round(share, 3), "hint": hint(dom, share),
                "frames_detail": [{s: round(f.get(s, 0.0), 4) for s in STAGES} for f in self.frames]}

    def summary_text(self) -> str:
        s = self.summary()
        if not s["frames"]:
            return "timing: no frames"
        per = " · ".join(f"{LABELS[k]} {v:.2f} s" for k, v in s["per_frame_s"].items() if v is not None)
        return (f"timing summary: {s['frames']} frames in {s['wall_s']:.1f} s ({s['frames_per_s']:.2f} frames/s); "
                f"per frame {per}; dominant: {LABELS[s['dominant']]} {s['dominant_share']:.0%}. {s['hint']}")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=1), encoding="utf-8")


def hint(dominant: str, share: float) -> str:
    if share < 0.5:
        return "No single stage dominates."
    return {
        "data": "The GPU waits for data: use --num_workers (e.g. 8) and/or parallel captures (--shard); "
                "for remote data a local copy helps most.",
        "h2d": "Moving the batch to the GPU dominates: check pinned memory / batch size.",
        "forward": "The model forward dominates: the GPU is the limit (batching several sequences would help).",
        "capture": "Capture and writing dominate: a lower --level, --no-images or fewer points help.",
    }.get(dominant, "")
