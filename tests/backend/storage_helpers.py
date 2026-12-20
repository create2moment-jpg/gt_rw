"""Fixture runs of the storage tests: small crafted bundles with tensors and images in a temp folder (never a real run)."""
from __future__ import annotations

import json
import os
import time

from helpers import BundleBuilder, det, gt


def make_run(runs: str, rid: str, *, checkpoint: str = "/ckpt/a.ckpt", images: bool = True, frames: int = 3, extra_source: dict | None = None,
             old: bool = True) -> str:
    b = BundleBuilder(runs, rid)
    pts = [("s0.radar.points", "f32", [64], [0.5] * 64)]
    base = [("q.slot_type", "u8", [12], [1] * 12)]
    for i in range(frames):
        b.add_frame("s1", i, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0)], tensors=base + pts)
    b.manifest_overrides = {"source": {"kind": "capture", "capture_level": "standard", "checkpoint": checkpoint, "config_name": "cfg_x",
                                       **(extra_source or {})}}
    d = b.write()
    if images:
        for i in range(frames):
            p = os.path.join(d, "images", "s1", f"{i:06d}")
            os.makedirs(p, exist_ok=True)
            with open(os.path.join(p, "cam_a.png"), "wb") as fh:
                fh.write(b"\x89PNG" + b"0" * 2000)
    with open(os.path.join(d, "events.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"event_id": "ev000001"}) + "\n")
    if old:
        backdate(d)
    return d


def backdate(path: str, seconds: float = 7200.0) -> None:
    """A finished capture: nothing in the run changed in the last two hours (a fresh manifest or frame folder means 'live')."""
    t = time.time() - seconds
    for d, dirs, files in os.walk(path, topdown=False):
        for n in files + dirs:
            os.utime(os.path.join(d, n), (t, t))
    os.utime(path, (t, t))


def tree_bytes(path: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _s, fs in os.walk(path) for f in fs)
