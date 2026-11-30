"""Prototype: the pure-Python per-point loops of the studies vs a numpy version (stand-in for numba, which is not
installed here). Not wired into the product; the product functions are only called (read-only) as the baseline.

Baselines (product code, unchanged):
  * ``studies.s_sensors._fp_box_counts``  - lidar points per box, a Python loop over every point for every box
  * ``studies.context._sensor_frame_partial`` - per-field min / max / sum / non-finite of a point tensor
  * ``store.TensorArray`` decode (``array.array.frombytes``) vs ``numpy.frombuffer``

    python -I -B tools/bench/proto_hot_loops.py <run_dir> [--frames 3] [--ws <workspace>]

Prints JSON: per frame the baseline and numpy times, and whether the counts are identical.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def counts_numpy(xy: np.ndarray, boxes: list) -> list[int]:
    """Same rule as _fp_box_counts: |dx|, |dy| < 6 prefilter, BEV box grown by 0.4 m, inclusive edges."""
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    out = []
    for bx, by, bl, bw, byaw in boxes:
        dx, dy = x - bx, y - by
        m = (np.abs(dx) < 6) & (np.abs(dy) < 6)
        dx, dy = dx[m], dy[m]
        c, s = math.cos(byaw), math.sin(byaw)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        out.append(int(np.count_nonzero((np.abs(lx) <= (bl + 0.4) / 2.0) & (np.abs(ly) <= (bw + 0.4) / 2.0))))
    return out


def field_stats_numpy(a: np.ndarray) -> list[dict]:
    fin = np.isfinite(a)
    out = []
    for k in range(a.shape[1]):
        col = a[:, k][fin[:, k]]
        out.append({"n": int(col.size), "nonfinite": int(a.shape[0] - col.size),
                    "min": float(col.min()) if col.size else None, "max": float(col.max()) if col.size else None,
                    "sum": float(col.sum(dtype=np.float64))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--ws", default=os.path.dirname(os.path.dirname(HERE)))
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.ws, "backend"))
    os.environ.setdefault("GTWB_DERIVED_PERSIST", "0")
    from gtdebug_backend.hypotheses import Params  # pyrefly: ignore
    from gtdebug_backend.store import Run  # pyrefly: ignore
    from gtdebug_backend.studies.context import _sensor_frame_partial  # pyrefly: ignore
    from gtdebug_backend.studies.s_sensors import _fp_box_counts  # pyrefly: ignore

    run = Run(os.path.abspath(a.run_dir), os.path.basename(os.path.normpath(a.run_dir)))
    rows = []
    done = 0
    for seq, frames in run.seq_frames.items():
        for i in frames:
            if done >= a.frames:
                break
            done += 1
            fr = run.frame(seq, i)
            boxes = [(d["center"][0], d["center"][1], d["size"][0], d["size"][1], d["yaw"])
                     for d in (fr.get("detections") or []) if (d.get("score") or 0) >= 0.3][:40]
            idx = run.idx(seq, i)
            meta = idx["tensors"].get("s0.lidar.points")
            if meta is None:
                continue
            # decode: product TensorArray (array.array) vs numpy view of the same bytes
            t0 = time.perf_counter()
            t = run.tensor(seq, i, "s0.lidar.points")
            dec_ms = (time.perf_counter() - t0) * 1000
            assert t is not None
            K, F = t.shape
            t0 = time.perf_counter()
            tb = run.tensor_bytes(seq, i, "s0.lidar.points")
            assert tb is not None
            arr = np.frombuffer(tb[1], dtype="<f4", count=K * F).reshape(K, F)
            np_dec_ms = (time.perf_counter() - t0) * 1000
            # point-in-box counts
            t0 = time.perf_counter()
            base = _fp_box_counts(run, "s0.lidar.points", 0, 1, [(seq, i, boxes)])[0]
            base_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            fast = counts_numpy(arr[:, :2], boxes)
            fast_ms = (time.perf_counter() - t0) * 1000
            # per-field stats
            sm = {"tensor": "s0.lidar.points", "fields": ["x", "y", "z", "intensity", "delta_t", "point_time_offset"],
                  "sensor": "lidar"}
            t0 = time.perf_counter()
            try:
                _sensor_frame_partial(run, Params(), sm, seq, i)
                part_ms: float | None = (time.perf_counter() - t0) * 1000
            except Exception:
                part_ms = None
            t0 = time.perf_counter()
            field_stats_numpy(arr)
            np_stats_ms = (time.perf_counter() - t0) * 1000
            rows.append({"seq": seq, "index": i, "points": K, "boxes": len(boxes),
                         "decode_tensorarray_ms": round(dec_ms, 1), "decode_numpy_ms": round(np_dec_ms, 3),
                         "box_counts_python_ms": round(base_ms, 1), "box_counts_numpy_ms": round(fast_ms, 2),
                         "box_counts_identical": base == fast, "speedup_box_counts": round(base_ms / max(fast_ms, 1e-3), 1),
                         "field_stats_python_ms": round(part_ms, 1) if part_ms is not None else None,
                         "field_stats_numpy_ms": round(np_stats_ms, 2)})
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    print(json.dumps({"run": run.key, "frames": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
