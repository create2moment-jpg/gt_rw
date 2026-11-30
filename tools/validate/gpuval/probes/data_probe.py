"""S1 probe: the Loomy data path without a model (no checkpoint, no GPU needed).

For N frames of the config's predict loader (the same config build and loader as run_capture): sequence / frame,
EgoMotionData present, its timestamp, GT box count and the label tensor capacity (the 250-box cap), the frame
spacing (dt between consecutive frames of a sequence). F-94: is ``AZUREML_DATAREFERENCE_ingest_init`` set here, and
what are the camera weight-init defaults of ``MultiModalTrainingConfig`` / the composed config.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

sys.dont_write_bytecode = True


def _weight_init_fields(obj: Any, prefix: str = "", depth: int = 0, out: dict | None = None) -> dict:
    out = {} if out is None else out
    if depth > 4 or obj is None or len(out) > 40:
        return out
    import dataclasses

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            try:
                v = getattr(obj, f.name)
            except Exception:
                continue
            name = f"{prefix}{f.name}"
            if "weight_init" in f.name:
                out[name] = repr(v)[:200]
            elif dataclasses.is_dataclass(v):
                _weight_init_fields(v, name + ".", depth + 1, out)
    return out


def probe(a: argparse.Namespace) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import capture_argv, isolate  # pyrefly: ignore[missing-import]

    layout, run_dir = isolate(a.run_dir)
    from gtdebug_capture import egomotion  # pyrefly: ignore[missing-import]
    from gtdebug_capture.run_capture import build_config, iterate_batches, parse_args  # pyrefly: ignore

    cargs = parse_args(capture_argv(a, ["--max_total_frames", str(a.frames), "--out", str(run_dir)]))
    cargs.checkpoint = None
    t0 = time.monotonic()
    config, notes = build_config(cargs, run_dir, layout.reference)
    t_cfg = time.monotonic() - t0
    rows: list[dict] = []
    t1 = time.monotonic()
    for seq, idx, batch in iterate_batches(config, cargs):
        row: dict[str, Any] = {"seq": seq, "idx": idx}
        key, data = egomotion.find_ego_motion(batch)
        row["ego"] = data is not None
        if data is not None:
            v = egomotion.ego_values(data, 0)
            row["ts_ns"] = v["timestamp_ns"]
            row["ego_key"] = str(key)
        row.update(_gt_stats(batch))
        rows.append(row)
    t_iter = time.monotonic() - t1
    # frame spacing within each sequence
    dts: list[float] = []
    prev: dict[str, tuple[int, int]] = {}
    for r in rows:
        ts = r.get("ts_ns") or r.get("gt_ts_ns")
        if not ts:
            continue
        p = prev.get(r["seq"])
        if p is not None and r["idx"] == p[0] + 1:
            dts.append((int(ts) - p[1]) / 1e9)
        prev[r["seq"]] = (r["idx"], int(ts))
    f94: dict[str, Any] = {"env_AZUREML_DATAREFERENCE_ingest_init_set": bool(
        os.environ.get("AZUREML_DATAREFERENCE_ingest_init"))}  # noqa: SIM112 - the exact name read by train.py
    try:
        from xtorch_usecases.multimodal.configs.train import MultiModalTrainingConfig  # pyrefly: ignore

        f94["training_config_defaults"] = _weight_init_fields(MultiModalTrainingConfig())
    except Exception as e:
        f94["training_config_error"] = f"{type(e).__name__}: {e}"[:300]
    f94["composed_config"] = _weight_init_fields(config)
    return {"config_name": a.config_name, "notes": notes, "config_seconds": round(t_cfg, 2),
            "iterate_seconds": round(t_iter, 2), "frames": len(rows), "sequences": len({r["seq"] for r in rows}),
            "dts": dts, "rows": rows[:2000], "f94": f94}


def _gt_stats(batch: Any) -> dict:
    try:
        from xcontract.data.definitions.usage import ValueKey  # pyrefly: ignore
        from xtorch_common.datasets.alliance.factory import BOX_3D_RELEASE_TASK_ID  # pyrefly: ignore
    except Exception as e:
        return {"gt_error": f"{type(e).__name__}: {e}"[:200]}
    if BOX_3D_RELEASE_TASK_ID not in batch:
        return {"gt": None}
    g = batch[BOX_3D_RELEASE_TASK_ID][ValueKey.DATA]
    m = g.box_mask[0]
    out = {"gt": int(m.bool().sum()), "gt_capacity": int(m.shape[-1])}
    ts = getattr(g, "timestamp_ns", None)
    if ts is not None and hasattr(ts, "reshape") and ts.numel():
        out["gt_ts_ns"] = int(ts.reshape(-1)[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import add_common, guarded_main  # pyrefly: ignore[missing-import]

    add_common(ap)
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    return guarded_main(lambda: probe(a), a.json_out)


if __name__ == "__main__":
    sys.exit(main())
