"""Cost model of one probe (pure stdlib): bytes from the schema shapes, seconds from per-frame timings.

Bytes are exact up to the frame-JSON estimate (tensor shapes are fixed by schemas/README.md). Seconds use per-frame
timings that are *assumptions* until measured on the GPU machine: every probe writes its measured ``seconds``,
``seconds_load / _forward / _write`` and ``bytes`` into the index, and :func:`calibrate` turns those measurements
back into per-frame timings for the next estimate.

    py -3.13 -I -B -m gtdebug_capture.probe.cost            # GT example (adapters/capture on sys.path)
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

# assumed per-frame timings (s) on one A100-class GPU for the GT model (5 cameras + lidar, batch 1, bf16)
DEFAULT_TIMINGS = {"forward": 0.15, "capture": 0.03, "write_standard": 0.05, "explain_extra": 0.5, "load": 0.3}


@dataclass
class ModelDims:
    num_slots: int = 1152          # GT: 896 learned + 256 memory
    num_layers: int = 4
    num_classes: int = 10
    num_maps: int = 7              # feature maps (cameras + lidar)
    num_cameras: int = 5
    detections: int = 256          # decoded top-K per frame
    gt: int = 60
    attn_topk: int = 8


def tensor_bytes_per_frame(d: ModelDims, level: str = "standard") -> int:
    N, L, M, C = d.num_slots, d.num_layers, d.num_maps, d.num_cameras
    b = 21 * N + 33 * L * N  # slot_type u8, track_id/num_misses i32, ref_point 3f32; score/cls/center/size/yaw per layer
    if level in ("detailed", "full"):
        b += L * N * (12 + 9 * C + 4 * M + 8 * d.attn_topk)  # sample_point, cam_uv+cam_valid, sensor_norm, attn top-K
    return b


def explain_bytes_per_frame(d: ModelDims, flags: tuple[str, ...] = ("logits", "topk", "contrib")) -> int:
    N, L, M, K = d.num_slots, d.num_layers, d.num_maps, d.num_classes
    b = 0
    if "logits" in flags:
        b += 2 * L * N * K + 2 * L * N          # q.layer.logits f16, quality f16
    if "topk" in flags:
        b += 16 * N                             # funnel ranks / keep flags / memory selection
    if "contrib" in flags:
        b += L * N * (15 * M + 12)              # contrib, contrib_norm (f32), sample_oob (u8), feat stats (3 f16), deltas
    if "matching" in flags:
        b += 4 * L * N + 4 * L * N * 8 * 6      # m.assign + sparse per-term costs (R=8 nearest GTs, ~6 terms)
    if "dn" in flags:
        b += 4 * L * 200 * (K + 8)              # ~200 DN queries x layers
    return b


def json_bytes_per_frame(d: ModelDims) -> int:
    return 1024 + 330 * d.detections + 280 * d.gt + 600 * d.num_cameras


@dataclass
class ProbeCost:
    frames: int
    warmup_frames: int
    explain_frames: int
    bytes: int
    seconds_cached: float
    seconds_uncached: float


def estimate(d: ModelDims, *, probe_frames: int = 40, warmup_frames: int = 40, explain_frames: int = 5,
             level: str = "standard", flags: tuple[str, ...] = ("logits", "topk", "contrib"),
             timings: dict | None = None) -> ProbeCost:
    t = dict(DEFAULT_TIMINGS, **(timings or {}))
    per = tensor_bytes_per_frame(d, level) + json_bytes_per_frame(d)
    nbytes = probe_frames * per + explain_frames * explain_bytes_per_frame(d, flags) + 8192  # + manifest
    fwd = (probe_frames + warmup_frames) * t["forward"]
    work = probe_frames * (t["capture"] + t["write_standard"]) + explain_frames * t["explain_extra"]
    load = (probe_frames + warmup_frames) * t["load"]
    return ProbeCost(probe_frames, warmup_frames, explain_frames, int(nbytes), round(fwd + work, 2),
                     round(fwd + work + load, 2))


def overhead_fraction(probe_seconds: float, every_n_steps: int, seconds_per_step: float) -> float:
    """Share of wall time spent probing (all ranks wait for rank 0 during the probe)."""
    between = every_n_steps * seconds_per_step
    return probe_seconds / (between + probe_seconds) if between + probe_seconds > 0 else 0.0


def calibrate(entries: list[dict]) -> dict:
    """Per-frame timings from measured index entries (``seconds_forward / forwards``, ...)."""
    ok = [e for e in entries if e.get("status") == "ok" and e.get("forwards")]
    if not ok:
        return {}
    fw = sum(e["seconds_forward"] for e in ok) / sum(e["forwards"] for e in ok)
    wr = sum(e["seconds_write"] for e in ok) / max(1, sum(e.get("frames", 0) for e in ok))
    by = sum(e["bytes"] for e in ok) / max(1, sum(e.get("frames", 0) for e in ok))
    return {"forward": round(fw, 4), "write_standard": round(wr, 4), "bytes_per_frame": int(by), "probes": len(ok)}


def main() -> int:
    d = ModelDims()
    c = estimate(d)
    out = {"dims": asdict(d), "standard_tensor_bytes_per_frame": tensor_bytes_per_frame(d),
           "json_bytes_per_frame": json_bytes_per_frame(d), "explain_bytes_per_frame": explain_bytes_per_frame(d),
           "probe": asdict(c), "assumed_timings_s": DEFAULT_TIMINGS,
           "overhead_every_2000_steps_at_1.2s_per_step": round(overhead_fraction(c.seconds_cached, 2000, 1.2), 4)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
