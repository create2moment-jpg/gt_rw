"""Sensor player, FP analysis: per-frame evidence of one detection track, and the frames of a sequence with FPs
(det3d group, reads the sensors group: P1.8).

Two read-only questions asked by the Player's FP panel (``ext/player.py`` routes ``track`` and ``fp``); both are
classified "aggregate" by the guard (guard/http.py) because they walk several frames.

``track_history``  one row per frame of a window (at most ``MAX_FRAMES`` = 60) of the sequence for detection track
                   ``track_id``: score, status (TP / FP / BELOW; None on a run without labels), lidar and radar points in
                   the box, observed / expected lidar, Doppler-ok fraction. The point statistics are the same ``box_stats``
                   the box card uses. Each frame row is cached on its own (``ROW_CACHE``). Frame contexts are built
                   privately for the frames not already cached, so the shared ``player.frame_contexts`` cache (the frames
                   the user steps through) is never evicted by a track walk. ``guard.pace`` runs between frames.
``fp_frames``      per frame of the sequence the FP detections (id, class, score, track, centre, slot) from the plain
                   matching (``matching.match_frame`` directly: no hypotheses, no analysis cache entries); empty on a run without
                   labels (the run is not even matched).

Statuses use the request's score / match thresholds, so they agree with the other tabs.
"""
from __future__ import annotations

import math

from . import guard, stages
from .analysis import match_cached, run_labelled
from .hypotheses import Params
from .matching import FP, match_frame
from .sensors import vec
from .sensors.derived import FRAME_CTX_CACHE, FrameContext, scans_enabled
from .sensors.stats import box_context, box_stats
from .store import LRU, SHARED_RUN_CACHES, BadRequest, Run

DEFAULT_FRAMES = 60
MAX_FRAMES = 60
MAX_FP_FRAMES = 600

# one entry per (run, frame, track, thresholds); keys start with Run.cache_key so a run reload drops them
ROW_CACHE = LRU(4096, name="player.track_rows", max_bytes=8 * 2**20)
ROW_CACHE.shared_by_run = True
SHARED_RUN_CACHES.append(ROW_CACHE)


def _r(x, nd: int = 4):
    return round(x, nd) if isinstance(x, float) and math.isfinite(x) else (None if isinstance(x, float) else x)


def window(frames: list[int], center: int, max_frames: int) -> list[int]:
    """At most ``max_frames`` consecutive frames of ``frames`` around ``center`` (the start is clamped)."""
    if len(frames) <= max_frames:
        return list(frames)
    pos = frames.index(center) if center in frames else 0
    start = max(0, min(pos - max_frames // 2, len(frames) - max_frames))
    return frames[start:start + max_frames]


def _best_det(dets: list[dict], track_id: int) -> tuple[int, dict] | None:
    cand = [(i, d) for i, d in enumerate(dets) if d.get("track_id") == track_id]
    return max(cand, key=lambda t: t[1].get("score", 0.0)) if cand else None


def _context(run: Run, seq: str, index: int) -> FrameContext:
    """The cached frame context when the player already holds it, else a private one (not inserted in the shared cache)."""
    key = (*run.cache_key, seq, index, vec.enabled())
    fc = FRAME_CTX_CACHE.peek(key)
    if fc is not None:
        return fc
    fc = FrameContext(run, seq, index)
    fc.cache_key = key
    return fc


def _row(run: Run, seq: str, index: int, track_id: int, p: Params, labelled: bool) -> dict:
    fr = run.frame(seq, index)
    hit = _best_det(fr.get("detections", []), track_id)
    if hit is None:
        return {"index": index, "present": False}
    di, d = hit
    status = match_cached(run, seq, index, p.dist_thr, p.score_thr).det_status[di] if labelled else None
    row: dict = {"index": index, "present": True, "det_id": d["id"], "score": _r(d.get("score")), "status": status,
                 "cls": d.get("cls")}
    try:
        ctx = box_context(box_stats(_context(run, seq, index), d, "det"))
    except Exception as e:      # a frame without sensor points still has its score / status
        row["stats_error"] = f"{type(e).__name__}: {e}"[:160]
        return row
    row.update({"range_m": _r(ctx.get("range_m"), 2), "radar_points": ctx.get("radar_points"),
                "lidar_points": ctx.get("lidar_points"), "obs_ratio": _r(ctx.get("lidar_observed_ratio")),
                "doppler_ok": _r(ctx.get("doppler_consistent_frac")), "rcs_max": _r(ctx.get("rcs_max"), 2),
                "radar_used_pts": ctx.get("radar_used_points"), "used_share": _r(ctx.get("radar_used_share"))})
    return row


def track_history(run: Run, seq: str, track_id: int, center: int, p: Params,
                  max_frames: int = DEFAULT_FRAMES) -> dict:
    """Rows of the track over a window of the sequence (see the module doc). ``center`` = the frame on screen."""
    if track_id < 0:
        raise BadRequest("track must be a non-negative detection track id (this detection has no track)")
    frames = run.seq_frames[seq]
    if center not in frames:
        raise BadRequest(f"frame {center} is not in sequence {seq!r}")
    max_frames = max(1, min(MAX_FRAMES, int(max_frames)))
    win = window(frames, center, max_frames)
    labelled = run_labelled(run)
    rows = []
    for i in win:
        guard.pace(frames=f"{seq}#{i}")
        key = (*run.cache_key, "trk", seq, i, track_id, p.dist_thr, p.score_thr, labelled, vec.enabled(), scans_enabled())

        def build(i: int = i) -> dict:
            with stages.stage("player.track", f"{seq}#{i} track {track_id}"):
                return _row(run, seq, i, track_id, p, labelled)

        rows.append(ROW_CACHE.get(key, build))
    present = [r["index"] for r in rows if r["present"]]
    return {"run": run.key, "seq": seq, "track_id": track_id, "center": center, "frames": rows, "labelled": labelled,
            "window": [win[0], win[-1]] if win else None, "total_frames": len(frames),
            "truncated": len(win) < len(frames), "first_present": present[0] if present else None,
            "last_present": present[-1] if present else None,
            "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr}}


def fp_frames(run: Run, seq: str, p: Params) -> dict:
    """Frames of the sequence with at least one FP detection (``fps``: id, cls, score, track_id, center, query)."""
    def build() -> dict:
        frames = run.seq_frames[seq]
        labelled = run_labelled(run)
        out = []
        n_fp = 0
        for i in frames[:MAX_FP_FRAMES]:
            if not labelled:                      # no labels: no matching, no FP status (it would be every detection)
                out.append({"index": i, "fp": 0, "fps": []})
                continue
            guard.pace(frames=f"{seq}#{i}")
            fr = run.frame(seq, i)
            dets = fr.get("detections", [])
            m = match_frame(fr["gt"], dets, p.dist_thr, p.score_thr)   # direct: no analysis-cache entries to evict
            fps = [{"id": d["id"], "cls": d.get("cls"), "score": _r(d.get("score")), "track_id": d.get("track_id"),
                    "center": d.get("center"), "query": d.get("query")}
                   for d, st in zip(dets, m.det_status, strict=True) if st == FP]
            n_fp += len(fps)
            out.append({"index": i, "fp": len(fps), "fps": fps})
        return {"run": run.key, "seq": seq, "frames": out, "labelled": labelled, "n_frames": len(frames),
                "truncated": len(frames) > MAX_FP_FRAMES, "total_fp": n_fp,
                "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr}}

    with stages.stage("player.fp_frames", seq):
        return run.derived_cache.get(("player.fp_frames", seq, len(run.seq_frames[seq]), *p.key()), build)
