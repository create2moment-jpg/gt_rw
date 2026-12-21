"""The background job of the run difference finder: one unit per common sequence (both runs read frame by frame through their own frame
caches, so memory stays bounded by one frame), one merge. Results are content-keyed in the persistent tier like every sequence-wide job
(jobs/core.py), keyed on both runs' content and the two thresholds. A sequence that cannot be read becomes an ``errors`` entry.
"""
from __future__ import annotations

import heapq
from typing import Any

from ..jobs.core import Spec, Unit
from ..resources import persist as PS
from ..store import BadRequest
from .diff import frame_diff
from .settings import SETTINGS

RESULT_VERSION = 1
TOP_FRAMES = 50
SERIES_POINTS = 100
NOTE = ("This shows how much the detections of the two runs differ, frame by frame. It does not say which run is better: "
        "check the frames you open.")
SCORE_HELP = ("only in A + only in B + class changes + for every pair of the same class its centre distance divided by the "
              "distance threshold; every object adds 0 to 1, 0 = identical detections")
P_RD = PS.producer("run_diff.frames", "1", ("gtdebug_backend.run_diff.*", "gtdebug_backend.matching"), ram_caches=("jobs.results",),
                   description="frames where two runs differ most (background job result; one unit per common sequence)")
COUNTS = ("only_a", "only_b", "moved", "class_changed", "matched")


def enabled() -> bool:
    try:
        from ..settings.registry import get
        return bool(get(SETTINGS[0]["key"], SETTINGS[0]["default"]))
    except ImportError:
        return bool(SETTINGS[0]["default"])


def common_frames(ra: Any, rb: Any) -> dict[str, list[int]]:
    """Shared frames per shared sequence, or a ``BadRequest`` when the runs are the same or share nothing."""
    if ra.key == rb.key:
        raise BadRequest("run A and run B are the same run: choose another run as B")
    out = {s: sorted(set(ra.seq_frames[s]) & set(rb.seq_frames[s])) for s in ra.seq_frames if s in rb.seq_frames}
    out = {s: f for s, f in out.items() if f}
    if not out:
        raise BadRequest("the two runs share no frame (same sequence id and frame index): they are not runs of the same recording")
    return out


def series(points: list[tuple[int, float]]) -> list[list]:
    """At most SERIES_POINTS ``[frame, score]`` pairs: the frame with the highest score of every equal-sized stretch of frames."""
    step = -(-len(points) // SERIES_POINTS) or 1
    return [list(max(points[i:i + step], key=lambda p: (p[1], -p[0]))) for i in range(0, len(points), step)]


def scan_sequence(ra: Any, rb: Any, seq: str, frames: list[int], cfg: dict) -> dict:
    """The unit of one sequence: totals, its TOP_FRAMES highest-scoring frames and the timeline series."""
    from ..guard import pace
    tot: dict[str, float] = dict.fromkeys(COUNTS, 0)
    tot.update(frames=len(frames), differing=0, score=0.0)
    top: list[tuple] = []
    pts: list[tuple[int, float]] = []
    for pos, i in enumerate(frames):
        if pos % 25 == 0:
            pace(frames=f"run diff {seq} {pos}/{len(frames)}")
        d = frame_diff(ra.frame(seq, i)["detections"], rb.frame(seq, i)["detections"], cfg["dist_thr"], cfg["score_thr"])
        for k in COUNTS:
            tot[k] += d[k]
        tot["score"] += d["score"]
        tot["differing"] += d["score"] > 0
        pts.append((i, d["score"]))
        if d["score"] > 0:
            item = (d["score"], -i, {"seq": seq, "frame": i, **d})
            if len(top) < TOP_FRAMES:
                heapq.heappush(top, item)
            elif item[:2] > top[0][:2]:
                heapq.heapreplace(top, item)
    tot["score"] = round(tot["score"], 4)
    return {"seq": seq, "totals": tot, "top": [t[2] for t in sorted(top, key=lambda t: t[:2], reverse=True)], "series": series(pts)}


def merge_units(info: dict, units: list[dict]) -> dict:
    ok = [u for u in units if "error" not in u]
    totals: dict[str, float] = dict.fromkeys((*COUNTS, "frames", "differing", "score"), 0)
    for u in ok:
        for k in totals:
            totals[k] += u["totals"][k]
    totals["score"] = round(totals["score"], 4)
    totals["score_per_frame"] = round(totals["score"] / totals["frames"], 4) if totals["frames"] else 0.0
    rows = sorted((r for u in ok for r in u["top"]), key=lambda r: (-r["score"], r["seq"], r["frame"]))[:TOP_FRAMES]
    return {**info, "note": NOTE, "score_help": SCORE_HELP, "totals": totals, "top": rows,
            "sequences": [{"seq": u["seq"], "frames": u["totals"]["frames"], "score": u["totals"]["score"], "series": u["series"]} for u in ok],
            "errors": [{"seq": u["seq"], "error": u["error"]} for u in units if "error" in u]}


class RunDiffSpec(Spec):
    kind = "run_diff"

    def __init__(self, ra: Any, rb: Any, opts: dict, sigs: tuple[dict, dict], frames: dict[str, list[int]]) -> None:
        self.ra, self.rb, self.frames = ra, rb, frames
        self.cfg = {"dist_thr": float(opts["dist_thr"]), "score_thr": float(opts["score_thr"])}
        self.info = {"run_a": ra.key, "run_b": rb.key, "params": dict(self.cfg),
                     "classes_differ": list(ra.classes) != list(rb.classes)}
        key = PS.content_key(P_RD, [sigs[0], sigs[1], self.cfg], [RESULT_VERSION])
        super().__init__(ra, P_RD, key, [Unit(s, s, tuple(f)) for s, f in frames.items()], {"a": ra.key, "b": rb.key}, runs=[ra.key, rb.key])

    def persist_chunk(self, value: Any) -> bool:
        return not (isinstance(value, dict) and "error" in value)

    def persist_result(self, value: Any) -> bool:
        return not (isinstance(value, dict) and value.get("errors"))

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..guard import DeadlineExceeded
        from ..stages import stage
        out = []
        with stage("compute", f"run diff {units[0].id}.."):
            for u in units:
                try:
                    out.append(scan_sequence(self.ra, self.rb, u.id, self.frames[u.id], self.cfg))
                except DeadlineExceeded:
                    raise
                except Exception as e:      # one bad sequence must not fail the result
                    out.append({"seq": u.id, "error": f"{type(e).__name__}: {e}"[:400]})
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        return merge_units(self.info, [values[u.id] for u in self.units])
