"""Label review: row-level label-quality checks over GT boxes and their combination into a suspicious-label table.

The checks are plain functions over a ``RunContext`` (GT rows, GT tracks, frame poses, sensor statistics). The data
sanity studies (s_compare_data.py, s_sensors.py) and the label review (``suspicious_labels``, route
``/api/x/insights/labels/{run}``, study ``ds.suspicious_labels``) share them, so a study finding and a review row
always agree. Nothing here reads a detection: the checks look at the labels, the frame poses and the raw sensor
points only (matching status is carried through but never used to flag).

Each check returns plain rows (the RunContext GT row dicts, see ``RunContext._gt_rows``); ``suspicious_labels`` turns
them into ``{code: detail}`` reasons per box and scores a box by the sum of its reason weights.
"""
from __future__ import annotations

import math
from collections import defaultdict
from itertools import pairwise
from typing import Any

from ..geometry import iou_bev
from ..guard import pace
from ..store import NotFound, SchemaError
from . import kernels

# reason code -> (weight, one-line meaning); the weight orders the review table (a box's score is the weight sum)
REASONS = {
    "duplicate_gt": (3, "overlaps another GT box of the same class (double label)"),
    "no_sensor_evidence": (3, "no sensor point inside the box (label without an object?)"),
    "class_flip": (2, "class differs from the rest of its track"),
    "size_jump": (2, "length / width jumps between consecutive frames of its track"),
    "size_outlier": (1, "size far from the class median"),
    "track_break": (1, "track id changes while the object continues (a new track starts where another ended)"),
    "track_gap": (1, "track id disappears and reappears"),
    "track_id_collision": (1, "two boxes of one frame share a track id (an id reused for different objects)"),
    "velocity_inconsistent": (1, "labelled speed disagrees with the position change"),
    "outside_bev": (1, "box centre outside the BEV range"),
}
DEFAULTS = {"iou": 0.5, "z": 4.0, "rel": 0.3, "tol_m_s": 3.0, "range_m": 60.0, "max_frames": 120, "max_points": 0,
            "break_dist_m": 1.5, "break_frames": 1}
EGO_FRAMES = ("ego", "vehicle", None)   # sensor frames whose points can be tested against ego-frame boxes
Z_MARGIN = (0.3, 0.2)                   # points counted inside a box: z in [z_lo + 0.3, z_hi + 0.2] (not the ground)
MIN_JUMP_M = 0.3              # a size jump also needs this absolute change (a 0.5 -> 0.7 m pedestrian is not a jump)
STRONG_WEIGHT = 2             # a box with a reason of at least this weight is a "strong" candidate (study severity)
MAX_TABLE_ROWS = 500          # rows kept in the study's evidence (the route returns the full table)


def key_of(g: dict) -> tuple:
    return g["seq"], g["index"], g["id"]


def _world(fr: dict, g: dict) -> tuple[float, float]:
    """World-frame (x, y) of GT row ``g`` in the frame whose frame-row is ``fr`` (ego pose from the frame table)."""
    c, s = math.cos(fr["eyaw"]), math.sin(fr["eyaw"])
    return fr["ex"] + c * g["x"] - s * g["y"], fr["ey"] + s * g["x"] + c * g["y"]


def duplicate_pairs(ctx, iou: float) -> list[tuple[dict, dict, float]]:
    """Same-class, non-ignored GT box pairs of one frame with BEV IoU > ``iou``: [(a, b, iou)] (a before b)."""
    by: dict = {}
    for g in ctx.real_gt():
        by.setdefault((g["seq"], g["index"]), []).append(g)
    pairs = []
    for gs in by.values():
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a, b = gs[i], gs[j]
                if a["cls"] == b["cls"] and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 5:
                    v = iou_bev((a["x"], a["y"], a["l"], a["w"], a["yaw"]), (b["x"], b["y"], b["l"], b["w"], b["yaw"]))
                    if v > iou:
                        pairs.append((a, b, v))
    return pairs


def size_outliers(ctx, z: float) -> list[tuple[dict, str]]:
    """GT boxes with a non-positive size or one more than ``z`` robust SDs (MAD) from the class median: [(box, axis)],
    one entry per box (the last axis found; entries ordered by where the box was first found)."""
    by: dict = {}
    for g in ctx.real_gt():
        by.setdefault(g["cls"], []).append(g)
    bad = []
    for _c, gs in by.items():
        for k in ("l", "w", "h"):
            vals = sorted(g[k] for g in gs)
            med = vals[len(vals) // 2]
            mad = sorted(abs(v - med) for v in vals)[len(vals) // 2] or 1e-3
            for g in gs:
                if g[k] <= 0 or abs(g[k] - med) / (1.4826 * mad) > z:
                    bad.append((g, k))
    return list({key_of(g): (g, k) for g, k in bad}.values())


def track_gaps(ctx, one_object_only: bool = False) -> list[tuple[list[dict], list[tuple[dict, int]]]]:
    """GT tracks with missing frames between their first and last frame: [(track rows, [(first row after a gap,
    missing frames)])]. ``one_object_only`` skips tracks with an id collision (the review does; the study
    ``ds.track_id_gaps`` keeps its original behaviour)."""
    out = []
    for rows in (_one_object_tracks(ctx) if one_object_only else ctx.gt_tracks().values()):
        pos = [r["pos"] for r in rows]
        if pos and pos[-1] - pos[0] + 1 > len(set(pos)):
            after = [(b, b["pos"] - a["pos"] - 1) for a, b in pairwise(rows) if b["pos"] - a["pos"] > 1]
            out.append((rows, after))
    return out


def velocity_mismatches(ctx, tol_m_s: float, one_object_only: bool = False) -> tuple[list[tuple[dict, float]], int]:
    """Consecutive GT pairs of a track whose finite-difference world speed differs from the labelled speed by more
    than ``tol_m_s``: ([(second box, finite-difference speed)], number of pairs compared). ``one_object_only`` skips
    tracks with an id collision (the review does; ``ds.gt_velocity_consistency`` keeps its original behaviour)."""
    bad = []
    n = 0
    for rows in (_one_object_tracks(ctx) if one_object_only else ctx.gt_tracks().values()):
        for a, b in pairwise(rows):
            if b["pos"] != a["pos"] + 1 or not b.get("speed_known", True):  # no labelled speed to compare
                continue
            fa, fb = ctx.frame_row(a["seq"], a["index"]), ctx.frame_row(b["seq"], b["index"])
            if not fa or not fb or fa["ex"] is None or fb["ex"] is None or not fb["dt"]:
                continue
            (xa, ya), (xb, yb) = _world(fa, a), _world(fb, b)
            v_fd = math.hypot(xb - xa, yb - ya) / fb["dt"]
            n += 1
            if abs(v_fd - b["speed"]) > tol_m_s:
                bad.append((b, v_fd))
    return bad, n


def track_id_collisions(ctx) -> list[tuple[list[dict], list[dict]]]:
    """GT tracks with two boxes at the same position of a sequence (one id for two objects): [(track rows, boxes that
    share a position)]. Class and size checks skip these tracks: their rows are not one object."""
    out = []
    for rows in ctx.gt_tracks().values():
        by_pos: dict = defaultdict(list)
        for r in rows:
            by_pos[r["pos"]].append(r)
        shared = [r for g in by_pos.values() if len(g) > 1 for r in g]
        if shared:
            out.append((rows, shared))
    return out


def _one_object_tracks(ctx) -> list[list[dict]]:
    return [rows for rows in ctx.gt_tracks().values() if len({r["pos"] for r in rows}) == len(rows)]


def class_flips(ctx) -> list[tuple[list[dict], int, list[dict]]]:
    """GT tracks (3+ frames) whose boxes do not all share one class: [(track rows, majority class, boxes of another
    class)]. A track without a unique majority class is not reported (which class is right is undecidable); a track
    with an id collision (``track_id_collisions``) is skipped."""
    out = []
    for rows in _one_object_tracks(ctx):
        if len(rows) < 3:
            continue
        cnt: dict = defaultdict(int)
        for r in rows:
            cnt[r["cls"]] += 1
        if len(cnt) < 2:
            continue
        top = sorted(cnt.values(), reverse=True)
        if top[0] == top[1]:
            continue
        maj = max(cnt.items(), key=lambda kv: kv[1])[0]
        out.append((rows, maj, [r for r in rows if r["cls"] != maj]))
    return out


def size_jumps(ctx, rel: float) -> list[tuple[list[dict], dict, dict]]:
    """Consecutive-frame length or width changes above ``rel`` within a GT track (relative to the smaller value, so a
    growth and the matching shrink count the same): [(track rows, flagged box, the neighbour it jumps against)]. The
    flagged box is the one of the pair farther from the track's median size, so a 2-frame excursion flags those 2
    boxes and not the normal boxes next to them. A jump needs more than ``MIN_JUMP_M`` (0.3 m) on that axis as well.
    Tracks with an id collision are skipped."""
    out = []
    for rows in _one_object_tracks(ctx):
        if len(rows) < 2:
            continue
        med_l = sorted(r["l"] for r in rows)[len(rows) // 2]
        med_w = sorted(r["w"] for r in rows)[len(rows) // 2]

        def dev(r, med_l=med_l, med_w=med_w):
            return max(abs(r["l"] - med_l) / max(med_l, 1e-6), abs(r["w"] - med_w) / max(med_w, 1e-6))
        for a, b in pairwise(rows):
            if b["pos"] != a["pos"] + 1 or min(a["l"], a["w"], b["l"], b["w"]) <= 0:
                continue
            # a jump on an axis: more than ``rel`` of the smaller value and more than MIN_JUMP_M in metres
            if any(max(a[k], b[k]) / min(a[k], b[k]) - 1.0 > rel and abs(b[k] - a[k]) > MIN_JUMP_M for k in ("l", "w")):
                bad, other = (a, b) if dev(a) > dev(b) else (b, a)
                out.append((rows, bad, other))
    return out


def track_breaks(ctx, max_dist_m: float, max_frames_later: int) -> list[tuple[dict, dict, float]]:
    """A GT track that ends in frame p and a track of the same class that starts in frame p + 1 (up to
    ``max_frames_later``) within ``max_dist_m`` of where the first one was: [(last box of the ended track, first box of
    the new track, distance)], one entry per new track (the nearest ended track). One object that was relabelled with a
    new id. With ego poses the positions are compared in the world frame and the ended box is also advanced with its
    labelled velocity over the elapsed time (the smaller distance counts). Without poses the ego-frame positions are
    compared as they are: no advance, so a moving ego or object needs a larger ``max_dist_m``."""
    ends: dict = defaultdict(list)
    starts = []
    for rows in _one_object_tracks(ctx):
        ends[(rows[-1]["seq"], rows[-1]["pos"])].append(rows[-1])
        starts.append(rows[0])
    out = []
    for b in starts:
        if b["pos"] == 0:
            continue
        best = None
        for later in range(1, max_frames_later + 1):
            for a in ends.get((b["seq"], b["pos"] - later), ()):
                if a["cls"] != b["cls"] or a["track_id"] == b["track_id"]:
                    continue
                d = _break_distance(ctx, a, b)
                if d <= max_dist_m and (best is None or d < best[2]):
                    best = (a, b, d)
        if best:
            out.append(best)
    out.sort(key=lambda t: key_of(t[1]))
    return out


def _elapsed(ctx, a: dict, b: dict) -> float | None:
    """Sum of the frame dts from a's frame (exclusive) to b's frame (inclusive); None when one is missing."""
    idx = ctx.run.seq_frames[a["seq"]]
    total = 0.0
    for p in range(a["pos"] + 1, b["pos"] + 1):
        fr = ctx.frame_row(a["seq"], idx[p])
        if not fr or not fr["dt"]:
            return None
        total += fr["dt"]
    return total


def _break_distance(ctx, a: dict, b: dict) -> float:
    fa, fb = ctx.frame_row(a["seq"], a["index"]), ctx.frame_row(b["seq"], b["index"])
    if fa and fb and fa["ex"] is not None and fb["ex"] is not None:
        (xa, ya), (xb, yb) = _world(fa, a), _world(fb, b)
        dist = math.hypot(xb - xa, yb - ya)
        dt = _elapsed(ctx, a, b) if a.get("speed_known", True) else None
        if dt:
            c, s = math.cos(fa["eyaw"]), math.sin(fa["eyaw"])
            vx, vy = c * a["vx"] - s * a["vy"], s * a["vx"] + c * a["vy"]
            dist = min(dist, math.hypot(xb - (xa + vx * dt), yb - (ya + vy * dt)))
        return dist
    return math.hypot(b["x"] - a["x"], b["y"] - a["y"])


class _GatedPoints:
    """Points of one sensor tensor in one frame, for height-gated counts in ego-frame boxes (numpy when enabled, the
    stdlib otherwise; the same box test as ``point_in_box_bev`` with the box grown by 0.4 m)."""

    def __init__(self, t, ix: int, iy: int, iz):
        K, F = t.shape
        self.np = kernels.vec.np if kernels.enabled() else None
        if self.np is not None:
            np = self.np
            a = kernels.view(t)
            cols = [a[:, ix].astype(np.float64), a[:, iy].astype(np.float64)]
            cols.append(a[:, iz].astype(np.float64) if iz is not None else np.zeros(K))
            ok = np.isfinite(cols[0]) & np.isfinite(cols[1]) & (np.isfinite(cols[2]) if iz is not None else True)
            order = np.argsort(cols[0][ok], kind="stable")
            self.x, self.y, self.z = (c[ok][order] for c in cols)
        else:
            d = t.data
            pts = []
            for j in range(K):
                x, y = d[j * F + ix], d[j * F + iy]
                z = d[j * F + iz] if iz is not None else 0.0
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                    pts.append((x, y, z))
            pts.sort()
            self.x = [p[0] for p in pts]
            self.pts = pts
        self.gated = iz is not None

    def count(self, g: dict) -> int:
        rad = 0.5 * math.hypot(g["l"], g["w"]) + 0.5
        cx, cy, yaw = g["x"], g["y"], g["yaw"]
        zlo, zhi = g["z_lo"] + Z_MARGIN[0], g["z_hi"] + Z_MARGIN[1]
        hl, hw = (g["l"] + 0.4) / 2.0, (g["w"] + 0.4) / 2.0
        c, s = math.cos(yaw), math.sin(yaw)
        if self.np is not None:
            np = self.np
            lo = int(np.searchsorted(self.x, cx - rad, side="left"))
            hi = int(np.searchsorted(self.x, cx + rad, side="right"))
            if hi <= lo:
                return 0
            dx, dy = self.x[lo:hi] - cx, self.y[lo:hi] - cy
            m = (np.abs(c * dx + s * dy) <= hl) & (np.abs(-s * dx + c * dy) <= hw)
            if self.gated:
                z = self.z[lo:hi]
                m &= (z >= zlo) & (z <= zhi)
            return int(np.count_nonzero(m))
        from bisect import bisect_left, bisect_right
        lo, hi = bisect_left(self.x, cx - rad), bisect_right(self.x, cx + rad)
        n = 0
        for x, y, z in self.pts[lo:hi]:
            dx, dy = x - cx, y - cy
            if abs(c * dx + s * dy) <= hl and abs(-s * dx + c * dy) <= hw and (not self.gated or zlo <= z <= zhi):
                n += 1
        return n


def _gated_counts(run, sm: dict, seq: str, index: int, boxes: list[dict]) -> list[int] | None:
    try:
        t = run.tensor(seq, index, sm["tensor"])
    except (NotFound, SchemaError):
        return None
    if t is None or len(t.shape) != 2 or t.shape[1] < 2:
        return None
    F = t.shape[1]
    names = list(sm["fields"]) + [f"f{k}" for k in range(len(sm["fields"]), F)]
    ix = names.index("x") if "x" in names else 0
    iy = names.index("y") if "y" in names else 1
    iz = names.index("z") if "z" in names else (2 if F > 2 else None)
    pts = _GatedPoints(t, ix, iy, iz)
    return [pts.count(g) for g in boxes]


def gated_counts_chunk(run_path: str, run_key: str, sensors: list[dict], items: list) -> list[list]:
    """Process-pool unit: [[counts of each box of the frame per sensor (a list, or None if unreadable)] for
    (seq, index, boxes) in items]."""
    from ..parallel import worker_run
    return _gated_chunk(worker_run(run_path, run_key), sensors, items)


def _gated_chunk(run, sensors: list[dict], items: list) -> list[list]:
    out = []
    for n, (seq, index, boxes) in enumerate(items):
        pace(frames=n)
        out.append([_gated_counts(run, sm, seq, index, boxes) for sm in sensors])
    return out


def _evidence_counts(ctx, range_m: float, max_frames: int, usable: list[dict]) -> dict:
    """{(seq, index, gt id): {sensor id: points}} of the boxes within range_m, shared by every caller of the run
    context (the two studies and the review table). The frames are spread over ctx.workers like the sensor statistics."""
    from .. import parallel
    from ..stages import stage
    by_frame: dict = defaultdict(list)
    for g in ctx.real_gt():
        if g["range"] <= range_m:
            by_frame[(g["seq"], g["index"])].append(g)
    frames = [f for f in ctx.frames if f in by_frame]
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(k * step)] for k in range(max_frames)]
    items = [(seq, index, by_frame[(seq, index)]) for seq, index in frames]
    with stage("derive", f"label evidence {len(items)} frames x {len(usable)} sensors"):
        if ctx.workers > 1 and len(items) > 1:
            units = [(ctx.run.path, ctx.run.key, usable, ch) for ch in parallel.chunks(items, ctx.workers)]
            parts = [x for ch in parallel.map_units(gated_counts_chunk, units, workers=ctx.workers,
                                                    label="label evidence", est_mb=768) for x in ch]
        else:
            parts = _gated_chunk(ctx.run, usable, items)
    counts: dict = defaultdict(dict)
    for (_seq, _index, boxes), per_sensor in zip(items, parts, strict=True):
        for sm, res in zip(usable, per_sensor, strict=True):
            if res is not None:
                for g, k in zip(boxes, res, strict=True):
                    counts[key_of(g)][sm["id"]] = k
    return dict(counts)


def no_sensor_evidence(ctx, range_m: float, max_frames: int, max_points: int) -> tuple[list[tuple[dict, dict]] | None, str | None]:
    """GT boxes within ``range_m`` that contain at most ``max_points`` points of every raw sensor that observed them:
    ([(GT row, {sensor id: points})], None), or (None, reason) when the check cannot run.

    Points count when they lie in the box footprint (grown by 0.4 m) and at a height in [z_lo + 0.3, z_hi + 0.2] of the
    box, so ground and clutter returns under or around it do not count (a sensor without a z field is counted by
    footprint only). Every frame with a box in range is read (at most ``max_frames``, evenly spaced beyond that, so a
    short-lived ghost can be skipped on a long run). The counts are cached on the context (one pass for every caller)
    and computed on ``ctx.workers`` processes."""
    sensors = ctx.sensors()
    if not sensors:
        return None, "no raw sensor tensors (s0.<sensor>.points)"
    usable = [sm for sm in sensors if sm.get("frame", "ego") in EGO_FRAMES]
    if not usable:
        return None, "no raw sensor in the ego / vehicle frame, so points cannot be tested against the boxes"
    counts = ctx.cached(("no_sensor_evidence", float(range_m), int(max_frames)),
                        lambda: _evidence_counts(ctx, float(range_m), int(max_frames), usable))
    if not counts:
        return None, "no sensor tensor could be read in the frames with a box in range"
    out = []
    for g in ctx.real_gt():
        c = counts.get(key_of(g))
        if c and all(v <= max_points for v in c.values()):
            out.append((g, c))
    return out, None


def suspicious_labels(ctx, params: dict | None = None) -> dict:
    """The review table of one run: every non-ignored GT box that fails at least one check.

    Returns ``{n_gt, n_flagged, share, n_strong, share_strong (boxes with a reason of weight >= 2), frames_affected, by_reason: {code: boxes}, unavailable: {code: why},
    params, rows: [{seq, index, gt_id, track_id, cls, cls_name, range_m, score, reasons: [{code, detail, weight}],
    link}]}``, rows sorted by score (descending), then range (ascending, nearest first)."""
    p = dict(DEFAULTS, **(params or {}))
    return ctx.cached(("suspicious_labels", tuple(sorted(p.items()))), lambda: _suspicious_labels(ctx, p))


def _suspicious_labels(ctx, p: dict) -> dict:
    flagged: dict = {}
    unavailable: dict = {}

    def flag(g: dict, code: str, detail: str):
        row = flagged.setdefault(key_of(g), (g, {}))
        row[1].setdefault(code, detail)

    for a, b, v in duplicate_pairs(ctx, p["iou"]):
        flag(a, "duplicate_gt", f"overlaps GT {b['id']} (IoU {v:.2f})")
        flag(b, "duplicate_gt", f"overlaps GT {a['id']} (IoU {v:.2f})")
    if ctx.gt_tracks():
        for _rows, shared in track_id_collisions(ctx):
            for g in shared:
                flag(g, "track_id_collision", f"track {g['track_id']} has another box in frame #{g['index']}")
        for rows, maj, odd in class_flips(ctx):
            for r in odd:
                flag(r, "class_flip", f"{ctx.cls_name(r['cls'])}; the track is {ctx.cls_name(maj)} in "
                                      f"{len(rows) - len(odd)} of {len(rows)} frames")
        for _rows, bad, other in size_jumps(ctx, p["rel"]):
            flag(bad, "size_jump", f"{bad['l']:.1f} x {bad['w']:.1f} m vs {other['l']:.1f} x {other['w']:.1f} m in the "
                                   f"adjacent frame #{other['index']}")
        for a, b, d in track_breaks(ctx, p["break_dist_m"], int(p["break_frames"])):
            flag(b, "track_break", f"track {b['track_id']} starts {d:.1f} m from where track {a['track_id']} ended "
                                   f"(#{a['index']})")
        for _rows, after in track_gaps(ctx, one_object_only=True):
            for g, missing in after:
                flag(g, "track_gap", f"track reappears after {missing} missing frame(s)")
        if ctx.has_pose() and any(len(v) > 1 for v in ctx.gt_tracks().values()):
            bad_v, _n = velocity_mismatches(ctx, p["tol_m_s"], one_object_only=True)
            for g, v_fd in bad_v:
                flag(g, "velocity_inconsistent", f"labelled {g['speed']:.1f} m/s, position change {v_fd:.1f} m/s")
        else:
            unavailable["velocity_inconsistent"] = "needs ego poses and tracks over 2 or more frames"
    else:
        for code in ("class_flip", "size_jump", "track_break", "track_gap", "track_id_collision", "velocity_inconsistent"):
            unavailable[code] = "no GT track ids"
    for g, k in size_outliers(ctx, p["z"]):
        flag(g, "size_outlier", f"{k} = {g[k]:.2f} m is far from the {ctx.cls_name(g['cls'])} median")
    for g in ctx.real_gt():
        if not g["in_bev"]:
            flag(g, "outside_bev", f"centre ({g['x']:.0f}, {g['y']:.0f}) m is outside the BEV range")
    ev, why = no_sensor_evidence(ctx, p["range_m"], int(p["max_frames"]), int(p["max_points"]))
    if ev is None:
        unavailable["no_sensor_evidence"] = why
    else:
        for g, c in ev:
            flag(g, "no_sensor_evidence", "no point inside the box: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    rows: list[dict[str, Any]] = []
    for g, reasons in flagged.values():
        rs = [{"code": c, "detail": d, "weight": REASONS[c][0]} for c, d in reasons.items()]
        rs.sort(key=lambda r: (-r["weight"], r["code"]))
        rows.append({"seq": g["seq"], "index": g["index"], "gt_id": g["id"], "track_id": g["track_id"], "cls": g["cls"],
                     "cls_name": ctx.cls_name(g["cls"]), "range_m": round(g["range"], 1),
                     "score": sum(r["weight"] for r in rs), "reasons": rs, "link": ctx.gt_example(g)["link"]})
    rows.sort(key=lambda r: (-r["score"], r["range_m"], r["seq"], r["index"], r["gt_id"]))
    by_reason = {c: sum(1 for r in rows if any(x["code"] == c for x in r["reasons"]))
                 for c in sorted(REASONS, key=lambda c: -REASONS[c][0])}
    n_gt = len(ctx.real_gt())
    n_strong = sum(1 for r in rows if any(x["weight"] >= STRONG_WEIGHT for x in r["reasons"]))
    return {"n_gt": n_gt, "n_flagged": len(rows), "share": round(len(rows) / n_gt, 4) if n_gt else 0.0,
            "n_strong": n_strong, "share_strong": round(n_strong / n_gt, 4) if n_gt else 0.0,
            "frames_affected": len({(r["seq"], r["index"]) for r in rows}),
            "by_reason": {c: n for c, n in by_reason.items() if n}, "unavailable": unavailable, "params": p,
            "rows": rows}
