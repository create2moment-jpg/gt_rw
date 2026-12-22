"""The path the car really drove, its extension at both ends, and where an object stands against it (not a fact group).

Everything is in one flat x/y frame, metres and radians (the world frame of the recording, or the frame of the first
car pose as in the stored ``frame`` table: only differences matter). The path is the polyline of the ego positions of
the whole recording (past and future). It is an estimate base for lane questions, not a map.

``path_facts`` is the one entry point: pure, no I/O, numpy arrays in and out. Labels (fact group ``object_path``) and
predicted boxes (matching) call the same function, so both get the same numbers.

Extension (DR-27): an object whose foot point is not on the driven path is tried against a continuation of the path at
its end, then one at its start. The driven path is always tried first, so no value on the driven path can change. Shape:
from the anchor pose along its yaw with constant curvature (yaw change divided by the distance to the nearest earlier
pose at least 1 m away); length ``max(extend_min_m, min(extend_max_m, extend_time_s * v, extend_turn_deg / |curvature|))``
with ``v`` from the last two positions (at the start: the first two). Slower than 0.5 m/s, or ego never moved: straight
and ``extend_min_m``. A box belongs to the extension when its near end does: the centre of a truck standing in front of ego
is 16 m away, its rear 8 m. All four ``extend_*`` parameters 0: off.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

MIN_BEYOND_M = 1e-3  # a row on the extension never has beyond 0: 0 means "on the driven path"
_SLOW_M_S = 0.5  # ego slower than this: the extension is straight and as short as allowed
_CURVE_BASE_M = 1.0  # curvature from the nearest pose at least this far from the anchor
_STEP_M = 1.0  # spacing of the points of an extension
_CHUNK = 2_000_000  # most (object x segment) pairs handled at once


@dataclass(frozen=True)
class PathParams:
    """All numbers the geometry needs. ``object_path`` takes them as its parameters."""

    ego_min_step_m: float = 0.5  # ego positions closer than this to the last kept one are dropped from the path
    ego_min_length_m: float = 2.0  # a path shorter than this (ego hardly moved) is no driven path
    ambiguity_m: float = 3.5  # parts of the path this much farther than the nearest are alternatives: the one that continues from ego wins
    lane_width_m: float = 3.5  # one fixed width; recorded lane widths are a later refinement
    along_deg: float = 30.0  # the box stands along our road when its axis is within this angle of the path (either way round)
    max_lanes: int = 3  # lanes to each side that can still belong to our road; farther away is "beside"
    no_lane_classes: list[str] = field(default_factory=lambda: ["Pedestrian"])  # these never drive in a lane
    extend_time_s: float = 1.5  # extension: this many seconds at the current speed ...
    extend_min_m: float = 12.0  # ... but at least this long (also when ego stands or never moved) ...
    extend_max_m: float = 60.0  # ... and at most this long ...
    extend_turn_deg: float = 10.0  # ... and not more than this much turn on a curve. All four 0 = no extension


@dataclass(frozen=True)
class Path:
    pts: np.ndarray  # (m, 2) points in driving direction
    s: np.ndarray  # (m,) arc length of each point, from the first


@dataclass(frozen=True)
class PathFacts:
    """One entry per box. Reals are NaN where unknown; text, int and bool entries are None where unknown."""

    status: list[str]  # "ok" (on the driven path or its extension) or "out_of_path"
    offset_m: np.ndarray  # sideways distance to the path, left positive
    distance_m: np.ndarray  # arc length of the box minus arc length of ego at its frame; negative = behind
    beyond_m: np.ndarray  # 0 on the driven path; > 0 = metres beyond its end (or before its start) on the extension
    heading_deg: np.ndarray  # box heading minus path direction at the foot point, -180 to 180
    direction_rad: np.ndarray  # direction of the path at the foot point (in the flat frame of the input)
    road_place: list[str | None]  # "lane", "across", "beside"
    lane_rel: list[int | None]  # only where road_place is "lane"
    in_path: list[bool | None]  # the box reaches into the strip one lane wide around the path


def lane_of(offset_m: float, lane_width_m: float) -> int:
    """Nearest lane index: 0 is the ego lane (|offset| <= half a lane width), 1 left, -1 right, ..."""
    n = math.ceil(abs(offset_m) / lane_width_m - 0.5)
    return n if offset_m >= 0 else -n


def lane_state(offset_m: float, lane_width_m: float, hysteresis_m: float) -> str | None:
    """'ego', 'neighbour' (next lane), 'other', or None inside the dead band around a lane line (state unchanged)."""
    a, half = abs(offset_m), lane_width_m / 2
    if a < half - hysteresis_m:
        return "ego"
    if half + hysteresis_m < a <= half + lane_width_m - hysteresis_m:
        return "neighbour"
    if a > half + lane_width_m + hysteresis_m:
        return "other"
    return None


def entered_ego_lane(offsets: list[float | None], times_s: list[float], lane_width_m: float,
                     hysteresis_m: float) -> list[tuple[bool, float | None] | None]:
    """For one track in time order: per frame (entered, seconds since the entry), or None when the offset is unknown
    (the frame is skipped: it neither changes the state nor reports). The state follows the offsets whatever the
    heading of the box. Entered = the object is in the ego lane now and its last lane before was the next lane (not
    'other', not from the start). Without an entry the answer is (False, None): it does not apply."""
    out: list[tuple[bool, float | None] | None] = []
    state: str | None = None
    entry_s: float | None = None
    for off, t in zip(offsets, times_s, strict=True):
        if off is None:
            out.append(None)
            continue
        new = lane_state(off, lane_width_m, hysteresis_m)
        if new is not None and new != state:
            entry_s = t if (new == "ego" and state == "neighbour") else None
            state = new
        out.append((entry_s is not None and state == "ego", None if entry_s is None or state != "ego" else t - entry_s))
    return out


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (a + 180.0) % 360.0 - 180.0


def _walk(xy: np.ndarray, min_step_m: float) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """The poses kept for the polyline (near-duplicates dropped): their indices and arc length; and for every pose the
    arc length of the last kept pose (``ref``, tells which part continues from ego) and of ego itself (``ref`` plus the
    rest up to the pose)."""
    kept = [0]
    s = [0.0]
    ref = np.zeros(len(xy))
    own = np.zeros(len(xy))
    for i in range(len(xy)):
        step = float(np.hypot(*(xy[i] - xy[kept[-1]])))
        if step >= min_step_m:
            kept.append(i)
            s.append(s[-1] + step)
            step = 0.0
        ref[i], own[i] = s[-1], s[-1] + step
    return kept, np.asarray(s), ref, own


def _arc_points(p0: np.ndarray, yaw: float, curvature: float, s: np.ndarray) -> np.ndarray:
    """Points at arc length ``s`` (negative = backwards) of the curve through ``p0`` with heading ``yaw`` and constant curvature."""
    if abs(curvature) < 1e-9:
        return p0 + np.stack([np.cos(yaw) * s, np.sin(yaw) * s], axis=1)
    return p0 + np.stack([(np.sin(yaw + curvature * s) - math.sin(yaw)) / curvature,
                          -(np.cos(yaw + curvature * s) - math.cos(yaw)) / curvature], axis=1)


def _speed(xy: np.ndarray, t: np.ndarray, at_end: bool) -> float:
    """Speed from the last two positions (``at_end``) or the first two."""
    if len(xy) < 2:
        return 0.0
    a, b = (len(xy) - 2, len(xy) - 1) if at_end else (0, 1)
    dt = float(t[b] - t[a])
    return float(np.hypot(*(xy[b] - xy[a]))) / dt if dt > 0 else 0.0


def _curvature(xy: np.ndarray, yaw: np.ndarray, k: int, at_end: bool) -> float:
    """Yaw change divided by the distance to the nearest earlier (``at_end``) or later pose at least 1 m from pose ``k``."""
    for j in range(k - 1, -1, -1) if at_end else range(k + 1, len(xy)):
        d = float(np.hypot(*(xy[j] - xy[k])))
        if d >= _CURVE_BASE_M:
            turn = (yaw[k] - yaw[j]) if at_end else (yaw[j] - yaw[k])
            return math.radians(float(_wrap_deg(math.degrees(turn)))) / d
    return 0.0


def _extension(xy: np.ndarray, yaw: np.ndarray, t: np.ndarray, k: int, at_end: bool, straight: bool,
               p: PathParams, spare_m: float) -> tuple[Path, float] | None:
    """The continuation of the path after its end (``at_end``) or before its start, anchored at pose ``k``, in driving
    direction, and its length. The points go ``spare_m`` further: a box counts when its near end is on the extension."""
    v = 0.0 if straight else _speed(xy, t, at_end)
    curvature = 0.0 if v < _SLOW_M_S else _curvature(xy, yaw, k, at_end)
    if v < _SLOW_M_S:
        length = p.extend_min_m
    else:
        length = min(p.extend_max_m, p.extend_time_s * v)
        if abs(curvature) > 1e-9:
            length = min(length, math.radians(p.extend_turn_deg) / abs(curvature))
        length = max(p.extend_min_m, length)
    if length <= 0.0:
        return None
    total = length + spare_m
    along = np.linspace(0.0, total, max(2, math.ceil(total / _STEP_M)) + 1)
    pts = _arc_points(xy[k], float(yaw[k]), curvature, along if at_end else along - total)
    return Path(pts, np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])), length


def _project(path: Path, p: np.ndarray, s_ref: np.ndarray, ambiguity_m: float, clamp_start: np.ndarray,
             clamp_end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project the points ``p`` (k, 2) onto the path. Returns (found, signed offset, direction, arc length at the foot,
    edge): ``edge`` is -1 where the point was not found beyond the start, +1 beyond the end, else 0.

    Candidates are the segments whose perpendicular foot lies inside the segment and whose distance is at most
    ``ambiguity_m`` more than the nearest point of the whole path. Among them the one whose arc length is closest to
    ``s_ref`` (the arc length of ego's own position at that frame) wins: so when the path crosses or comes near itself
    (loop, U-turn) the part that continues from where ego is wins over a part that is only nearer in space. Without a
    candidate the nearest point of the path is used (corner wedges); it is not found when that is an end of the path and
    the projection lies beyond it, unless that end is clamped for that point (the join with an extension, for a point
    that was beyond the other path at that end: the nearest point is then the end itself)."""
    k = len(p)
    found, offset, direction, arc = np.zeros(k, bool), np.full(k, np.nan), np.full(k, np.nan), np.full(k, np.nan)
    edge = np.zeros(k, int)
    a = path.pts[:-1]
    d = path.pts[1:] - a
    seg = np.hypot(d[:, 0], d[:, 1])
    m = len(seg)
    step = max(1, _CHUNK // m)
    for lo in range(0, k, step):
        pc, sr = p[lo:lo + step], s_ref[lo:lo + step]
        t_raw = ((pc[:, None, :] - a[None]) * d[None]).sum(axis=2) / seg[None] ** 2
        t = np.clip(t_raw, 0.0, 1.0)
        diff = pc[:, None, :] - (a[None] + t[..., None] * d[None])
        dist = np.hypot(diff[..., 0], diff[..., 1])
        cand = (t_raw >= 0.0) & (t_raw <= 1.0) & (dist <= dist.min(axis=1, keepdims=True) + ambiguity_m)
        along = path.s[None, :-1] + t * seg[None]
        prim = np.where(cand, np.abs(along - sr[:, None]), np.inf)
        tie = cand & (prim == prim.min(axis=1, keepdims=True))
        has = cand.any(axis=1)
        i = np.where(has, np.argmin(np.where(tie, dist, np.inf), axis=1), np.argmin(dist, axis=1))
        rows = np.arange(len(pc))
        off_start = (i == 0) & (t_raw[rows, i] < 0.0) & ~clamp_start[lo:lo + step]
        off_end = (i == m - 1) & (t_raw[rows, i] > 1.0) & ~clamp_end[lo:lo + step]
        side = d[i, 0] * diff[rows, i, 1] - d[i, 1] * diff[rows, i, 0]
        di = dist[rows, i]
        sl = slice(lo, lo + len(pc))
        found[sl] = has | ~(off_start | off_end)
        edge[sl] = np.where(found[sl], 0, np.where(off_end, 1, -1))
        offset[sl] = np.where(di > 0, np.copysign(di, side), 0.0)
        direction[sl] = np.arctan2(d[i, 1], d[i, 0])
        arc[sl] = along[rows, i]
    return found, offset, direction, arc, edge


def path_facts(ego_xy: np.ndarray, ego_yaw_rad: np.ndarray, ego_time_s: np.ndarray, frame: np.ndarray, xy: np.ndarray,
               yaw_rad: np.ndarray, size: np.ndarray, classes: Sequence[str | None], params: PathParams) -> PathFacts:
    """Where each box stands against the path ego drove. Pure and vectorised over the boxes.

    ``ego_xy`` (m, 2), ``ego_yaw_rad`` (m,), ``ego_time_s`` (m,): the ego poses of the recording that have a sample, in
    time order (from the stored ``frame`` table: ``ego_x_m``, ``ego_y_m``, ``ego_yaw_deg`` in radians,
    ``frame_time_ns`` / 1e9, rows without ego dropped). ``frame`` (n,) int: for each box the row of the pose at its
    frame. ``xy`` (n, 2), ``yaw_rad`` (n,), ``size`` (n, 2) length and width: centre, heading and footprint of each box
    in the same flat frame as the poses. ``classes`` (n,): class names (the ``no_lane_classes`` never get a lane).
    Without any pose every box is ``out_of_path``."""
    n = len(xy)
    out = PathFacts(["out_of_path"] * n, np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan),
                    np.full(n, np.nan), [None] * n, [None] * n, [None] * n)
    if n == 0 or len(ego_xy) == 0:
        return out
    p = params
    kept, s_kept, ref_s, ego_s = _walk(ego_xy, p.ego_min_step_m)
    path = Path(ego_xy[kept], s_kept) if len(kept) >= 2 and s_kept[-1] >= p.ego_min_length_m else None
    found = np.zeros(n, bool)
    edge = np.zeros(n, int)
    offset, direction, s_obj, beyond = (np.full(n, np.nan) for _ in range(4))
    if path is not None:
        no = np.zeros(n, bool)
        found, offset, direction, s_obj, edge = _project(path, xy, ref_s[frame], p.ambiguity_m, no, no)
        beyond[found] = 0.0
    for at_end in (True, False):
        todo = np.flatnonzero(~found)
        if not todo.size:
            continue
        spare = float(np.hypot(size[todo, 0], size[todo, 1]).max()) / 2
        made = _extension(ego_xy, ego_yaw_rad, ego_time_s, kept[-1] if at_end else kept[0], at_end, path is None, p, spare)
        if made is None:
            continue
        ext, length = made
        near = edge[todo] == (1 if at_end else -1)  # beyond the end this extension continues: its join may be a wedge
        no = np.zeros(todo.size, bool)
        ok, off, dirn, arc, _ = _project(ext, xy[todo], np.full(todo.size, 0.0 if at_end else ext.s[-1]), p.ambiguity_m,
                                         near if at_end else no, no if at_end else near)
        turned = yaw_rad[todo] - dirn
        half = np.abs(size[todo, 0] / 2 * np.cos(turned)) + np.abs(size[todo, 1] / 2 * np.sin(turned))
        ok &= (arc if at_end else ext.s[-1] - arc) - half <= length + 1e-6  # the near end of the box is on the extension
        hit = todo[ok]
        past = np.maximum(arc[ok] if at_end else ext.s[-1] - arc[ok], MIN_BEYOND_M)
        offset[hit], direction[hit], beyond[hit] = off[ok], dirn[ok], past
        s_obj[hit] = s_kept[-1] + past if at_end else -past
        found[hit] = True
    idx = np.flatnonzero(found)
    if not idx.size:
        return out
    off, dirn = offset[idx], direction[idx]
    rel = _wrap_deg(np.degrees(yaw_rad[idx] - dirn))
    reach = np.abs(size[idx, 0] / 2 * np.sin(np.radians(rel))) + np.abs(size[idx, 1] / 2 * np.cos(np.radians(rel)))
    lane = np.ceil(np.abs(off) / p.lane_width_m - 0.5).astype(int)
    lane = np.where(off >= 0, lane, -lane)
    no_lane = np.array([classes[int(i)] in p.no_lane_classes for i in idx])
    across = np.minimum(np.abs(rel), 180.0 - np.abs(rel)) > p.along_deg
    for j, i in enumerate(idx):
        out.status[i] = "ok"
        out.road_place[i] = "beside" if no_lane[j] else "across" if across[j] else "beside" if abs(lane[j]) > p.max_lanes else "lane"
        out.lane_rel[i] = int(lane[j]) if out.road_place[i] == "lane" else None
        out.in_path[i] = bool(np.abs(off[j]) - reach[j] < p.lane_width_m / 2)
    out.offset_m[idx], out.beyond_m[idx], out.heading_deg[idx], out.direction_rad[idx] = off, beyond[idx], rel, dirn
    out.distance_m[idx] = s_obj[idx] - ego_s[frame[idx]]
    return out
