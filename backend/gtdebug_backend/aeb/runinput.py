"""Run bundle -> AEB simulator input (``FrameInput`` per frame). Reads a ``store.Run``; never writes into the bundle.

Predictions (``source="pred"``): the frame's ``detections`` with score >= ``relevance.min_score`` (a run without GT is the
normal case), each with its track id, track age (frames the id was present in ``detections``), query slot kind, the slot
kind of the track's ORIGIN (a memory slot is traced back through ``memory_selected_slots`` to the learned / radar query it
started from, the lineage of lineage.py), the metric FOV sector (fov.py), the radar points in its box (evidence
FrameSensors.radar_details: points, mean RCS, Doppler residual; None when the run has no radar points) and a yaw rate from
the track history (ego rotation removed). GT (``source="gt"``): the non-ignored GT boxes, score 1, GT track ids; a label without
a speed keeps ``velocity_known`` False (unknown, not standing); the ignore boxes are kept apart in ``SequenceInput.ignored``.

Ego state, first match wins: ``frame.ego_motion`` (velocity [vx, vy], yaw_rate, optional speed; schema 1.4), the model's
``rel_ego`` (curr_T_prev, dt_s), the difference of ``ego_pose`` of neighbouring frames; else a stationary ego with source
"none" and a warning. ``ax`` is the derivative of the speed smoothed over ``reference.smooth_window_s``. Time ``t_s`` is
``(timestamp_ns - first timestamp of the sequence) / 1e9`` and must increase strictly.

Units SI; frame ego, x forward, y left, velocities over ground in ego axes (the run's convention).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from ..det3d_common import declares_no_gt
from ..evidence.dataset import RunBundle
from ..evidence.domain import ExtractionParams
from ..evidence.extraction import FrameSensors
from ..fov import azimuth_deg, sector_of
from ..store import Run
from .model import AebObject, EgoState, FrameInput, RadarStats
from .params import Params
from .quality import COARSE_WARNING, is_coarse, median_dt


class RunInputError(ValueError):
    """The bundle cannot be turned into simulator input (non-increasing time, ...)."""


@dataclass
class SequenceInput:
    seq: str
    source: str                                   # pred | gt
    frames: list[FrameInput]
    ego_sources: dict[str, int] = field(default_factory=dict)
    has_radar: bool = False
    median_dt_s: float = 0.0
    duration_s: float = 0.0
    distance_m: float = 0.0
    warnings: list[str] = field(default_factory=list)
    ignored: dict[int, tuple[AebObject, ...]] = field(default_factory=dict)     # source gt: frame index -> ignore boxes


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _pose(T) -> tuple[float, float, float] | None:
    try:
        return float(T[0][3]), float(T[1][3]), math.atan2(T[1][0], T[0][0])
    except (TypeError, IndexError, ValueError):
        return None


def _yaw_rate(em: dict) -> float | None:
    yr = em.get("yaw_rate")
    if yr is None and isinstance(em.get("angular_rates"), list) and len(em["angular_rates"]) >= 3:
        yr = em["angular_rates"][2]
    return yr


def _ego_warnings(frs: list[dict], egos: list[EgoState]) -> list[str]:
    """What is missing in the ego motion, in words (the path, the direction of travel or everything)."""
    out = []
    lost = [fr for fr, e in zip(frs, egos, strict=True) if e.source == "none"]
    if lost:
        out.append(f"ego motion missing in {len(lost)} of {len(frs)} frames: the ego counts as stationary there (no activation possible)")
        n = sum(1 for fr in lost if isinstance(fr.get("ego_motion"), dict) and fr["ego_motion"].get("speed") is not None)
        if n:
            out.append(f"{n} of these frames give only the amount of the ego speed, not the direction: forward or reverse is not known, so it is "
                       "not used. Fix: record the run again with the ego velocity (Run Control)")
    n = sum(1 for fr, e in zip(frs, egos, strict=True) if e.source == "ego_motion" and _yaw_rate(fr["ego_motion"]) is None)
    if n:
        out.append(f"yaw rate missing in {n} of {len(frs)} frames: the path counts as straight there, so activations in curves can be wrong. "
                   "Fix: record the run again with the yaw rate (Run Control)")
    return out


def _ego_raw(fr: dict, prev: dict | None, nxt: dict | None, t: float, t_prev: float | None,
             t_next: float | None) -> tuple[float, float, float, str] | None:
    """(vx, vy, yaw_rate, source) of one frame."""
    em = fr.get("ego_motion")
    if isinstance(em, dict) and isinstance(em.get("velocity"), list) and len(em["velocity"]) >= 2:
        v = em["velocity"]
        return float(v[0]), float(v[1]), float(_yaw_rate(em) or 0.0), "ego_motion"
    for cand in (fr, nxt):          # rel_ego of the frame; the first frame of a sequence has dt 0: forward difference (the next frame's)
        re_ = cand.get("rel_ego") if cand else None
        if isinstance(re_, dict) and isinstance(re_.get("curr_T_prev"), list) and (re_.get("dt_s") or 0) > 1e-6:
            T, dt = re_["curr_T_prev"], float(re_["dt_s"])      # prev origin in the current frame: ego moved by -t
            return -float(T[0][3]) / dt, -float(T[1][3]) / dt, -math.atan2(T[1][0], T[0][0]) / dt, "rel_ego"
    cur = _pose(fr.get("ego_pose"))
    other, t_o = (prev, t_prev) if prev is not None else (nxt, t_next)
    po = _pose(other.get("ego_pose")) if other else None
    if cur is None or po is None or t_o is None or abs(t - t_o) < 1e-6:
        return None
    a, b, ta, tb = (po, cur, t_o, t) if t_o < t else (cur, po, t, t_o)
    dt = tb - ta
    c, s = math.cos(b[2]), math.sin(b[2])          # world velocity of the pair, in the later pose's axes
    dx, dy = (b[0] - a[0]) / dt, (b[1] - a[1]) / dt
    return c * dx + s * dy, -s * dx + c * dy, _wrap(b[2] - a[2]) / dt, "ego_pose"


def _smooth_ax(t: list[float], speed: list[float], window_s: float) -> list[float | None]:
    n = len(t)
    if n < 3:
        return [None] * n
    sm = []
    for i in range(n):
        lo, hi = i, i
        while lo > 0 and t[i] - t[lo - 1] <= window_s / 2:
            lo -= 1
        while hi < n - 1 and t[hi + 1] - t[i] <= window_s / 2:
            hi += 1
        sm.append(sum(speed[lo:hi + 1]) / (hi - lo + 1))
    out: list[float | None] = []
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        out.append((sm[b] - sm[a]) / (t[b] - t[a]) if t[b] > t[a] else None)
    return out


def _times(run: Run, seq: str) -> list[float]:
    idxs = run.seq_frames[seq]
    raw = [run.frame(seq, i).get("timestamp_ns") for i in idxs]
    ts = [x for x in raw if isinstance(x, int) and not isinstance(x, bool)]
    if len(ts) != len(raw):
        raise RunInputError(f"{run.key}/{seq}: a frame has no integer timestamp_ns")
    t = [(x - ts[0]) / 1e9 for x in ts]
    if any(b <= a for a, b in itertools.pairwise(t)):
        raise RunInputError(f"{run.key}/{seq}: timestamp_ns does not increase strictly")
    return t


def _origin_slots(run: Run, seq: str, index: int, slot: int, memo: dict) -> int:
    """The non-memory slot a memory slot descends from (the slot itself when it is not a memory slot)."""
    chain: list[tuple[int, int]] = []
    ci, cs = index, slot
    while True:
        hit = memo.get((ci, cs))
        if hit is not None:
            res = hit
            break
        chain.append((ci, cs))
        if not run.temporal or not run.slots.is_memory(cs):
            res = cs
            break
        pi = run.prev_index(seq, ci)
        if pi is None:
            res = cs
            break
        sel = run.frame(seq, pi).get("memory_selected_slots")
        j = cs - run.memory_start
        if sel is None or j >= len(sel):
            res = cs
            break
        ci, cs = pi, sel[j]
    for k in chain:
        memo[k] = res
    return res


def _ignore_box(g: dict, name: str) -> AebObject:
    c, sz = g["center"], g["size"]
    return AebObject(int(g["id"]), int(g.get("track_id", -1)), int(g["cls"]), name, 1.0, float(c[0]), float(c[1]), float(c[2]),
                     float(sz[0]), float(sz[1]), float(sz[2]), float(g["yaw"]), 0.0, 0.0, velocity_known=False)


def sequence_input(run: Run, seq: str, params: Params, source: str = "pred", bundle: RunBundle | None = None) -> SequenceInput:
    if seq not in run.seq_frames:
        raise RunInputError(f"run {run.key!r} has no sequence {seq!r}")
    idxs = run.seq_frames[seq]
    t = _times(run, seq)
    frs = [run.frame(seq, i) for i in idxs]
    out = SequenceInput(seq, source, [])
    # ---- ego
    raw: list[tuple[float, float, float, str] | None] = []
    for k, fr in enumerate(frs):
        raw.append(_ego_raw(fr, frs[k - 1] if k > 0 else None, frs[k + 1] if k + 1 < len(frs) else None, t[k],
                            t[k - 1] if k > 0 else None, t[k + 1] if k + 1 < len(frs) else None))
    speeds = [math.copysign(math.hypot(r[0], r[1]), r[0]) if r else 0.0 for r in raw]      # signed: negative = reversing
    ax = _smooth_ax(t, speeds, params.reference.smooth_window_s)
    egos: list[EgoState] = []
    for k, r in enumerate(raw):
        src = r[3] if r else "none"
        out.ego_sources[src] = out.ego_sources.get(src, 0) + 1
        egos.append(EgoState(speeds[k], r[0], r[1], r[2], ax[k], src) if r else EgoState(0.0, 0.0, 0.0, 0.0, None, "none"))
    out.warnings += _ego_warnings(frs, egos)
    # ---- radar availability
    if bundle is None and source == "pred":
        bundle = RunBundle(run, run.key)
    out.median_dt_s = median_dt(t)
    if is_coarse(out.median_dt_s):
        out.warnings.append(f"{COARSE_WARNING} (median frame spacing {out.median_dt_s:.2f} s)")
    out.has_radar = bool(bundle and any(s.get("kind") == "radar" for s in bundle.sensor_specs()))
    ep = ExtractionParams()
    # ---- objects
    age: dict[int, int] = {}
    first_t: dict[int, float] = {}                             # track id -> time of its first sighting (any detection)
    yaw_hist: dict[int, list[tuple[float, float]]] = {}      # track -> (t, yaw in the dead-reckoned frame)
    psi = 0.0
    origin_memo: dict = {}
    for k, (idx, fr) in enumerate(zip(idxs, frs, strict=True)):
        if k > 0:
            psi += egos[k].yaw_rate_rad_s * (t[k] - t[k - 1])
        sens = None
        if source == "pred" and out.has_radar and bundle is not None:
            pts = bundle.sensor_points(seq, idx)
            sens = FrameSensors(pts, ep.point_grid_cell_m) if pts else None
        slot_codes = None
        if source == "pred":
            tt = run.tensor(seq, idx, "q.slot_type") if run.has_tensors(seq, idx) else None
            slot_codes = tt.data if tt is not None else None
        objs: list[AebObject] = []
        boxes = fr["detections"] if source == "pred" else [g for g in fr["gt"] if not g.get("ignore")]
        for d in boxes:
            score = float(d["score"]) if source == "pred" else 1.0
            if source == "pred" and score < params.relevance.min_score:
                continue
            c, sz = d["center"], d["size"]
            vel = d.get("velocity") or [0.0, 0.0]
            known = d.get("velocity_known") is not False and not d.get("velocity_missing") and all(map(math.isfinite, vel[:2]))
            if not known:                                      # a placeholder: the simulator never uses it
                vel = [0.0, 0.0]
            tid = int(d.get("track_id", -1))
            if tid >= 0:
                age[tid] = age.get(tid, 0) + 1                 # counted below for every detection, filtered or not
                first_t.setdefault(tid, t[k])
            cls = int(d["cls"])
            name = run.classes[cls]
            slot_type = birth_type = None
            slot = birth = None
            if source == "pred":
                slot = int(d["query"])
                code = int(slot_codes[slot]) if slot_codes is not None and slot < len(slot_codes) else None
                slot_type = run.slot_kind(slot, code)
                birth = _origin_slots(run, seq, idx, slot, origin_memo)
                birth_type = run.slot_kind(birth) if birth != slot else slot_type
            sector = sector_of(azimuth_deg(c[0], c[1]), run.fov_sectors) if run.fov_sectors else None
            radar = None
            if sens is not None and sens.radar is not None:
                n, rcs, res = sens.radar_details({"center": c, "size": sz, "yaw": d["yaw"], "velocity": vel, "velocity_known": known})
                radar = RadarStats(int(n or 0), rcs, res)
            yr = None
            if tid >= 0:
                h = yaw_hist.setdefault(tid, [])
                h.append((t[k], _wrap(float(d["yaw"]) + psi)))
                while len(h) > 1 and h[0][0] < t[k] - 0.5:
                    h.pop(0)
                if len(h) >= 2 and t[k] - h[0][0] >= 0.1:
                    unwrapped, last = 0.0, h[0][1]
                    for _tt, yv in h[1:]:
                        unwrapped += _wrap(yv - last)
                        last = yv
                    yr = unwrapped / (h[-1][0] - h[0][0])
            objs.append(AebObject(int(d["id"]), tid, cls, name, score, float(c[0]), float(c[1]), float(c[2]), float(sz[0]),
                                  float(sz[1]), float(sz[2]), float(d["yaw"]), float(vel[0]), float(vel[1]),
                                  age.get(tid, 0) if tid >= 0 else 0, slot_type, birth_type, sector, radar, yr,
                                  slot, birth, track_age_s=t[k] - first_t[tid] if tid >= 0 else 0.0,
                                  velocity_known=known))
        if source == "pred":                                   # age counts presence of the id, also below min_score
            for d in fr["detections"]:
                if float(d["score"]) < params.relevance.min_score and int(d.get("track_id", -1)) >= 0:
                    tid = int(d["track_id"])
                    age[tid] = age.get(tid, 0) + 1
                    first_t.setdefault(tid, t[k])
        else:
            out.ignored[idx] = tuple(_ignore_box(g, run.classes[int(g["cls"])]) for g in fr["gt"] if g.get("ignore"))
        out.frames.append(FrameInput(seq, idx, t[k], egos[k], tuple(objs), fr.get("vehicle_signals")))
    out.duration_s = t[-1] - t[0] if len(t) > 1 else 0.0
    out.distance_m = sum(0.5 * (abs(speeds[k]) + abs(speeds[k + 1])) * (t[k + 1] - t[k]) for k in range(len(t) - 1))
    return out


def has_gt(run: Run) -> bool:
    """True when any frame of the run has a label (ignore boxes are none). Stops at the first one; only a run without labels is read completely,
    once per ``Run`` (again when frames were added), unless its manifest already says that it has none."""
    if declares_no_gt(run.manifest):
        return False
    n = sum(map(len, run.seq_frames.values()))
    memo = getattr(run, "_aeb_has_gt", None)
    if memo is None or memo[0] != n:
        found = any(not g.get("ignore") for seq, idxs in run.seq_frames.items() for i in idxs for g in run.frame(seq, i)["gt"])
        memo = (n, found)
        run._aeb_has_gt = memo  # pyrefly: ignore
    return memo[1]
