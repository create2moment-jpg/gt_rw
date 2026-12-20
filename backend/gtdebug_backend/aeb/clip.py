"""Short review clip of one AEB event, built AFTER the capture from the exported bundle. Python stdlib only.

Why post-processing and not a capture-side writer: the flight recorder (``aeb_activation`` trigger, adapters/capture) already
keeps the camera images of the trigger window inside the bundle and the detections + ego motion of EVERY frame; the capture
can be asked for low-resolution images (``--image-max-px 480 --image-jpeg-quality 60``, what EVAL_AEB_CLIPS=1 does). So the
clip only needs the bundle: the capture stays untouched by clip logic, the clip can be rebuilt for any profile, and nothing
needs an image library (the stored JPEG bytes are embedded as they are).

Per event ``<root>/<run>/<profile key8>_<event>/``: ``clip.html`` (one self-contained file: clip_player.py), ``clip.json`` (the
same data without the images) and ``thumb.jpg|png`` (the camera image at the peak). The run bundle is never written.

Data per frame (ego frame, x forward, y left, SI): stage, TTC, the target of the event, every object as a box, the ego path
the surrogate predicts, the path the ego drove (dead-reckoned), the corridor, the ego signals and the target's range /
closing speed. ``t`` is seconds from the event start.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
from dataclasses import dataclass

from ..store import Forbidden, safe_join
from . import overlay as OV
from .clip_player import render_html
from .model import SURROGATE_LABEL, FrameInput
from .params import Params

CLIP_SCHEMA = "gtdebug.aeb.clip/1"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


@dataclass(frozen=True)
class ClipOptions:
    pre_s: float = 4.0                 # seconds before the event start
    post_s: float = 1.5                # seconds after the event start (the peak is always inside, plus 0.5 s)
    fps: float = 10.0                  # frames per second of the clip (the bundle's frames are thinned to this)
    camera: str = "auto"               # camera id; auto = the first camera whose id contains "fc1" with an image, else any
    max_frames: int = 150
    max_image_bytes: int = 150_000     # an image above this is not embedded (a full-resolution capture): noted in the clip
    past_s: float = 3.0                # driven ego path drawn behind the ego


def event_dir(key8: str, event_id: str) -> str:
    """Folder name of an event: safe on every file system (event ids contain ':')."""
    return f"{key8}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', event_id).strip('_')}"[:120]


def _r(v: float, n: int = 2) -> float:
    return round(float(v), n)


def _pick_times(ts: list[float], lo: float, hi: float, fps: float, peak_t: float, max_frames: int) -> list[int]:
    """Positions (into ``ts``) nearest to a grid of ``fps`` inside [lo, hi]; the peak frame is always one of them."""
    inside = [k for k, t in enumerate(ts) if lo <= t <= hi]
    if not inside:
        return []
    step = 1.0 / fps
    chosen: list[int] = []
    t = lo
    while t <= hi + 1e-9:
        k = min(inside, key=lambda j: abs(ts[j] - t))
        if k not in chosen:
            chosen.append(k)
        t += step
    peak = min(inside, key=lambda j: abs(ts[j] - peak_t))
    if peak not in chosen:
        near = min(chosen, key=lambda j: abs(ts[j] - ts[peak]))
        chosen[chosen.index(near)] = peak
    chosen = sorted(set(chosen))
    if len(chosen) > max_frames:           # keep the end (the event) rather than the start
        chosen = chosen[-max_frames:]
    return chosen


def _driven(frames: list[FrameInput]) -> list[tuple[float, float, float]]:
    """Dead-reckoned ego pose (x, y, psi) of every frame in the first frame's axes (as the simulator does)."""
    pose, out = (0.0, 0.0, 0.0), []
    for k, f in enumerate(frames):
        if k > 0:
            dt = f.t_s - frames[k - 1].t_s
            x, y, psi = pose
            e = f.ego
            pose = (x + (e.vx_m_s * math.cos(psi) - e.vy_m_s * math.sin(psi)) * dt,
                    y + (e.vx_m_s * math.sin(psi) + e.vy_m_s * math.cos(psi)) * dt, psi + e.yaw_rate_rad_s * dt)
        out.append(pose)
    return out


def _camera_image(run, seq: str, index: int, want: str, max_bytes: int) -> tuple[str, bytes | str] | None:
    """(extension, bytes) of the front camera image of one frame; (ext, "reason") when it exists but is not embedded."""
    cams = [c for c in (run.frame(seq, index).get("cameras") or []) if c.get("image")]
    if not cams:
        return None
    pick = [c for c in cams if c.get("id") == want] if want != "auto" else [c for c in cams if "fc1" in str(c.get("id"))]
    c = (pick or cams)[0]
    ext = os.path.splitext(str(c["image"]))[1].lower()
    if ext not in MIME:
        return None
    try:
        path = safe_join(run.path, str(c["image"]))
        size = os.path.getsize(path)
        if size > max_bytes:
            return ext, f"image {size} bytes > max_image_bytes {max_bytes} (capture with --image-max-px 480)"
        with open(path, "rb") as fh:
            return ext, fh.read()
    except (OSError, Forbidden):
        return None


def _target(objs: list[dict], tid: int | None, oid: int | None) -> dict | None:
    for o in objs:
        if (tid is not None and tid >= 0 and o["track_id"] == tid) or ((tid is None or tid < 0) and oid is not None and o["id"] == oid):
            return o
    return next((o for o in objs if o["is_target"]), None)


def build_clip_data(run, sim: OV.Simulated, params: Params, event: dict, opts: ClipOptions) -> tuple[dict, list[tuple[str, bytes]]]:
    """(data, images): the player data (images referenced by index in ``data["images"]``) and the embedded image bytes."""
    frs, decs = sim.si.frames, sim.res.decisions
    ts = [f.t_s for f in frs]
    t0, peak_t = float(event["t_start_s"]), ts[sim.by_index[event["peak_index"]]]
    chosen = _pick_times(ts, t0 - opts.pre_s, max(t0 + opts.post_s, peak_t + 0.5), opts.fps, peak_t, opts.max_frames)
    poses = _driven(frs)
    tid, oid = event.get("target_track_id"), event.get("target_id")
    images: list[tuple[str, bytes]] = []
    notes: list[str] = []
    out_frames = []
    for k in chosen:
        f, d = frs[k], decs[k]
        ov = OV.frame_overlay(sim, f.index, params, run.key)
        tgt = _target(ov["objects"], tid, oid)
        x0, y0, p0 = poses[k]
        c, s = math.cos(-p0), math.sin(-p0)
        j0 = k
        while j0 > 0 and f.t_s - ts[j0 - 1] <= opts.past_s:
            j0 -= 1
        past = [[_r(c * (poses[j][0] - x0) - s * (poses[j][1] - y0)), _r(s * (poses[j][0] - x0) + c * (poses[j][1] - y0))]
                for j in range(j0, k + 1)]
        img = _camera_image(run, sim.seq, f.index, opts.camera, opts.max_image_bytes)
        ii = -1
        if img is not None and isinstance(img[1], bytes):
            images.append((img[0], img[1]))
            ii = len(images) - 1
        elif img is not None and img[1] not in notes:
            notes.append(str(img[1]))
        rng = closing = None
        if tgt is not None:
            rng = math.hypot(tgt["x_m"], tgt["y_m"])
            if rng > 1e-6:                     # closing speed along the line of sight: object over ground minus ego velocity
                rvx, rvy = tgt["vx_m_s"] - f.ego.vx_m_s, tgt["vy_m_s"] - f.ego.vy_m_s
                closing = -(tgt["x_m"] * rvx + tgt["y_m"] * rvy) / rng
        out_frames.append({
            "i": f.index, "t": _r(f.t_s - t0), "img": ii, "stage": d.stage, "ttc": None if d.ttc_s is None else _r(d.ttc_s),
            "ego": {"v": _r(f.ego.speed_m_s), "ax": None if f.ego.ax_m_s2 is None else _r(f.ego.ax_m_s2),
                    "yr": _r(f.ego.yaw_rate_rad_s, 4)},
            "tgt": None if tgt is None else {"id": tgt["id"], "range": _r(rng or 0.0, 1), "closing": None if closing is None else _r(closing),
                                             "ttc": tgt["ttc_s"] if tgt["ttc_s"] is None else _r(tgt["ttc_s"])},
            "past": past, "path": ov["ego_path"], "cor": [[_r(a), _r(b)] for a, b in ov["corridor"]["polygon"]],
            "obj": [{"id": o["id"], "tr": o["track_id"], "cls": o["class"], "sc": o["score"], "x": o["x_m"], "y": o["y_m"],
                     "yaw": o["yaw_rad"], "l": o["length_m"], "w": o["width_m"], "h": 1.6 if o["kind"] == "vehicle" else 1.75,
                     "rel": o["relevant"], "tgt": tgt is not None and o["id"] == tgt["id"]} for o in ov["objects"]]})
    if not out_frames:
        raise ValueError(f"event {event['event_id']}: the bundle has no frame in the clip window")
    if not images:
        notes.append("no camera image in the window (BEV only): capture with --recorder --trigger aeb_activation, images on")
    data = {"schema": CLIP_SCHEMA, "label": SURROGATE_LABEL, "run": run.key, "seq": sim.seq, "event_id": event["event_id"],
            "profile": params.name, "profile_key8": params.key8(), "t_start_s": event["t_start_s"], "peak_index": event["peak_index"],
            "peak_stage": event["peak_stage"], "triage": event.get("triage"), "fps": opts.fps, "notes": notes,
            "ego_len": params.ego.length_m, "ego_wid": params.ego.width_m, "ego_front": params.ego.rear_axle_to_front_m,
            "frames": out_frames}
    return data, images


_STAGE_RANK = {"none": 0, "fcw": 1, "partial": 2, "full": 3}
SANITY_PREFIX = "sanity:"


def sanity_event(sim: OV.Simulated) -> dict | None:
    """A stand-in event for a sequence the surrogate did NOT activate on (opt-in sanity check, ``--sanity-clips``): centred on the
    closest call, the frame with the lowest TTC; else the frame with the highest raw stage; else the middle frame. It is not an
    activation: its id starts with ``sanity:`` and it never goes into the review store. None when the sequence has no frame."""
    decs = sim.res.decisions
    if not decs:
        return None
    ttc = [d for d in decs if d.ttc_s is not None]
    if ttc:
        d, why = min(ttc, key=lambda x: x.ttc_s if x.ttc_s is not None else math.inf), "lowest TTC"
    elif any(_STAGE_RANK.get(x.raw_stage, 0) for x in decs):
        d, why = max(decs, key=lambda x: _STAGE_RANK.get(x.raw_stage, 0)), "highest stage"
    else:
        d, why = decs[len(decs) // 2], "no target in any frame: middle of the sequence"
    return {"event_id": SANITY_PREFIX + sim.seq, "seq": sim.seq, "start_index": d.index, "end_index": d.index, "t_start_s": d.t_s,
            "t_end_s": d.t_s, "peak_stage": d.stage, "target_id": d.target_id, "target_track_id": d.target_track_id, "min_ttc_s": d.ttc_s,
            "peak_index": d.index, "triage": f"sanity check, no activation ({why})"}


def write_sanity_clips(run, params: Params, report: dict, root: str, opts: ClipOptions | None = None, every: bool = False) -> dict:
    """Opt-in sanity clips: one clip per sequence WITHOUT an activation (``every``: also the activated ones), around its closest call,
    under ``root/<run>/<key8>_sanity_<seq>/``. Returns {"clips": [{seq, clip, why, frames, notes}], "errors": [{seq, error}]}. Never
    raises for one sequence. Camera images exist only where the capture kept them (trigger windows): elsewhere the clip is BEV + plot."""
    out: list[dict] = []
    errors: list[dict] = []
    for q in report["sequences"]:
        if q["events"] and not every:
            continue
        try:
            sim = OV.simulate(run, q["seq"], params)
            ev = sanity_event(sim)
            if ev is None:
                errors.append({"seq": q["seq"], "error": "no frame"})
                continue
            got = write_clip(run, sim, params, ev, root, opts)
            out.append({"seq": q["seq"], "clip": got["clip"], "why": ev["triage"], "frames": got["frames"], "notes": got["notes"]})
        except Exception as e:      # one sequence must not stop the others
            errors.append({"seq": q["seq"], "error": f"{type(e).__name__}: {e}"})
    return {"clips": out, "errors": errors}


def clip_props(data: dict) -> dict:
    """The row values of the review table taken from the clip's peak frame (ego and target properties)."""
    fr = next((f for f in data["frames"] if f["i"] == data["peak_index"]), data["frames"][-1])
    t = fr.get("tgt") or {}
    o = next((o for o in fr["obj"] if o["id"] == t.get("id")), {})
    return {"ego_speed_m_s": fr["ego"]["v"], "ego_ax_m_s2": fr["ego"]["ax"], "ego_yaw_rate_rad_s": fr["ego"]["yr"],
            "target_class": o.get("cls"), "target_score": o.get("sc"), "target_range_m": t.get("range"),
            "target_rel_speed_m_s": t.get("closing"), "ttc_s": t.get("ttc") if t.get("ttc") is not None else fr["ttc"]}


def write_clip(run, sim: OV.Simulated, params: Params, event: dict, root: str, opts: ClipOptions | None = None) -> dict:
    """Build and write the clip of ``event`` (a report event dict) under ``root``; returns {"dir", "clip", "thumb", "props",
    "frames", "bytes", "notes"}. The run bundle is never written (``root`` inside the bundle is refused)."""
    opts = opts or ClipOptions()
    d = os.path.abspath(os.path.join(root, run.key, event_dir(params.key8(), event["event_id"])))
    rp = os.path.realpath(run.path)
    if os.path.commonpath([os.path.realpath(d), rp]) == rp:
        raise ValueError(f"refusing to write a clip into the run bundle {rp}")
    data, images = build_clip_data(run, sim, params, event, opts)
    uris = [f"data:{MIME[ext]};base64," + base64.b64encode(b).decode("ascii") for ext, b in images]
    html = render_html({**data, "images": uris})
    os.makedirs(d, exist_ok=True)
    files = {"clip.html": html.encode("utf-8"), "clip.json": json.dumps(data, separators=(",", ":")).encode("utf-8")}
    thumb = ""
    pk = next((f for f in data["frames"] if f["i"] == data["peak_index"] and f["img"] >= 0), None) or \
        next((f for f in reversed(data["frames"]) if f["img"] >= 0), None)
    if pk is not None:
        ext, raw = images[pk["img"]]
        thumb = "thumb" + (".jpg" if ext in (".jpg", ".jpeg") else ext)
        files[thumb] = raw
    for name, blob in files.items():
        tmp = os.path.join(d, name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, os.path.join(d, name))
    return {"dir": d, "clip": os.path.join(d, "clip.html"), "thumb": os.path.join(d, thumb) if thumb else "",
            "props": clip_props(data), "frames": len(data["frames"]), "bytes": sum(len(b) for b in files.values()),
            "notes": data["notes"]}


__all__ = ["CLIP_SCHEMA", "ClipOptions", "build_clip_data", "clip_props", "event_dir", "write_clip"]
