"""Fact group `frame_scene`: facts of the scene for every frame, and "seconds until / since the next ..." (METRICS.md section 4).

Source: the scene stream, when the reader has one (``scene_seconds``): about one row per second with flags (highway, ramp,
tunnel, intersection, roundabout) and the road type. A frame takes the nearest second, at most ``nearest_s`` away; no value, or rows
at one time that disagree, is unknown, never false. Without the stream (or when its clock cannot be fixed) the group still
exists: the flags come from the recording as before (only yes: true, only no: false, else unknown), ``scene_source`` says
``recording``, the columns ``*_in_s`` and ``*_ago_s`` are unknown and ``scene_reason`` says why.

``X_in_s``: seconds from the frame to the next second where X is true (0 when it is true now). Unknown when a second on the way has no
value or two seconds are more than ``max_gap_s`` apart. The end of the recording gives ``horizon_s`` (60: "60 s or more, or none
inside this recording"), so a real approach cut off by the end looks like "not approaching" (the metrics command counts these frames).
``X_ago_s`` is the same backwards (the start of the recording gives 60).

Clock check first when the stream has another clock than the frames (Unix against TAI, about 37 s apart [S]): the ego speed of
the stream is compared with that of the frames at shifts of -40 to +40 s, the shift is stored per recording (``clock_shift_s``)
and applied; when no shift can be decided all values per second stay unknown (``scene_reason`` = ``clock_undecided``).
Only allowed fields are read: never a position, street or city.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.core.common import col
from sensor_state.core.context import Context
from sensor_state.core.model import RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _scene as sc

NS = 1_000_000_000
NO_VALUE = ("NotSet",)

# column prefix -> (flag it follows)
EVENTS = (("roundabout", "on_roundabout"), ("intersection", "at_intersection"), ("ramp", "on_ramp"), ("tunnel", "in_tunnel"))


@dataclass(frozen=True)
class Params:
    nearest_s: float = 0.6  # a frame takes the nearest second, at most this far away
    max_gap_s: float = 1.5  # two seconds further apart than this: the way between them is unknown
    horizon_s: float = 60.0  # "in / ago" is never more than this (the end of the recording gives this value)
    clock_shift: str = "auto"  # auto: found per recording by the clock check; or fixed seconds for all, e.g. "37", once it is known
    max_shift_s: int = 40  # clock check: shifts from -this to +this seconds
    min_pairs: int = 10  # clock check: at least this many pairs of speeds
    min_corr: float = 0.8  # clock check: the best shift needs at least this correlation of the ego speeds
    margin: float = 0.05  # clock check: every shift more than 3 s away must be lower by this much


def _fixed(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f'facts.frame_scene.clock_shift is "auto" or whole seconds, not {text!r}') from None


def _all(values: list[Any]) -> bool | None:
    """List of flags of a recording: all true, all false, else unknown (also when one is unknown)."""
    if not values or any(v is None for v in values):
        return None
    return True if all(values) else False if not any(values) else None


def _yes_no(values: list[Any]) -> bool | None:
    got = {v if isinstance(v, bool) else str(v).lower() == "true" for v in values
           if isinstance(v, bool) or (isinstance(v, str) and v.lower() in ("true", "false"))}
    return None if len(got) != 1 else got.pop()


def _recording_scene(data: RecordingData) -> dict[str, Any]:
    """The flags and road type the recording says (what `metrics` used before facts per second)."""
    f, mp = data.metadata.fields, (data.metadata.extra.get("map") or {})
    kinds = {str(v) for v in f.get("road_type", ()) if v is not None and v not in NO_VALUE}
    return {"on_highway": _all(list(mp.get("is_highway") or [])), "on_ramp": _all(list(mp.get("is_ramp") or [])),
            "in_tunnel": _yes_no(list(f.get("is_tunnel", ()))), "at_intersection": _yes_no(list(f.get("is_intersection", ()))),
            "on_roundabout": _yes_no(list(f.get("is_roundabout", ()))), "road_type": kinds.pop() if len(kinds) == 1 else None}


def _frame_speeds(data: RecordingData) -> np.ndarray:
    return np.asarray([np.nan if f.ego is None else f.ego.speed_m_s for f in data.frames], dtype=float)


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    n = len(data.frames)
    names = [c.name for c in SPEC.columns]
    cols: Columns = {c: [None] * n for c in names}
    cols["frame_key"] = list(ctx.keys or [])
    ft = np.asarray([f.frame_time_ns for f in data.frames], dtype=np.int64)
    last = int(ft.max()) if n else 0
    cols["recording_left_s"] = [(last - int(t)) / NS for t in ft]
    own = _recording_scene(data)
    for c in sc.FIELDS:
        cols[c] = [own[c]] * n
    cols["scene_source"] = ["recording"] * n

    scene, status, shift = data.scene, "no_stream", None
    window = int(params.nearest_s * NS)
    if scene is not None and scene.problem:
        status = "unreadable"
        ctx.problem("SCENE_UNREADABLE", f"the scene stream could not be read: {scene.problem}")
    elif scene is not None and scene.seconds:
        if scene.same_clock:
            status, shift = "ok", sc.Shift(0, None)
        elif params.clock_shift != "auto":  # one clock for the whole dataset: also right where ego drives at a steady speed
            status, shift = "ok", sc.Shift(_fixed(params.clock_shift), None)
        else:
            shift = sc.find_shift(scene.seconds, ft, _frame_speeds(data), window_ns=window, max_shift_s=params.max_shift_s,
                                  min_pairs=params.min_pairs, min_corr=params.min_corr, margin=params.margin)
            if shift.seconds is None:
                status = "clock_undecided"
                ctx.problem("SCENE_CLOCK_UNDECIDED", f"the clock of the scene stream could not be fixed: {shift.why}; facts per second stay unknown")
            else:
                status = "ok"
    cols["scene_reason"] = [status] * n
    if shift is not None:
        cols["clock_corr"] = [shift.corr] * n
    if status != "ok" or shift is None or scene is None or shift.seconds is None:
        return cols
    if not scene.same_clock:
        cols["clock_shift_s"] = [float(shift.seconds)] * n

    merged = sc.merge(scene.seconds, shift.seconds * NS)
    times, gap = merged.times, int(params.max_gap_s * NS)
    near = sc.nearest(times, ft, window)
    start_known = int(times[0]) - int(ft.min()) <= gap if n else False  # the seconds reach the start / end of the recording
    end_known = int(ft.max()) - int(times[-1]) <= gap if n else False
    for row in range(n):
        i = int(near[row])
        if i < 0:
            cols["scene_reason"][row] = "no_second"  # no second near this frame: the recording's values stay, nothing per second
            continue
        cols["scene_source"][row] = "second"
        for c in sc.FIELDS:
            cols[c][row] = merged.values[c][i]
        for prefix, flag_name in EVENTS:
            flag = merged.values[flag_name]
            t = int(ft[row])
            cols[f"{prefix}_in_s"][row] = sc.distance_s(times, flag, i, t, True, gap, params.horizon_s, end_known)
            cols[f"{prefix}_ago_s"][row] = sc.distance_s(times, flag, i, t, False, gap, params.horizon_s, start_known)
    return cols


_STREAM = "scene stream (facts per second)"
_REC = "recording metadata"
_BOOL_UNKNOWN = "no value for that second (or rows that disagree); without the scene stream: the recording is mixed or has no value"
_IN = "the scene stream is missing, its clock is undecided, the second or one on the way has no value, or the stream stops before the recording ends"


def _events() -> tuple[Any, ...]:
    out: list[Any] = []
    for prefix, flag in EVENTS:
        out.append(col(f"{prefix}_in_s", "real", "s", f"seconds until {flag} is true next (0 = now); 60 = 60 s or more, or none inside the recording",
                       _IN, _STREAM, "B"))
        out.append(col(f"{prefix}_ago_s", "real", "s", f"seconds since {flag} was true last (0 = now); 60 = 60 s or more, or none since the start",
                       _IN, _STREAM, "B"))
    return tuple(out)


_BOOLS = (("on_highway", "on a highway"), ("on_ramp", "on a ramp"), ("in_tunnel", "in a tunnel"),
          ("at_intersection", "at an intersection"), ("on_roundabout", "on a roundabout"))

SPEC = FactSpec(
    name="frame_scene",
    version=1,
    level="frame",
    description="Facts of the scene per frame (from the scene stream, else from the recording) and seconds until / since the next roundabout, intersection, ramp, tunnel.",
    params=Params,
    compute=compute,
    needs=("frame",),
    columns=(
        col("frame_key", "text", "", "key of the frame", "never empty", "derived"),
        *(col(c, "bool", "", f"true if the frame is {m}", _BOOL_UNKNOWN, f"{_STREAM}, else {_REC}") for c, m in _BOOLS),
        col("road_type", "text", "", "road type at the frame", "no value; without the scene stream: the recording has more than one", f"{_STREAM}, else {_REC}"),
        *_events(),
        col("recording_left_s", "real", "s", "seconds from the frame to the last frame of the recording", "never empty", "frames", "B"),
        col("scene_source", "text", "", "second: the values come from the scene stream; recording: from the recording as a whole", "never empty", "derived"),
        col("scene_reason", "text", "", "ok, no_stream, unreadable, clock_undecided, no_second (no second within the window of this frame)", "never empty", "derived"),
        col("clock_shift_s", "real", "s", "shift added to the stream's times to get the frame clock (clock check)", "no stream, same clock, or no shift could be decided", "derived", "C"),
        col("clock_corr", "real", "", "correlation of the ego speeds at the best shift", "no clock check was made or it had no result", "derived", "C"),
    ),
)
