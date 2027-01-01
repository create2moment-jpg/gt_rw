"""``turning``: do the boxes lag while our car turns? The direction error of parked vehicles against our turn rate, for one run.

How it works, in plain words:

* A parked vehicle does not move, so all its motion in the picture of the car is our own. When our car turns with ``w`` degrees per second and the boxes belong to a
  moment ``t`` seconds before that of the labels, every parked vehicle lies ``w * t`` degrees beside its label. Against the turn rate this is a straight line, and its
  slope is the time.
* We also drive while we turn: a box of an earlier moment, or one that is always placed too far forward, is off to the left for vehicles on one side and to the right
  for those on the other. The fit has columns for both, so parked vehicles that stand mostly on one side of the curve do not change the time.
* The fit takes every vehicle; far-off ones count less. Its interval draws whole recordings: frames of one drive are not independent.
* The heading of the boxes gives the same time a second way: it does not use their position at all. A drift that the heading does not show is no time error.
* Every recording with enough turning also gets a time of its own, from the median of its frames: an error in some drives only disappears in the common time.

What it cannot say: which side is late. Boxes of an earlier moment and labels of a later one give the same number. If models of different kinds show the same time,
the labels (or the sensor the labels were made with) are the first thing to look at. An error that labels and boxes share is not visible. An error that changes from
frame to frame gives no time; it shows in ``spread_m``, which then grows with the turn rate.

``compute`` returns a plain dictionary (schema ``turning``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.metrics.engine import resolve_match_set
from sensor_state.metrics.label_kind import kind_in_use
from sensor_state.metrics.rows import Run, open_run
from sensor_state.questions import stats
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
VEHICLES = ("PassengerCar", "LargeVehicle")
PARKED_M_S = 0.5  # the median speed of the whole track: one frame alone could look parked at a traffic light
PARKED_MOVE_M = 3.0  # and never farther from its usual place: a queue that drives off is not parked. Labels of another moment move a far vehicle by up to 2 m in a turn
MIN_TRACK_FRAMES = 3  # with a known speed
NEAR_M, FAR_M = 5.0, 50.0  # nearer: the size of the vehicle matters more than its direction; farther: the pair limit cuts off the large errors
MIN_VEHICLES = 3  # per frame, for the median of a frame
EDGES = (0.0, 2.0, 6.0, 15.0, float("inf"))  # deg/s, the first ones as in the weak spot finder
TURNING = 6.0  # deg/s: from here a frame counts as turning
MIN_RECORDINGS = 20  # with turning frames; as for every interval of this tool
HARMLESS_MS = 20.0  # a smaller time is nothing to act on: 0.2 m at 25 m and 25 deg/s
MIN_FRAMES = 8  # of a recording, for a time of its own
OFF_MS, OFF_SE = 25.0, 3.0  # a recording is off when its time is larger than both: this many ms, and this many standard errors
OFF_SHARE, OFF_LEAST = 0.05, 3  # so many recordings that are off are worth a look
WORST = 10  # listed
HUBER = 1.345
AT_M = 25.0  # the distance for which the error is also given in metres


def _round(x: float | None, n: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def direction_error(x: np.ndarray, y: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Direction of the box minus that of the label, seen from our car, deg, left positive."""
    bx, by = x + dx, y + dy
    return np.degrees(np.arctan2(x * by - y * bx, x * bx + y * by))


def heading_error(deg: np.ndarray) -> np.ndarray:
    """Front and back mixed up is another fault than a turned box: the error modulo half a turn, -90 to 90."""
    return (deg + 90.0) % 180.0 - 90.0


def per_frame(frame: np.ndarray, value: np.ndarray, n_frames: int) -> np.ndarray:
    """Median per frame number; NaN with fewer than ``MIN_VEHICLES`` known values."""
    out = np.full(n_frames, np.nan)
    ok = np.isfinite(value)
    f, v = frame[ok], value[ok]
    order = np.lexsort((v, f))
    f, v = f[order], v[order]
    names, start, count = np.unique(f, return_index=True, return_counts=True)
    keep = count >= MIN_VEHICLES
    names, start, count = names[keep], start[keep], count[keep]
    out[names] = (v[start + (count - 1) // 2] + v[start + count // 2]) / 2.0
    return out


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The coefficients of normal equations (one or many); NaN where the columns cannot be told apart."""
    good = np.linalg.cond(a) < 1e9
    safe = np.where(good[..., None, None], a, np.eye(a.shape[-1]))
    return np.where(good[..., None], np.linalg.solve(safe, b[..., None])[..., 0], np.nan)


def fit(turn: np.ndarray, error: np.ndarray, recording: np.ndarray, more: Sequence[np.ndarray] = (), *, turning: np.ndarray | None = None, draws: int = stats.DRAWS, seed: int = stats.SEED) -> tuple[dict[str, Any], np.ndarray]:
    """(the time error in ms: slope of ``error`` (deg) over ``turn`` (deg/s), with the 95 % interval from drawing recordings; the error without all that is not
    turning). ``more``: what else moves the error, fitted beside an offset. ``turning``: our turn rate
    when ``turn`` is not that alone."""
    ok = np.isfinite(turn) & np.isfinite(error)
    for m in more:
        ok &= np.isfinite(m)
    names, rec = np.unique(recording[ok], return_inverse=True)
    many = int(np.unique(rec[np.abs((turn if turning is None else turning)[ok]) >= TURNING]).size)
    out: dict[str, Any] = {"ms": None, "interval": None, "vehicles": int(ok.sum()), "recordings": int(names.size), "turning_recordings": many}
    if many < MIN_RECORDINGS:
        return out, error - (np.median(error[ok]) if ok.any() else 0.0)
    cols = np.stack([turn, np.ones(turn.size), *more], axis=1)
    size = np.sqrt(np.mean(cols[ok] ** 2, axis=0))
    size[size < 1e-12] = 1.0
    x, y = cols[ok] / size, error[ok]
    w, k = np.ones(y.size), np.full(x.shape[1], np.nan)
    for _ in range(30):  # far-off vehicles count less (Huber)
        k = _solve((x * w[:, None]).T @ x, (x * w[:, None]).T @ y)
        rest = y - x @ k
        scale = 1.4826 * float(np.median(np.abs(rest - np.median(rest))))
        new = np.ones(y.size) if not scale > 1e-9 else np.minimum(1.0, HUBER * scale / np.maximum(np.abs(rest), 1e-12))
        if np.max(np.abs(new - w)) < 1e-4:
            break
        w = new
    if not np.isfinite(k).all():
        return out, error - np.median(y)
    n = x.shape[1]
    a = np.stack([np.bincount(rec, weights=w * x[:, i] * x[:, j], minlength=names.size) for i in range(n) for j in range(n)], axis=1)
    b = np.stack([np.bincount(rec, weights=w * x[:, i] * y, minlength=names.size) for i in range(n)], axis=1)
    m = stats.draw_matrix(names.size, draws, seed)
    got = stats.interval(_solve((m @ a).reshape(-1, n, n), m @ b)[:, 0] / size[0])
    clean = error - cols[:, 1:] @ (k[1:] / size[1:])
    return {**out, "ms": _round(1000.0 * k[0] / size[0], 1), "interval": None if got is None else [_round(1000.0 * v, 1) for v in got]}, clean


def by_recording(turn: np.ndarray, error: np.ndarray, recording: np.ndarray) -> dict[str, Any]:
    """The time of every recording with enough turning, from one value per frame: how many are off, and the worst."""
    off, measured = [], 0
    for name in np.unique(recording):
        m = (recording == name) & np.isfinite(error) & np.isfinite(turn)
        x, y = turn[m], error[m]
        if x.size < MIN_FRAMES or np.count_nonzero(np.abs(x) >= TURNING) < MIN_VEHICLES:
            continue
        x = x - x.mean()
        k = float(x @ y / (x @ x))
        rest = y - y.mean() - k * x
        se = math.sqrt(float(rest @ rest) / (x.size - 2) / float(x @ x))
        measured += 1
        if abs(k) * 1000.0 > OFF_MS and abs(k) > OFF_SE * se:
            off.append({"recording_key": str(name), "ms": _round(1000.0 * k, 1), "se_ms": _round(1000.0 * se, 1)})
    off.sort(key=lambda r: -abs(r["ms"]))
    return {"measured": measured, "off": len(off), "late": sum(r["ms"] > 0 for r in off), "worst": off[:WORST]}


def verdict(got: dict[str, Any], heading: dict[str, Any] | None = None, each: dict[str, Any] | None = None) -> str:
    """``too_few`` recordings with turning; ``time_error`` common to them; ``position_only``: a drift the heading does not have; ``some_recordings`` are off;
    ``none``: the whole interval is harmless; else ``unclear``."""
    if got["ms"] is None or got["interval"] is None:
        return "too_few"
    low, high = got["interval"]
    if (low > 0 or high < 0) and abs(got["ms"]) >= HARMLESS_MS:
        apart = False
        if heading is not None and heading["interval"] is not None:
            other_low, other_high = heading["interval"]
            apart = (other_high < low or other_low > high) and abs(heading["ms"] - got["ms"]) > abs(got["ms"]) / 2  # narrow intervals miss each other by nothing
        return "position_only" if apart else "time_error"
    if each and each["off"] >= max(OFF_LEAST, OFF_SHARE * each["measured"]):
        return "some_recordings"
    return "none" if max(-low, high) <= HARMLESS_MS else "unclear"


def _pairs(run: Run, rule: str, kind: str | None) -> dict[str, np.ndarray]:
    """Every parked vehicle that was labelled in an evaluated frame, with its box when it has one."""
    missing = {"speed_m_s", "track_key", "ego_yaw_rate_deg_s", "ego_speed_m_s", "ego_x_m", "ego_y_m", "ego_yaw_deg"} - set(run.views.columns["label_v"])
    if missing:
        raise UsageError(f"the scene facts have no {', '.join(sorted(missing))}: build them again")
    return run.con.execute(
        f"WITH v AS (SELECT object_key, recording_key, frame_key, track_key, x_m, y_m, distance_m, speed_m_s, ego_yaw_rate_deg_s AS turn, ego_speed_m_s AS ours, "
        "ego_x_m + x_m * cos(radians(ego_yaw_deg)) - y_m * sin(radians(ego_yaw_deg)) AS wx, ego_y_m + x_m * sin(radians(ego_yaw_deg)) + y_m * cos(radians(ego_yaw_deg)) AS wy FROM label_v "
        f"WHERE kind = 'object' AND class IN {VEHICLES} AND (? IS NULL OR label_kind = ?)), "
        "usual AS (SELECT recording_key, track_key, median(wx) AS ux, median(wy) AS uy FROM v WHERE track_key IS NOT NULL AND speed_m_s IS NOT NULL "
        "GROUP BY recording_key, track_key HAVING median(speed_m_s) < ? AND count(*) >= ?), "
        "parked AS (SELECT recording_key, track_key FROM v JOIN usual USING (recording_key, track_key) GROUP BY recording_key, track_key HAVING max(sqrt((wx - ux)^2 + (wy - uy)^2)) < ?) "
        "SELECT v.recording_key AS recording, v.frame_key AS frame, v.turn, v.ours, v.x_m AS x, v.y_m AS y, m.x_error_m AS dx, m.y_error_m AS dy, m.yaw_error_deg AS heading, "
        "m.result = 'hit' AS hit "
        "FROM match m JOIN v USING (object_key) SEMI JOIN parked p ON p.recording_key = v.recording_key AND p.track_key = v.track_key "
        "WHERE m.rule_id = ? AND m.result IN ('hit', 'miss', 'below_score') AND v.turn IS NOT NULL AND v.ours IS NOT NULL AND v.distance_m BETWEEN ? AND ? ORDER BY v.recording_key, v.frame_key, v.object_key",
        [kind, kind, PARKED_M_S, MIN_TRACK_FRAMES, PARKED_MOVE_M, rule, NEAR_M, FAR_M]).fetchnumpy()


def _f(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)


def compute(store: str | Location, *, run: str | None = None, label_kind: str | None = None, opened: Run | None = None) -> dict[str, Any]:
    r = opened or open_run(store, resolve_match_set(store, run))
    counts = r.con.execute(f"SELECT label_kind FROM label_v WHERE kind = 'object' AND class IN {VEHICLES} GROUP BY label_kind ORDER BY count(*) DESC, label_kind").fetchall()
    name, only = kind_in_use([k[0] for k in counts], label_kind)
    wide = r.rule_for(max((d for d in r.distances() if d <= 4.0), default=2.0))  # the widest pairs: with a near limit the large errors would be missing
    near = r.rule_for(2.0) or wide
    if wide is None or near is None:
        raise UsageError("this run was not matched within 2 or 4 m: match it again (no GPU)")
    far = float(r.rules[wide]["distance_m"])
    t, found = _pairs(r, wide, only), _pairs(r, near, only)
    hit = np.asarray(t["hit"], dtype=bool)
    frames, first, number = np.unique(np.asarray(t["frame"])[hit].astype(str), return_index=True, return_inverse=True)
    turn, rec = _f(t["turn"])[hit], np.asarray(t["recording"])[hit].astype(str)
    turn_of, rec_of = turn[first], rec[first]
    x, y, dx, dy = (_f(t[k])[hit] for k in ("x", "y", "dx", "dy"))
    forward = np.degrees(-y / (x * x + y * y))  # what one metre forward does to the direction
    got, clean = fit(turn, direction_error(x, y, dx, dy), rec, (forward, forward * _f(t["ours"])[hit]))
    heading, _ = fit(turn, heading_error(_f(t["heading"])[hit]), rec)
    place = per_frame(number, clean, frames.size)
    each = by_recording(turn_of, place, rec_of)
    bins = []
    f_turn, f_hit = np.abs(_f(found["turn"])), np.asarray(found["hit"], dtype=bool)
    for lo, hi in pairwise(EDGES):
        a = np.abs(turn_of)
        inside = np.isfinite(place) & (a >= lo) & (a < hi)
        labels = (f_turn >= lo) & (f_turn < hi)
        # to the side we turn to: positive. Without the error that is there when we drive straight, and without that of driving forward
        error = float(np.median(place[inside] * np.sign(turn_of[inside]))) if inside.any() else None
        spread = float(np.median(np.abs(place[inside]))) if inside.any() else None
        bins.append({"from": lo, "to": None if np.isinf(hi) else hi, "frames": int(inside.sum()), "recordings": int(np.unique(rec_of[inside]).size),
                     "turn_deg_s": _round(float(np.median(a[inside])), 1) if inside.any() else None, "error_deg": _round(error),
                     "error_m": None if error is None else _round(AT_M * np.tan(np.radians(error)), 2), "spread_m": None if spread is None else _round(AT_M * np.tan(np.radians(spread)), 2),
                     "labels": int(labels.sum()), "found": _round(float(f_hit[labels].mean())) if labels.any() else None})
    return {"schema_version": SCHEMA_VERSION, "kind": "turning", "run_id": r.run_id, "run_name": r.run_name, "match_set_id": r.match_set_id, "label_kind": name,
            "verdict": verdict(got, heading, each), "time": got, "heading": heading, "by_recording": each, "bins": bins,
            "settings": {"classes": list(VEHICLES), "parked_m_s": PARKED_M_S, "parked_move_m": PARKED_MOVE_M, "harmless_ms": HARMLESS_MS, "off_ms": OFF_MS, "near_m": NEAR_M, "far_m": FAR_M, "min_vehicles": MIN_VEHICLES, "turning_deg_s": TURNING,
                         "min_recordings": MIN_RECORDINGS, "pair_distance_m": far, "found_distance_m": float(r.rules[near]["distance_m"]), "at_m": AT_M}}


def render(a: dict[str, Any]) -> str:
    """The answer for people."""
    def ms(g: dict[str, Any]) -> str:
        return "cannot be said" if g["ms"] is None else f"{g['ms']:+.0f} ms" + (f" ({g['interval'][0]:+.0f} to {g['interval'][1]:+.0f})" if g["interval"] else "")

    s, each = a["settings"], a["by_recording"]
    words = {"too_few": f"cannot be said: {a['time']['turning_recordings']} recordings with turning, {s['min_recordings']} are needed", "unclear": "cannot be said: the interval is too wide",
             "none": f"no common time error above {s['harmless_ms']:g} ms", "some_recordings": f"no common time error, but {each['off']} of {each['measured']} recordings are off on their own",
             "position_only": "the boxes drift when we turn, but their heading does not: no time error, look at how the position is made", "time_error": "the boxes lie where parked vehicles were " + ("before" if (a["time"]["ms"] or 0) > 0 else "after") + " the moment of the labels"}
    out = [f"turning: {a['run_name']}, {a['label_kind'] or 'all'} labels", f"  {words[a['verdict']]}", f"  time error from the position {ms(a['time'])}, from the heading {ms(a['heading'])}",
           f"  recordings off by more than {s['off_ms']:g} ms on their own: {each['off']} of {each['measured']}", "",
           f"  {'we turn, deg/s':<16}{'frames':>8}{'recs':>6}{'error deg':>11}{f'at {s["at_m"]:g} m':>10}{'spread':>8}{'found':>8}"]
    for b in a["bins"]:
        name = f"{b['from']:g}-{b['to']:g}" if b["to"] is not None else f"{b['from']:g}+"
        cell = lambda v, n: "-" if v is None else f"{v:.{n}f}"  # noqa: E731
        out.append(f"  {name:<16}{b['frames']:>8}{b['recordings']:>6}{cell(b['error_deg'], 2):>11}{cell(b['error_m'], 2):>10}{cell(b['spread_m'], 2):>8}{'-' if b['found'] is None else f'{100 * b["found"]:.0f}%':>8}")
    return "\n".join([*out, "", "  positive: towards the side we turn to. spread: the same without the side; it grows with the turn rate when the error changes from frame to frame. It does not say who is late: boxes of an earlier moment and labels of a later one look the same."])
