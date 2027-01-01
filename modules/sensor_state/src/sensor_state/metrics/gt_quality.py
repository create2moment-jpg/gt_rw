"""``gt-quality``: is the ground truth itself right? All label and time checks on the scene facts of a store, without a model, per kind of label.

The rules are in :mod:`.label_rules`, the time of labels against our pose in :mod:`.label_time`. Here: read the store, count (by distance and by our turn rate),
pick cases to look at. Rates are suspicions per checked row; nothing is called good or bad, because no limit for that has been agreed.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import duckdb
import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.metrics import label_rules as R
from sensor_state.metrics import label_time as LT
from sensor_state.metrics.rows import open_facts
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
CASES, PER_RECORDING = 20, 2
NEEDED = ("track_key", "class", "x_m", "y_m", "length_m", "yaw_deg", "lidar_points", "lidar_blocked_share", "frame_index", "frame_time_ns", "ego_x_m", "ego_y_m", "ego_yaw_deg",
          "ego_yaw_rate_deg_s", "ego_speed_m_s", "ego_offset_ms", "lidar_offset_ms")


def _f(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)


def _s(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=object), "").astype(str)


def read(con: duckdb.DuckDBPyConnection, kind: str | None) -> tuple[R.Labels, R.Frames, dict[str, np.ndarray]]:
    """(labels, labelled frames, {speed, pose_ms, heading} per label and ``stored``: the stored index per frame)."""
    f = con.execute("SELECT recording_key AS rec, frame_index AS stored, frame_time_ns / 1e9 AS t, ego_yaw_rate_deg_s AS turn, lidar_offset_ms AS lidar, ego_offset_ms AS pose, "
                    "row_number() OVER (PARTITION BY recording_key ORDER BY frame_time_ns) - 1 AS nr FROM frame_v WHERE labelled AND label_kind IS NOT DISTINCT FROM ? "
                    "ORDER BY recording_key, frame_time_ns", [kind]).fetchnumpy()
    o = con.execute("WITH f AS (SELECT frame_key, row_number() OVER (PARTITION BY recording_key ORDER BY frame_time_ns) - 1 AS nr FROM frame_v WHERE labelled AND label_kind IS NOT DISTINCT FROM $1) "
                    "SELECT recording_key AS rec, nr, frame_time_ns / 1e9 AS t, track_key AS track, class AS cls, x_m AS x, y_m AS y, length_m AS len, yaw_deg AS yaw, "
                    "ego_x_m + x_m * cos(radians(ego_yaw_deg)) - y_m * sin(radians(ego_yaw_deg)) AS wx, ego_y_m + x_m * sin(radians(ego_yaw_deg)) + y_m * cos(radians(ego_yaw_deg)) AS wy, "
                    "ego_yaw_deg AS heading, ego_yaw_rate_deg_s AS turn, ego_speed_m_s AS speed, ego_offset_ms AS pose, lidar_points AS pts, lidar_blocked_share AS hid "
                    "FROM label_v JOIN f USING (frame_key) WHERE kind = 'object' ORDER BY recording_key, track_key, nr, object_key", [kind]).fetchnumpy()
    a = R.Labels(recording=_s(o["rec"]), frame=np.asarray(o["nr"]).astype(int), time_s=_f(o["t"]), track=_s(o["track"]), cls=_s(o["cls"]), x=_f(o["x"]), y=_f(o["y"]), length=_f(o["len"]),
                 wx=_f(o["wx"]), wy=_f(o["wy"]), wyaw=_f(o["yaw"]) + _f(o["heading"]), turn=_f(o["turn"]), points=_f(o["pts"]), hidden=_f(o["hid"]))
    fr = R.Frames(recording=_s(f["rec"]), frame=np.asarray(f["nr"]).astype(int), time_s=_f(f["t"]), turn=_f(f["turn"]), lidar_ms=_f(f["lidar"]), pose_ms=_f(f["pose"]))
    return a, fr, {"speed": _f(o["speed"]), "pose_ms": _f(o["pose"]), "heading": _f(o["heading"]), "stored": np.asarray(f["stored"]).astype(int)}


def _by(v: np.ndarray, edges: tuple[float, ...], checked: np.ndarray, fired: np.ndarray) -> list[dict[str, Any]]:
    b = R.bands(v, edges)
    return [{"from": lo, "to": None if np.isinf(hi) else hi, "checked": int((checked & (b == i)).sum()), "fired": int((fired & (b == i)).sum())} for i, (lo, hi) in enumerate(pairwise(edges))]


def summarise(name: str, rows: R.Labels | R.Frames, found: R.Found, stored: dict[tuple[str, int], int] | None = None) -> dict[str, Any]:
    """Counts of one rule, and with ``stored`` (recording, frame -> stored index) the cases to look at: the largest first, at most two per recording."""
    hit = np.flatnonzero(found.fired)
    labels = isinstance(rows, R.Labels)
    out: dict[str, Any] = {"rule": name, "of": "labels" if labels else "frames", "unit": R.UNITS[name], "checked": int(found.checked.sum()), "fired": int(hit.size),
                           "recordings": int(np.unique(rows.recording[hit]).size), "recordings_checked": int(np.unique(rows.recording[found.checked]).size),
                           "by_distance": _by(rows.distance, R.DISTANCES, found.checked, found.fired) if isinstance(rows, R.Labels) else None,
                           "by_turn": _by(np.abs(rows.turn), R.TURNS, found.checked, found.fired)}
    if stored is None:
        return out
    size = np.nan_to_num(np.abs(found.value[hit]))
    near = rows.distance[hit] if isinstance(rows, R.Labels) else np.zeros(hit.size)
    used: dict[str, int] = {}
    cases: list[dict[str, Any]] = []
    for i in hit[np.lexsort((near, -size))]:
        rec = str(rows.recording[i])
        if used.get(rec, 0) >= PER_RECORDING:
            continue
        used[rec] = used.get(rec, 0) + 1
        v = float(found.value[i])
        cases.append({"recording_key": rec, "frame_index": stored[(rec, int(rows.frame[i]))], "value": None if np.isnan(v) else round(v, 2), "note": found.note.get(int(i), ""),
                      **({"track": str(rows.track[i]), "class": str(rows.cls[i]), "distance_m": round(float(rows.distance[i]), 1), "x_m": round(float(rows.x[i]), 2), "y_m": round(float(rows.y[i]), 2)}
                         if isinstance(rows, R.Labels) else {})})
        if len(cases) == CASES:
            break
    return {**out, "cases": cases}


def _moment(ms: np.ndarray) -> dict[str, Any]:
    v = np.abs(ms[np.isfinite(ms)])
    return {"frames": int(v.size), "without": int(ms.size - v.size), **({k: round(float(q), 1) for k, q in zip(("median_ms", "p95_ms", "max_ms"), (*np.percentile(v, [50, 95]), v.max()), strict=True)} if v.size else {"median_ms": None, "p95_ms": None, "max_ms": None})}


def _points_by_turn(a: R.Labels, parked_rows: np.ndarray) -> list[dict[str, Any]]:
    """Lidar points in the boxes of parked vehicles within 50 m, by our turn rate: fewer while we turn = the boxes and the points drift apart."""
    b, out = R.bands(np.abs(a.turn), R.TURNS), []
    use = parked_rows & np.isfinite(a.points) & (a.distance < R.EMPTY_M) & ~(a.hidden > R.HIDDEN_SHARE)
    for i, (lo, hi) in enumerate(pairwise(R.TURNS)):
        p = a.points[use & (b == i)]
        out.append({"from": lo, "to": None if np.isinf(hi) else hi, "labels": int(p.size), "median_points": float(np.median(p)) if p.size else None, "empty": round(float((p == 0).mean()), 4) if p.size else None})
    return out


def one_kind(con: duckdb.DuckDBPyConnection, kind: str | None) -> dict[str, Any]:
    a, fr, more = read(con, kind)
    stored = {(str(r), int(n)): int(s) for r, n, s in zip(fr.recording, fr.frame, more["stored"], strict=True)}
    judged = R.judge(a, fr)
    t, seen = LT.rows(a, more["speed"], more["pose_ms"], more["heading"])
    parked = {(r, k) for r, k in zip(t["recording"], t["track"], strict=True)}
    is_parked = np.array([(r, k) in parked for r, k in zip(a.recording, a.track, strict=True)], dtype=bool)
    return {"label_kind": kind, "recordings": int(np.unique(fr.recording).size), "frames": int(fr.frame.size), "labels": int(a.frame.size), "without_track": int((a.track == "").sum()),
            "rules": [summarise(k, *judged[k], stored) for k in (*R.LABEL_RULES, *R.FRAME_RULES)], "label_time": LT.measure(t, seen),
            "moments": {"lidar": _moment(fr.lidar_ms), "pose": _moment(fr.pose_ms)}, "points_by_turn": _points_by_turn(a, is_parked)}


def compute(store: str | Location, *, opened: duckdb.DuckDBPyConnection | None = None) -> dict[str, Any]:
    con, version = (opened, "") if opened is not None else ((f := open_facts(store)).con, f.dataset_version)
    have = {r[0] for r in con.execute("DESCRIBE label_v").fetchall()}
    if missing := [c for c in NEEDED if c not in have]:
        raise UsageError(f"the scene facts have no {', '.join(missing)}: build them again")
    kinds = [r[0] for r in con.execute("SELECT label_kind FROM frame_v WHERE labelled GROUP BY label_kind ORDER BY label_kind = 'manual' DESC NULLS LAST, label_kind").fetchall()]
    return {"schema_version": SCHEMA_VERSION, "kind": "gt_quality", "dataset_version": version, "kinds": [one_kind(con, k) for k in kinds],
            "settings": {"jump_m_s2": R.JUMP_M_S2, "turn_around_deg": R.TURN_AROUND_DEG, "size_m": R.SIZE_M, "size_share": R.SIZE_SHARE, "broken_m": R.BROKEN_M, "double_m": R.DOUBLE_M, "empty_within_m": R.EMPTY_M,
                         "off_m": R.OFF_M, "at_m": R.AT_M, "min_recordings": LT.T.MIN_RECORDINGS, "harmless_ms": LT.T.HARMLESS_MS, "turning_deg_s": LT.T.TURNING, "split_m": LT.SPLIT_M}}


def render(a: dict[str, Any]) -> str:
    out = ["gt-quality: suspicions, not proven errors"]
    for k in a["kinds"]:
        out.append(f"\n{k['label_kind'] or 'unknown'} labels: {k['recordings']} recordings, {k['frames']} frames, {k['labels']} labels")
        out += [f"  {r['rule']:<14}{r['fired']:>8} of {r['checked']:>8} {r['of']:<7}{100 * r['fired'] / r['checked']:>7.2f}%   in {r['recordings']} recordings" if r["checked"]
                else f"  {r['rule']:<14} not measurable here" for r in k["rules"]]
        t = k["label_time"]
        out.append(f"  labels against our pose: {t['verdict']}" + ("" if t["time"]["ms"] is None else f", {t['time']['ms']:+.0f} ms") + f" ({t['time']['turning_recordings']} recordings with turning, {t['parked']} parked tracks)")
    return "\n".join(out)
