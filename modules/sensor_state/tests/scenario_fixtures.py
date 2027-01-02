"""Hand-made tracks for the tests of ``scenarios``: labels that move in a known way, and boxes with a known fault. One frame every half second."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import duckdb
from metrics_fixtures import NS, B, F, I, S, _table

from sensor_state.metrics.rows import Run, make_run

STEP_S = 0.5
RULES: dict[str, tuple[float, bool]] = {"strict": (2.0, True), "far4m": (4.0, True), "any_class": (2.0, False)}
CAR = "PassengerCar"


@dataclass(frozen=True)
class Label:
    """One label in the axes of our car. ``v``: speed over the ground."""

    rec: str
    frame: int
    track: str | None
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0
    turn: float = 0.0
    cls: str = CAR
    direction: str | None = None
    supported: bool = True


@dataclass(frozen=True)
class Ours:
    speed: float = 0.0
    turn: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Box:
    """Difference to the label."""

    dx: float = 0.0
    dy: float = 0.0
    dvx: float = 0.0
    dvy: float = 0.0
    dyaw: float = 0.0
    cls: str | None = None
    score: float = 0.9


@dataclass(frozen=True)
class False_:
    rec: str
    frame: int
    x: float
    y: float
    vx: float | None = None
    vy: float | None = None
    cls: str = CAR
    score: float = 0.9


@dataclass
class World:
    labels: list[Label]
    ours: Mapping[tuple[str, int], Ours] = field(default_factory=dict)
    kinds: Mapping[str, str] = field(default_factory=dict)

    def frames(self) -> list[tuple[str, int]]:
        return sorted({(a.rec, a.frame) for a in self.labels} | set(self.ours))

    def run(self, box: Callable[[Label, Ours], Box | None], false: Sequence[False_] = (), *, name: str = "A", index: int = 0, offset_ms: float = 0.0, rules: Sequence[str] = tuple(RULES),
            evaluated: Callable[[str, int], bool] = lambda _r, _f: True, low: float = 0.05, by_class: Mapping[str, float] | None = None, limit: float = 0.3) -> Run:
        """A matched run whose box of every label is what ``box`` says (None: none)."""
        con = duckdb.connect()
        rec_rows = [{"recording_key": r, "label_kind": self.kinds.get(r, "manual"), "meta_json": "{}"} for r in sorted({r for r, _ in self.frames()})]
        frame_rows, rf_rows, obj_rows, pred_rows, match_rows = [], [], [], [], []
        for rec, f in self.frames():
            o = self.ours.get((rec, f), Ours())
            ego = {"ego_speed_m_s": o.speed, "ego_yaw_rate_deg_s": o.turn, "ego_x_m": o.x, "ego_y_m": o.y, "ego_yaw_deg": o.yaw}
            frame_rows.append({"frame_key": f"{rec}-{f:03d}", "recording_key": rec, "frame_index": f, "frame_time_ns": round(f * STEP_S * NS), "labelled": True, **ego})
            if evaluated(rec, f):
                rf_rows.append({"recording_key": rec, "prediction_time_ns": round(f * STEP_S * NS), "frame_key": f"{rec}-{f:03d}", "link_offset_ms": offset_ms, "link_status": "ok", "n_predictions": 1})
        ego_of = {r["frame_key"]: {k: v for k, v in r.items() if k.startswith("ego")} for r in frame_rows}

        def predicted(key: str, rec: str, f: int, cls: str, score: float, x: float, y: float, vx: float | None, vy: float | None, yaw: float) -> None:
            pred_rows.append({"prediction_key": key, "recording_key": rec, "prediction_time_ns": round(f * STEP_S * NS), "pred_index": len(pred_rows), "score": score, "pred_class": cls, "pred_source_class": cls,
                              "pred_x_m": x, "pred_y_m": y, "pred_z_m": 0.0, "pred_length_m": 4.0, "pred_width_m": 2.0, "pred_height_m": 1.5, "pred_yaw_deg": yaw, "pred_vx_m_s": vx, "pred_vy_m_s": vy,
                              "pred_track_id": None, "pred_distance_m": math.hypot(x, y)})

        for n, a in enumerate(self.labels):
            fk, key = f"{a.rec}-{a.frame:03d}", f"o{n:06d}"
            obj_rows.append({"object_key": key, "frame_key": fk, "recording_key": a.rec, "track_key": a.track, "kind": "object", "class": a.cls, "x_m": a.x, "y_m": a.y, "distance_m": math.hypot(a.x, a.y),
                             "yaw_deg": a.yaw, "vx_m_s": a.vx, "vy_m_s": a.vy, "speed_m_s": math.hypot(a.vx, a.vy), "turn_rate_deg_s": a.turn, "direction": a.direction, "frame_index": a.frame,
                             "frame_time_ns": round(a.frame * STEP_S * NS), "label_kind": self.kinds.get(a.rec, "manual"), "meta_json": "{}", **ego_of[fk]})
            if not evaluated(a.rec, a.frame):
                continue
            b = box(a, self.ours.get((a.rec, a.frame), Ours()))
            cls = None if b is None else b.cls or a.cls
            if b is not None and cls is not None:
                predicted(f"{key}-b", a.rec, a.frame, cls, b.score, a.x + b.dx, a.y + b.dy, a.vx + b.dvx, a.vy + b.dvy, a.yaw + b.dyaw)
            for rule in rules:
                reach, same = RULES[rule]
                row: dict[str, Any] = {"rule_id": rule, "recording_key": a.rec, "frame_key": fk, "object_key": key, "result": "miss"}
                if not a.supported:
                    row["result"] = "not_supported"
                elif b is not None and math.hypot(b.dx, b.dy) <= reach and (cls == a.cls or not same):
                    row |= {"prediction_key": f"{key}-b", "score": b.score, "x_error_m": b.dx, "y_error_m": b.dy, "vx_error_m_s": b.dvx, "vy_error_m_s": b.dvy, "yaw_error_deg": (b.dyaw + 180) % 360 - 180,
                            "result": "hit" if b.score >= (by_class or {}).get(a.cls, limit) else "below_score"}
                elif b is not None:
                    match_rows.append({"rule_id": rule, "recording_key": a.rec, "frame_key": fk, "prediction_key": f"{key}-b", "score": b.score, "result": "false"})
                match_rows.append(row)
        for n, b in enumerate(false):
            predicted(f"f{n:06d}", b.rec, b.frame, b.cls, b.score, b.x, b.y, b.vx, b.vy, 0.0)
            match_rows += [{"rule_id": rule, "recording_key": b.rec, "frame_key": f"{b.rec}-{b.frame:03d}", "prediction_key": f"f{n:06d}", "score": b.score, "result": "false"} for rule in rules]
        ego_schema = dict.fromkeys(("ego_speed_m_s", "ego_yaw_rate_deg_s", "ego_x_m", "ego_y_m", "ego_yaw_deg"), F)
        _table(con, "recording", {"recording_key": S, "label_kind": S, "meta_json": S}, rec_rows)
        _table(con, "frame", {"frame_key": S, "recording_key": S, "frame_index": I, "frame_time_ns": I, "labelled": B, **ego_schema}, frame_rows)
        _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, **dict.fromkeys(
            ("x_m", "y_m", "distance_m", "yaw_deg", "vx_m_s", "vy_m_s", "speed_m_s", "turn_rate_deg_s"), F), "direction": S, "frame_index": I, "frame_time_ns": I, "label_kind": S, "meta_json": S, **ego_schema}, obj_rows)
        _table(con, "prediction", {"prediction_key": S, "recording_key": S, "prediction_time_ns": I, "pred_index": I, "score": F, "pred_class": S, "pred_source_class": S, **dict.fromkeys(
            ("pred_x_m", "pred_y_m", "pred_z_m", "pred_length_m", "pred_width_m", "pred_height_m", "pred_yaw_deg", "pred_vx_m_s", "pred_vy_m_s"), F), "pred_track_id": I, "pred_distance_m": F}, pred_rows)
        _table(con, "run_frame", {"recording_key": S, "prediction_time_ns": I, "frame_key": S, "link_offset_ms": F, "link_status": S, "n_predictions": I}, rf_rows)
        _table(con, "match", {"rule_id": S, "recording_key": S, "frame_key": S, "object_key": S, "prediction_key": S, "result": S, **dict.fromkeys(
            ("score", "x_error_m", "y_error_m", "vx_error_m_s", "vy_error_m_s", "yaw_error_deg"), F)}, match_rows)
        made = {k: {"id": k, "distance_m": RULES[k][0], "same_class": RULES[k][1], "score_min": limit, "by_class": dict(by_class or {}), "strategy": "x"} for k in rules}
        return make_run(con, index=index, store="hand", match_set_id=f"ms-{name}", run_id=f"run-{name}", run_name=name, dataset_version="ds", match={"rules": made, "run_id": f"run-{name}", "problems": []},
                        run={"limits": {"score_min": low}, "run_name": name}, lock_folder=None)


def drive(recs: int = 1, frames: int = 8, speed: float = 10.0, heading: float = 180.0, **kw: Any) -> World:
    """One vehicle per recording that drives straight past our standing car: 40 m ahead at first, ``heading`` in the axes of our car."""
    vx, vy = speed * math.cos(math.radians(heading)), speed * math.sin(math.radians(heading))
    return World([Label(f"r{r:02d}", f, f"r{r:02d}-t", 40.0 + vx * f * STEP_S, 3.0 + vy * f * STEP_S, vx, vy, heading, **kw) for r in range(recs) for f in range(frames)],
                 {(f"r{r:02d}", f): Ours() for r in range(recs) for f in range(frames)})
