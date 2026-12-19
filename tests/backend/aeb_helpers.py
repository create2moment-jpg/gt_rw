"""Builders for the AEB tests: objects, ego states and frame streams (SI units)."""
from __future__ import annotations

import math
import os

import helpers  # noqa: F401  (sys.path for backend/)
from gtdebug_backend.aeb.model import AebObject, EgoState, FrameInput, RadarStats

DT = 0.1


def ego(speed: float = 15.0, yaw_rate: float = 0.0, ax: float | None = 0.0) -> EgoState:
    return EgoState(speed, speed, 0.0, yaw_rate, ax, "test")


def obj(id: int = 1, x: float = 30.0, y: float = 0.0, vx: float = 0.0, vy: float = 0.0, cls_name: str = "car",
        track_id: int | None = None, score: float = 0.9, yaw: float = 0.0, size: tuple[float, float, float] | None = None,
        age: int = 10, radar: RadarStats | None = None, sector: str | None = "fc1", slot_type: str | None = "learned",
        yaw_rate: float | None = None, age_s: float | None = None) -> AebObject:
    dims = size or {"car": (4.5, 1.9, 1.6), "truck": (10.0, 2.6, 3.4), "pedestrian": (0.7, 0.7, 1.75),
                    "cyclist": (1.8, 0.7, 1.7)}.get(cls_name, (1.0, 1.0, 1.0))
    cls = {"car": 0, "truck": 1, "pedestrian": 2, "cyclist": 3}.get(cls_name, 4)
    return AebObject(id, id if track_id is None else track_id, cls, cls_name, score, x, y, 0.8, dims[0], dims[1], dims[2],
                     yaw, vx, vy, age, slot_type, slot_type, sector, radar, yaw_rate,
                     track_age_s=age * DT if age_s is None else age_s)


def frames(n: int, make, speed: float = 15.0, yaw_rate: float = 0.0, seq: str = "s", dt: float = DT):
    """FrameInputs 0..n-1; ``make(k, t)`` returns the list of objects of frame k (ego frame at that time)."""
    return [FrameInput(seq, k, k * dt, ego(speed, yaw_rate), tuple(make(k, k * dt))) for k in range(n)]


def approaching(n: int = 40, gap0: float = 60.0, speed: float = 15.0, v_obj: float = 0.0, y: float = 0.0,
                cls_name: str = "car", **kw):
    """A lead object ``gap0`` m ahead at k = 0 moving ``v_obj`` m/s along x, ego driving ``speed`` m/s straight."""
    def make(k: int, t: float):
        return [obj(1, gap0 - (speed - v_obj) * t, y, v_obj, 0.0, cls_name, **kw)]
    return frames(n, make, speed)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_scenarios(data: str) -> list[str]:
    """Generate every synthetic AEB scenario (tools/synth/aeb_scenarios.py) as run ``aeb_<name>`` under ``data``."""
    import aeb_scenarios as AS
    os.makedirs(data, exist_ok=True)
    for n in AS.SCENARIOS:
        AS.generate(os.path.join(data, f"aeb_{n}"), n)
    return sorted(AS.SCENARIOS)
