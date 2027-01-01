"""The checks "lidar, labels and our position in turns" and "labels that contradict themselves" on made-up drives whose errors are known."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "dataset_checks"))
lt: Any = importlib.import_module("lidar_turn")
lq: Any = importlib.import_module("label_quality")
N, DT = 30, 0.4667


class Reader:
    """Straight on, then curves, past parked cars. ``points`` and ``labels``: how many s older than the frame time they are; ``stamp_ms``: what the file says about the lidar."""

    def __init__(self, seed: int, points: float = 0.0, labels: float = 0.0, stamp_ms: float = 0.0, left: float = 0.5, turns: bool = True, boxes_follow: bool = False, fixed: bool = False) -> None:
        g = np.random.default_rng(seed)
        self.g, self.p, self.la, self.stamp, self.fixed = g, points, points if boxes_follow else labels, stamp_ms, fixed
        t = np.arange(-300, int(N * DT * 1000) + 300) / 1000.0
        self.rate = np.where(t > 5, 28.0 * np.sin((t - 5) * 0.8 + seed), 0.0) * turns
        self.v = 7.0 + 2.0 * np.sin(t)
        self.head = np.cumsum(np.radians(self.rate)) / 1000.0 + seed
        self.way = np.cumsum(np.stack([np.cos(self.head), np.sin(self.head)], 1) * self.v[:, None], 0) / 1000.0
        self.cars = []
        for i in range(0, N, 2):
            k, a = self.at(i * DT), g.choice([1, -1], p=[left, 1 - left]) * g.uniform(0.3, 1.4)
            self.cars.append((*(self.way[k] + g.uniform(8, 35) * np.array([math.cos(self.head[k] + a), math.sin(self.head[k] + a)])), g.uniform(-3, 3)))

    def at(self, s: float) -> int:
        return round(s * 1000) + 300

    def _car(self, c: int, k: int) -> tuple[float, float, float]:
        x, y, yaw = self.cars[c]
        d, h = np.array([x, y]) - self.way[k], self.head[k]
        return float(d @ [math.cos(h), math.sin(h)]), float(d @ [-math.sin(h), math.cos(h)]), yaw - float(h)

    def frames(self, _key: str) -> list[NS]:
        out = []
        for f in range(N):
            k, rot = self.at(f * DT), np.eye(3)
            c, s = math.cos(self.head[k]), math.sin(self.head[k])
            rot[:2, :2] = [[c, -s], [s, c]]
            out.append(NS(index=f, labelled=True, frame_time_ns=int(f * DT * 1e9), offsets_ms={"lidar": self.stamp, "ego": 0.0},
                          ego=NS(speed_m_s=float(self.v[k]), yaw_rate_deg_s=float(self.rate[k]), rotation=rot, translation=np.array([*self.way[k], 0.0]))))
        return out

    def labels(self, _key: str, f: int) -> list[NS]:
        k = self.at(f * DT - self.la)
        noise = np.random.default_rng(f).normal(0, 0.0 if self.fixed else 0.04, (len(self.cars), 2))
        out = []
        for c in range(len(self.cars)):
            x, y, yaw = self._car(c, k)
            if math.hypot(x, y) < 60:
                out.append(NS(kind="object", label_class="PassengerCar", track_id=c, center=(x + noise[c, 0], y + noise[c, 1], 0.9), size=(4.5, 1.9, 1.6), yaw_rad=yaw))
        return out

    def points(self, _key: str, f: int, _sensor: str) -> NS:
        k, parts = self.at(f * DT - self.p), [np.stack([self.g.uniform(-50, 50, 500), self.g.uniform(-50, 50, 500), np.zeros(500)], 1)]
        for c in range(len(self.cars)):
            x, y, yaw = self._car(c, k)
            u, w = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
            for n, half, along, size in ((u, 2.25, w, 1.9), (w, 0.95, u, 4.5)):  # only the sides we see
                sign = -1.0 if float(n @ [x, y]) > 0 else 1.0
                q = np.array([x, y]) + sign * half * n + self.g.uniform(-size / 2, size / 2, (60, 1)) * along
                parts.append(np.column_stack([q, self.g.uniform(0.5, 1.6, 60)]))
        p = np.concatenate(parts)
        return NS(columns={"x_m": p[:, 0], "y_m": p[:, 1], "z_m": p[:, 2]})


def town(n: int = 26, **kw: Any) -> tuple[str, dict[str, Any]]:
    s = lt.summary([{"labels": "manual", **json.loads(json.dumps(lt.measure(Reader(i, **kw), f"r{i}")))} for i in range(n)])
    assert lt.lines(s)
    return lt.verdict(s), s["manual"]


def ms(b: dict[str, Any], name: str) -> float:
    return b[name]["time"]["ms"]


@pytest.mark.parametrize("kw", [{"points": 0.05}, {"points": -0.05, "left": 0.85}])
def test_late_or_early_points_are_the_lidar(kw: dict[str, Any]) -> None:
    text, b = town(**kw)
    assert ms(b, "points_against_labels") == pytest.approx(1000 * kw["points"], abs=6) and abs(ms(b, "labels_against_pose")) < 5
    assert "LIDAR TIME" in text and ("older" if kw["points"] > 0 else "newer") in text


def test_late_labels_are_the_labels() -> None:
    text, b = town(labels=0.05)
    assert ms(b, "points_against_labels") == pytest.approx(-50, abs=6) and ms(b, "labels_against_pose") == pytest.approx(50, abs=5) and "it is the LABELS" in text


def test_no_error_and_a_shared_error() -> None:
    assert "NO TIME ERROR between points and labels." in town()[0]
    assert "both may share the error" in town(points=0.05, boxes_follow=True)[0]


def test_the_stamp_of_the_file_explains_it() -> None:
    _, b = town(points=-0.03, stamp_ms=30.0)
    assert ms(b, "points_against_labels") == pytest.approx(-30, abs=6) and abs(b["at_own_stamp"]["ms"]) < 6


def test_what_cannot_be_measured_says_so() -> None:
    assert "TOO FEW" in town(4, points=0.05)[0] and lt.measure(Reader(1, turns=False), "r") == {"why": "we do not turn"}
    text, b = town(points=0.05, fixed=True)
    assert b["labels_against_pose"]["verdict"] == "fixed" and "cannot say which" in text and not any("r1" in line for line in lt.lines({"manual": b}))


def test_cars_parked_in_a_row_are_used_and_touching_ones_are_not() -> None:
    def car(x: float, y: float) -> NS:
        return NS(center=(x, y, 0.9), size=(4.5, 1.9, 1.6), yaw_rad=0.0)

    me = car(5.0, 20.0)  # beside us, so a turn moves the points along the row
    assert lt._alone(me, [me, car(11.0, 20.0), car(-1.0, 20.0)], 5.0)
    assert not lt._alone(me, [me, car(5.0, 21.9)], 5.0) and not lt._alone(me, [me, car(11.0, 20.0)], 60.0)


def test_label_quality_counts_and_names_the_worst() -> None:
    class Broken(Reader):
        def labels(self, _key: str, f: int) -> list[NS]:
            out = super().labels(_key, f)
            if f == 10:
                out[0].size = (7.0, 1.9, 1.6)
                out[1].center = (out[1].center[0] + 3.0, *out[1].center[1:])
            return out

    good, bad = lq.measure(Reader(1), "a"), lq.measure(Broken(1), "b")
    assert lq.worst(good) == 0 and lq.worst(bad) == pytest.approx(2 / bad["count"])
    s = lq.summary([{"labels": "manual", **good}, {"labels": "auto", **bad}])
    assert s["manual"]["rules"]["jump"]["fired"] == 0 and (s["auto"]["rules"]["jump"]["fired"], s["auto"]["rules"]["size_change"]["fired"]) == (1, 1)
    assert "manual labels: NO CONTRADICTION" in lq.verdict(s) and "auto labels: SUSPICIONS" in lq.verdict(s) and len(lq.lines(s)) == 2 * (1 + len(lq.RULES))
