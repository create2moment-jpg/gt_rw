"""The lidar clock check on made-up scans whose true times are known."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2] / "tools" / "gt_full_power" / "lidar_clock.py"
spec = importlib.util.spec_from_file_location("lidar_clock", SRC)
assert spec and spec.loader
lc = importlib.util.module_from_spec(spec)
sys.modules["lidar_clock"] = lc
spec.loader.exec_module(lc)

TURN, STARTS = 0.1, (0.007, 0.040, -0.027)


class Reader:
    """Our car at 8 to 12 m/s; one car ahead drives 12 m/s. The scan starts at -90 deg and turns to the right."""

    def __init__(self, points_follow: bool = True, labels_follow: bool = False, no_return: bool = True, ego: float = 8.0) -> None:
        self.pf, self.lf, self.nr, self.ego = points_follow, labels_follow, no_return, ego
        self.t = np.arange(12) * 0.4667

    def _v(self, k: int) -> float:
        return self.ego + 0.35 * k if self.ego else 0.0

    def _ego_x(self, k: int) -> float:
        return self.ego * self.t[k] + 0.35 / 0.4667 * self.t[k] ** 2 / 2 if self.ego else 0.0

    def _tau(self, k: int, x: float, y: float) -> float:
        return STARTS[k % 3] + ((-math.pi / 2 - math.atan2(y, x)) % (2 * math.pi)) / (2 * math.pi) * TURN

    def frames(self, key: str) -> list[NS]:
        return [NS(index=k, frame_time_ns=round(self.t[k] * 1e9),
                   ego=NS(speed_m_s=self._v(k), rotation=np.eye(3), translation=np.array([self._ego_x(k), 0.0, 0.0]))) for k in range(12)]

    def _car(self, k: int) -> tuple[float, float]:
        return 20.0 + 12.0 * self.t[k] - self._ego_x(k), 3.0

    def labels(self, key: str, k: int) -> list[NS]:
        x, y = self._car(k)
        x += 12.0 * self._tau(k, x, y) if self.lf else 0.0
        return [NS(kind="object", track_id=1, center=(x, y, 1.0), size=(4.0, 2.0, 1.6), yaw_rad=0.0)]

    def points(self, key: str, k: int, sensor: str) -> NS:
        n = 6000
        part = np.arange(n) / n
        az = -math.pi / 2 - part * 2 * math.pi
        x, y, z = 30 * np.cos(az), 30 * np.sin(az), np.full(n, 5.0)
        if self.nr:
            m = np.arange(n) % 3 == 0
            x[m], y[m], z[m] = 1.3 + self._v(k) * (STARTS[k % 3] + part[m] * TURN), 0.0, 2.0
        cx, cy = self._car(k)
        cx += 12.0 * self._tau(k, cx, cy) if self.pf else 0.0
        side = np.linspace(-2, 2, 300)
        car = np.stack([cx + side, np.full(300, cy - 0.9), np.full(300, 1.0)])
        return NS(columns={"x_m": np.r_[x, car[0]], "y_m": np.r_[y, car[1]], "z_m": np.r_[z, car[2]]})


def factors(r: dict) -> tuple[float, float]:
    s = r["sums"]
    return s["points"][0] / s["points"][1], s["labels"][0] / s["labels"][1]


def test_the_scan_start_jumps_are_found() -> None:
    r = lc.measure(Reader(), "a")
    true = np.array([STARTS[k % 3] for k in range(12)]) * 1e3
    assert r["start_ms"] == pytest.approx(true - true.mean(), abs=2.5)
    assert r["turn_ms"] == pytest.approx(105, abs=1.5)  # the 300 points of the car at the end of the file stretch the scan by 5 %


@pytest.mark.parametrize(("points_follow", "labels_follow"), [(True, False), (False, False), (True, True)])
def test_points_and_labels_are_told_apart(points_follow: bool, labels_follow: bool) -> None:
    p, lab = factors(lc.measure(Reader(points_follow, labels_follow), "a"))
    assert p == pytest.approx(1.0 * points_follow - 1.0 * labels_follow, abs=0.1)  # points are measured in the label box
    assert lab == pytest.approx(1.0 * labels_follow, abs=0.1)


def test_what_cannot_be_measured_is_said() -> None:
    assert "no return" in lc.measure(Reader(no_return=False), "a")["why"]
    assert "slow" in lc.measure(Reader(ego=0.0), "a")["why"]


def test_verdicts() -> None:
    one = lc.measure(Reader(), "a")
    assert lc.verdict(lc.summary([one] * 9)).startswith("TOO FEW")
    assert lc.verdict(lc.summary([one] * 10)).startswith("TIME ERROR CONFIRMED")
    assert lc.verdict(lc.summary([lc.measure(Reader(False), "a")] * 10)).startswith("NO TIME ERROR")
    assert lc.verdict(lc.summary([lc.measure(Reader(True, True), "a")] * 10)).startswith("LABELS FOLLOW")
    none = lc.summary([{"why": "x"}])
    assert lc.verdict(none).startswith("TOO FEW")
    json.dumps(none)


def test_the_test_split_is_refused() -> None:
    with pytest.raises(SystemExit):
        lc.main(["--data", "x", "--split", "test", "--out", "y"])
