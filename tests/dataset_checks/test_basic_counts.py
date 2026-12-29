"""The counting check on made-up recordings whose counts are known."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2] / "tools" / "dataset_checks" / "basic_counts.py"
spec = importlib.util.spec_from_file_location("basic_counts", SRC)
assert spec and spec.loader
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


def box(x: float, y: float = 0.0, cls: str | None = "PassengerCar", kind: str = "object", velocity: tuple[float, float] | None = (0.0, 0.0)) -> NS:
    return NS(kind=kind, label_class=cls, center=(x, y, 1.0), size=(4.0, 2.0, 1.5), yaw_rad=0.0, velocity=velocity)


class Reader:
    def __init__(self, labels: list[list[NS]], times_ms: list[float] | None = None, points: np.ndarray | None = None) -> None:
        self.l, self.p = labels, points
        self.t = times_ms or [466.7 * k for k in range(len(labels))]

    def frames(self, key: str) -> list[NS]:
        return [NS(index=k, frame_time_ns=round(t * 1e6), labelled=True, ego=object(), offsets_ms={"lidar": -12.0 if k else 4.0}) for k, t in enumerate(self.t)]

    def labels(self, key: str, k: int) -> list[NS]:
        return self.l[k]

    def points(self, key: str, k: int, sensor: str) -> NS | None:
        return None if self.p is None else NS(columns=dict(zip(("x_m", "y_m", "z_m"), self.p.T, strict=True)))

    def data_issues(self, key: str) -> list[tuple[str, str]]:
        return [("LABEL_TWICE", "1 label")]


@pytest.mark.parametrize(("objects", "ignores", "lost"), [(250, 0, (0, 0)), (249, 1, (0, 0)), (250, 3, (0, 3)), (260, 3, (10, 3)), (240, 13, (0, 3)), (0, 251, (0, 1))])
def test_objects_come_first_and_the_rest_is_lost(objects: int, ignores: int, lost: tuple[int, int]) -> None:
    assert bc.lost_at_limit(objects, ignores) == lost


def test_only_boxes_of_the_grid_and_of_known_classes_take_a_place() -> None:
    crowd = [box(10.0)] * 251 + [box(10.0, kind="ignore")] * 2 + [box(300.0)] * 9 + [box(10.0, 60.0)] * 9 + [box(20.0, cls="Animal"), box(20.0, cls=None)]
    s = bc.summary([bc.measure(Reader([crowd, [box(120.0, cls="Pedestrian")], []]), "a")])["manual"]
    assert s["box_limit"] == {"limit": 250, "frames": 3, "frames_over_limit": 1, "share_of_frames": 0.33333, "recordings_over_limit": 1, "objects": 252, "objects_lost": 1,
                              "ignore_regions": 2, "ignore_regions_lost": 2, "most_boxes_in_a_frame": 253}
    assert s["unknown_classes"]["names"] == {"Animal": 1, "None": 1}
    assert s["classes"]["Pedestrian"]["by_distance"]["100-150 m"] == 1 and s["classes"]["PassengerCar"]["by_distance"]["0-50 m"] == 251
    assert s["frames"]["without_objects"] == 0.33333 and s["label_problems"] == {"LABEL_TWICE": 1}
    v = bc.verdict({"manual": s})
    assert "1 objects are lost" in v and "2 ignore regions" in v and "2 objects have a class" in v


def test_gaps_in_time() -> None:
    s = bc.summary([bc.measure(Reader([[], [], [], []], [0, 467, 1400, 1867]), "a")])["manual"]
    assert s["time"] == {"step_ms_median": 467.0, "steps": 3, "odd_steps": 1, "share": 0.33333, "recordings_with_odd_steps": 1}


def test_points_in_labels_without_the_points_at_the_sensor() -> None:
    p = np.array([[20.0, 0, 1], [20.5, 0, 1], [60, 0, 1], [60, 0.5, 1], [60, 0, 1.2], [60, 0, 0.8], [60, 0, 1.1], [1.3, 0, 2], [1.3, 0, 2], [np.nan, 0, 0]])
    s = bc.summary([bc.measure(Reader([[box(20.0), box(60.0), box(1.3, cls="Pedestrian"), box(110.0)]], points=p), "a")])["manual"]
    assert s["labels_and_points"] == {"0-50 m": {"objects": 2, "no_points": 0.5, "below_5_points": 0.5}, "50-100 m": {"objects": 1, "no_points": 0.0, "below_5_points": 0.0},
                                      "100-150 m": {"objects": 1, "no_points": 1.0, "below_5_points": 0.0}}
    assert s["lidar"] == {"points_near_sensor": 0.2, "points_not_finite": 0.1, "scans_over_limit": 0.0}


def test_nothing_found_kinds_apart_and_no_frames() -> None:
    good = bc.measure(Reader([[box(10.0)], [box(11.0)]]), "a")
    empty = Reader([])
    s = bc.summary([{**good, "labels": "auto"}, {**bc.measure(empty, "b"), "labels": "manual"}])
    assert list(s) == ["manual", "auto"] and bc.verdict(s) == ("manual labels: NOTHING MEASURED. | auto labels: NOTHING LOST: no object, ignore region or frame step stands out.")
    assert s["auto"]["frames"]["without_lidar"] == 1.0
    json.dumps(s)
    assert any("no labelled frames" in line for line in bc.lines(s)) and any("frame step 466.7 ms" in line for line in bc.lines(s))


def test_boxes_dropped_at_the_edge_of_the_grid() -> None:
    labels = [box(193.0), box(193.0, kind="ignore"), box(10.0, 48.5, kind="ignore"), box(10.0, 49.5), box(195.0), box(191.0)]
    s = bc.summary([bc.measure(Reader([labels]), "a")])["manual"]
    assert s["edge_of_grid"] == {"objects": 1, "ignore_regions": 2} and s["box_limit"]["objects"] == 1


def test_velocity_moment_and_scan_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bc, "POINT_LIMIT", 2)
    p = np.array([[20.0, 0, 1], [30.0, 0, 1], [40.0, 0, 1], [500.0, 0, 1]])
    s = bc.summary([bc.measure(Reader([[box(9.0), box(9.0, velocity=None)], [], []], points=p), "a")])["manual"]
    assert s["moment"] == {"lidar_from_frame_ms_median": 12.0, "lidar_from_frame_ms_95": 12.0, "labels_without_velocity": 0.5}
    assert s["lidar"]["scans_over_limit"] == 1.0
    monkeypatch.setattr(bc, "POINT_LIMIT", 3)
    assert bc.summary([bc.measure(Reader([[]], points=p), "a")])["manual"]["lidar"]["scans_over_limit"] == 0.0
