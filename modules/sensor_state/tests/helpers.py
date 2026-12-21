"""Shared test helpers: reading store tables and scenes with answers calculated by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    SyntheticReader,
    box,
    ego_at,
    lidar_points,
    radar_points,
)

NS = 1_000_000_000


def table(store: Path | str, group: str) -> dict[str, list[Any]]:
    return pq.read_table(Path(store) / "facts" / f"{group}.parquet").to_pydict()


def by_track(store: Path | str, group: str, object_table: dict[str, list[Any]] | None = None) -> dict[Any, dict[str, Any]]:
    """Rows of an object-level group keyed by object_key."""
    t = table(store, group)
    return {k: {c: t[c][i] for c in t} for i, k in enumerate(t["object_key"])}


def object_rows(store: Path | str) -> list[dict[str, Any]]:
    t = table(store, "object")
    return [{c: t[c][i] for c in t} for i in range(len(t["object_key"]))]


def joined(store: Path | str, group: str) -> list[dict[str, Any]]:
    """Object rows (in file order) merged with the rows of an object-level group."""
    g = by_track(store, group)
    return [{**o, **g[o["object_key"]]} for o in object_rows(store)]


def moving_scene() -> SceneRecording:
    """A car at x = 20, 21, 22 m (10 m/s, ego standing) with radar points on the middle frame, by hand:

    * 3 points at x=18 (age 0.3 s) are 3 m behind the car: not in the box as counted, in it when moved with 10 m/s
    * 2 points at x=21 (ages 0.05 s and 0.1 s, radars 2 and 3) are in the box both ways
    * 1 far point
    The second object has no track id, so no speed: its moved count must be empty.
    """
    rows = [
        (18.0, 0.2, -0.3, 10.0, 20.0, 1, 11.0),
        (18.0, 0.2, -0.3, 10.0, 20.0, 1, 11.0),
        (18.0, 0.2, -0.3, 10.0, 20.0, 1, 11.0),
        (21.0, 0.0, -0.05, 4.0, 20.0, 2, 10.5),
        (21.0, 0.0, -0.10, 8.0, 30.0, 3, 11.5),
        (50.0, 0.0, -0.05, 0.0, 10.0, 2, 0.0),
        (40.5, 5.2, -0.05, 1.0, 12.0, 2, 0.0),
    ]
    frames = []
    for i in range(3):
        labels = [box(1, (20.0 + i, 0.0, 0.75))]
        if i == 1:
            labels.append(box(None, (40.0, 5.0, 0.75), instance="no-track"))
        frames.append(SceneFrame(NS + i * NS // 10, labels, ego_at(), radar_points(rows if i == 1 else []),
                                 lidar_points([])))
    return SceneRecording(key="1" * 64, frames=frames)


def lidar_scene() -> SceneRecording:
    """One box at (10, 0, 0.75), 4 x 2 x 1.5 m, lidar at (0, 0, 2):

    * 4 points inside at x = 9, 10, 10.5, 11 -> 4 points, length cover (11 - 9) / 4 = 0.5
    * 6 points at x = 5, z = 1.5 stand in front of it in its angle range and height band -> 6 blocked rays
    * the 4 box points are rays that hit the box -> blocked share 6 / 10 = 0.6
    A second box at (30, 0, 0.75) sees only 2 rays: share unknown, 0 points, cover 0.
    """
    pts = [(9, 0, 0.75), (10, 0, 0.75), (10.5, 0, 0.75), (11, 0, 0.75)]
    pts += [(5, y, 1.5) for y in (-0.4, -0.2, 0.0, 0.1, 0.2, 0.4)]
    pts += [(20, 0, 1.4), (20, 0.2, 1.4)]
    labels = [box(1, (10.0, 0.0, 0.75)), box(2, (30.0, 0.0, 0.75))]
    frame = SceneFrame(NS, labels, ego_at(), radar_points([]), lidar_points(pts))
    return SceneRecording(key="2" * 64, frames=[frame], lidar_origin_m=(0.0, 0.0, 2.0))


def reader_of(*scenes: SceneRecording) -> SyntheticReader:
    return SyntheticReader(list(scenes))
