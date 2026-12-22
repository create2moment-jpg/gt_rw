"""Shared test helpers: reading store tables and scenes with answers calculated by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.fs as pafs

import sensor_state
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


def table(store: Path | str, group: str, version: str | None = None) -> dict[str, list[Any]]:
    """All rows of one table of a dataset version, read through its manifest (never by a path pattern)."""
    from sensor_state import read_table

    return read_table(str(store), group, version).to_pydict()


def by_track(store: Path | str, group: str) -> dict[Any, dict[str, Any]]:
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


def reader_of(*scenes: SceneRecording, **kw: Any) -> SyntheticReader:
    return SyntheticReader(list(scenes), **kw)


class GuardedHandler(pafs.FileSystemHandler):
    """A filesystem (over a local folder) that is not local for the store: it records every call, forbids rename and
    copy (like object storage without them) and can fail the n-th writing call once (``fail_at``)."""

    WRITING = ("create_dir", "delete_dir", "delete_dir_contents", "delete_file", "open_output_stream",
               "open_append_stream")

    def __init__(self, fail_at: int | None = None) -> None:
        self.inner = pafs.LocalFileSystem()
        self.calls: list[str] = []
        self.fail_at = fail_at
        self.n = 0

    def _note(self, name: str) -> None:
        self.calls.append(name)
        if name in ("move", "copy_file"):
            raise AssertionError(f"{name} is not allowed on this filesystem")
        if name in self.WRITING:
            self.n += 1
            if self.n == self.fail_at:
                raise OSError(f"injected failure at writing call {self.n} ({name})")

    def get_type_name(self):
        return "guarded"

    def normalize_path(self, path):
        return path

    def equals(self, other):
        return other is self

    def get_file_info(self, paths):
        return self.inner.get_file_info(paths)

    def get_file_info_selector(self, selector):
        return self.inner.get_file_info(selector)

    def create_dir(self, path, recursive):
        self._note("create_dir")
        self.inner.create_dir(path, recursive=recursive)

    def delete_dir(self, path):
        self._note("delete_dir")
        self.inner.delete_dir(path)

    def delete_dir_contents(self, path, missing_dir_ok=False):
        self._note("delete_dir_contents")
        self.inner.delete_dir_contents(path, missing_dir_ok=missing_dir_ok)

    def delete_root_dir_contents(self):
        raise AssertionError("not allowed")

    def delete_file(self, path):
        self._note("delete_file")
        self.inner.delete_file(path)

    def move(self, src, dest):
        self._note("move")

    def copy_file(self, src, dest):
        self._note("copy_file")

    def open_input_stream(self, path):
        return self.inner.open_input_stream(path)

    def open_input_file(self, path):
        return self.inner.open_input_file(path)

    def open_output_stream(self, path, metadata):
        self._note("open_output_stream")
        return self.inner.open_output_stream(path, metadata=metadata)

    def open_append_stream(self, path, metadata):
        self._note("open_append_stream")
        return self.inner.open_append_stream(path, metadata=metadata)


def register_guarded(scheme: str, root: Path, handler: GuardedHandler):
    """Make ``<scheme>://anything`` mean the folder ``root`` seen through ``handler``."""
    from sensor_state.store import register_scheme

    register_scheme(scheme, lambda uri: (pafs.PyFileSystem(handler), Path(root).as_posix()))


def tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` (and its sibling work folders) with its bytes."""
    out = {}
    for base in (root, *root.parent.glob(root.name + ".*")):
        if base.is_dir():
            out.update({p.relative_to(root.parent).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()})
    return out


def manifest(store: Path | str, version: str | None = None) -> dict[str, Any]:
    """The manifest of a dataset version (the newest unless named), found through the catalog."""
    from sensor_state.store import open_existing, read_unit

    unit = read_unit(open_existing(str(store)), "dataset", version)
    assert unit is not None, "no finished dataset version"
    return unit[1]


def all_specs() -> dict[str, Any]:
    """Every fact group as the program sees it: the spine of the core plus the installed facts."""
    from sensor_state import facts
    from sensor_state.core import spine

    return {**facts.discover(), **spine.SPECS}

def numbered_scene(k: str, shift: float = 0.0):
    s = moving_scene() if int(k, 16) % 2 else lidar_scene()
    s.key = k * 64
    if shift:
        s.frames[0].labels[0] = box(1, (20.0 + shift, 0.0, 0.75))  # a corrected label: other content, same recording
    return s


DT = NS // 2  # 0.5 s between frames


def lane_scene(egos, tracks, key="9" * 64):
    """egos: (x, y, yaw) per frame or None. tracks: {track id or None: {frame: (world x, world y, world yaw)}}.
    Returns the recording and the list (frame, track) in label order, which is the row order of the tables."""
    frames, order = [], []
    for i, e in enumerate(egos):
        st = None if e is None else ego_at(*e)
        labels = []
        for tid, pos in tracks.items():
            if i in pos:
                wx, wy, wyaw = pos[i]
                ref = ego_at(*(e or (0.0, 0.0, 0.0)))
                c = ref.rotation.T @ (np.array([wx, wy, 0.0]) - ref.translation)
                labels.append(box(tid, (float(c[0]), float(c[1]), 0.0), yaw_rad=wyaw - (e or (0, 0, 0))[2],
                                  instance=f"i{tid}-{i}"))
                order.append((i, tid))
        frames.append(SceneFrame(NS + i * DT, labels, st))
    return SceneRecording(key=key, frames=frames), order


def rows_of_lane(tmp_path, rec, order, **kw):
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), **kw)
    assert res.exit_code == 0, res.problems
    path = by_track(tmp_path / "s", "object_path")
    rows = [{**r, **path[r["object_key"]]} for r in joined(tmp_path / "s", "object_motion")]  # speed and path values
    return dict(zip(order, rows, strict=True))


STRAIGHT = [(5.0 * i, 0.0, 0.0) for i in range(11)]  # ego drives along world x, 10 m/s, path 0..50 m


HIT_R = [(20.0, 0.0, -0.01, 5.0, 20.0, 1, 0.0)]  # one radar point inside the default box at (20, 0)
HIT_L = [(20.0, 0.0, 0.75)]


def history_frame(i, labels, radar="none", lidar="none", dt=NS // 2):
    """radar / lidar: 'none' sample without points, 'hit' one point in the box, None no sample at all."""
    r = None if radar is None else radar_points(HIT_R if radar == "hit" else [])
    li = None if lidar is None else lidar_points(HIT_L if lidar == "hit" else [])
    return SceneFrame(NS + i * dt, labels, ego_at(), r, li)


CUBE = (2.0, 2.0, 2.0)
OVR = ["facts.object_camera.samples_per_axis=4", "facts.object_visibility.samples_per_axis=4", "facts.object_camera_part.samples_per_axis=4"]
