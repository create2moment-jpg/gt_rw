"""On-demand reader of the original data, frame by frame: camera images, point clouds, calibration, labels and ego motion (no copy,
nothing written).

The reader of the card S4.1 scene view. It uses the same functions as the bundle export (``dataset.build``-side helpers:
``Catalog``, ``nearest``, ``camera_calibration``, ``camera_frame_entry``, ``lidar_keep``, ``load_points``), so what is shown is
what an exported bundle would contain. A frame is addressed by the recording's ``split_hash`` and the time of its label sample
(the frame clock of the sensor state store); every other stream contributes the sample nearest to that time within
``dataset.SYNC_WINDOW_NS``. GT config streams only (see ``dataset.py``). Plain results: this adapter imports nothing of the workbench
(the integration wraps them into the workbench's types).

Differences to an exported bundle, on purpose: the frame clock is the label time (the clock of the store, so every fact finds its
frame; the bundle uses the camera time, about 10 ms earlier), every labelled box is kept (the bundle drops boxes outside the
training range), and the per-point lidar time is not read. Point clouds are decoded by ``pcd_np`` when numpy and pyarrow are there.
"""
from __future__ import annotations

import bisect
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from . import dataset, pcd_np
from .export import LIDAR_FIELD_INFO, RADAR_FIELD_INFO, _field_spec, infer_radar_devices
from .paths import long_path, read_bytes

LIDAR_FIELDS = ("x", "y", "z", "intensity")
RADAR_TRIES = 5              # recordings of a radar generation that may lack radar points before the dataset counts as one without radar
RECORDING_CACHE = 3          # recordings whose sample lists stay in memory (the Delta tables themselves are cached by Catalog)


class SceneError(LookupError):
    """The recording, the frame or a sample is not in the data; the message says which."""


@dataclass
class _Stream:
    row: dict[str, Any]
    samples: list[dict[str, Any]]
    times: list[int]


@dataclass
class _Recording:
    row: dict[str, Any]
    streams: dict[str, _Stream]
    radar_stream: str
    frames: dict[int, dict[str, Any]] | None = None      # label time -> labels and ego motion (``_frames``)


class SceneReader:
    def __init__(self, data_root: str, split: str) -> None:
        self.layout = dataset.SplitLayout.resolve(data_root, split)
        self.catalog = dataset.Catalog(self.layout)
        self._lock = threading.Lock()
        self._by_key: dict[str, dict[str, Any]] | None = None
        self._cache: OrderedDict[str, _Recording] = OrderedDict()
        self._frame_lock = threading.Lock()

    def version(self) -> str:
        """Changes with every commit to a table of the split (stat of the log folders only)."""
        out = []
        for path in sorted(self.catalog.tables.values()):
            try:
                out.append(f"{os.stat(long_path(os.path.join(path, '_delta_log'))).st_mtime_ns:x}")
            except OSError:
                out.append("-")
        return ".".join(out)

    # ------------------------------------------------------------------------------------------------ recordings
    def recordings(self) -> dict[str, dict[str, Any]]:
        """``split_hash`` -> recording row (the key the sensor state store uses)."""
        with self._lock:
            if self._by_key is None:
                out: dict[str, dict[str, Any]] = {}
                for r in self.catalog.recordings():
                    k = r.get("split_hash")
                    if isinstance(k, str) and k and (k not in out or (dataset.label_stream_of(out[k]) is None and dataset.label_stream_of(r))):
                        out[k] = r                       # a multi-task dataset has a row per task: the one with labelled objects counts
                self._by_key = out
            return self._by_key

    def recording_list(self) -> list[dict[str, Any]]:
        """``{key, times, label_kind, radar}`` of every recording with labels, in the order of the catalog. ``times``: label times."""
        by_processor: dict[tuple[str, str, str], list[int]] = {}
        loaded: set[tuple[str, str]] = set()
        out = []
        for key, row in self.recordings().items():
            stream = dataset.label_stream_of(row)
            st = self.catalog.stream(row, stream) if stream else None
            if st is None:
                continue
            table = (st["sample_type"], st["sample_schema_hash"])
            if table not in loaded:                      # one pass over a sample table, whatever the number of recordings
                loaded.add(table)
                for s in self.catalog.rows("sample", *table):
                    by_processor.setdefault((*table, s["processor_hash"]), []).append(int(s["timestamp"]))
            times = sorted(by_processor.get((*table, st["processor_hash"]), []))
            if times:
                names = row.get("streams_info") or {}
                out.append({"key": key, "times": times, "label_kind": dataset.recording_label_type(row),
                            "radar": next((n for n in reversed(dataset.RADAR_STREAMS) if n in names), "").rpartition("_")[2]})
        return out

    def sensor_model(self) -> dict[str, Any]:
        """Classes, range, cameras and point sensors of the split (the ``model`` entry of an exported bundle). The radar fields and
        mounts come from the first recording of each radar generation that has radar points; the mounts are inferred from the points, not a calibration."""
        cams: dict[str, dict[str, Any]] = {}
        fields: list[str] = []
        devices: list[dict[str, Any]] = []
        seen: dict[str, int] = {}                            # per radar generation: recordings looked at; RADAR_TRIES = done
        for r in self.recording_list():
            if seen.get(r["radar"], 0) >= RADAR_TRIES:
                continue
            seen[r["radar"]] = seen.get(r["radar"], 0) + 1 if r["radar"] else RADAR_TRIES
            rec = self._recording(r["key"])
            for cid, s in dataset.CAMERAS:
                if s in rec.streams and cid not in cams:
                    c = dataset.camera_calibration(rec.streams[s].row)
                    cams[cid] = {"id": cid, "model": c["model"], "image_size": c["image_size"], "stream": c["stream"], "sensor_name": c["sensor_name"]}
            # the radar can start after the first label, or be missing in one recording: that must not hide it for the whole dataset
            times = r["times"] if r["radar"] else []
            tries = (self.points(r["key"], times[i], "radar") for i in sorted({0, len(times) // 2, len(times) - 1}) if times)
            pts = next((p for p in tries if p is not None), None)
            if pts is not None:
                seen[r["radar"]] = RADAR_TRIES
                fields += [f for f in pts["columns"] if f not in fields]
                x, y, role = (pts["columns"][n] for n in ("x", "y", "device_role"))
                devices += infer_radar_devices([float(v) for v in role], [float(v) for v in x], [float(v) for v in y], rec.row.get("vehicle_details"))
        lidar = {"id": "lidar", "kind": "lidar", "frame": "vehicle", "tensor": "s0.lidar.points", "source": dataset.LIDAR_STREAM,
                 "mount": [1.3, 0.0, 1.9], "fields": [_field_spec(f, LIDAR_FIELD_INFO) for f in LIDAR_FIELDS],
                 "notes": "reference lidar, ego-motion compensated; points in the vehicle frame"}
        radar = {"id": "radar", "kind": "radar", "frame": "vehicle", "tensor": "s0.radar.points", "source": "radar_combined",
                 "devices": devices, "fields": [_field_spec(f, RADAR_FIELD_INFO) for f in fields], "notes": "all radars of the recording in one cloud"}
        return {"classes": list(dataset.CLASSES), "bev_range": dataset.BEV_RANGE, "cameras": list(cams.values()),
                "sensors": [lidar, *([radar] if fields else []), *({"id": c, "kind": "camera", "frame": "vehicle", "camera_id": c, "fields": []} for c in cams)]}

    def _recording(self, key: str) -> _Recording:
        row = self.recordings().get(key)
        if row is None:
            raise SceneError("this recording is not in the dataset folder (is the dataset folder and split the one the store was built from?)")
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        names = row.get("streams_info") or {}
        radar = next((n for n in reversed(dataset.RADAR_STREAMS) if n in names), "")
        wanted = [s for _, s in dataset.CAMERAS] + [dataset.LIDAR_STREAM, dataset.label_stream_of(row) or dataset.LABEL_STREAM, dataset.ODOM_STREAM] + ([radar] if radar else [])
        streams: dict[str, _Stream] = {}
        for n in wanted:
            st = self.catalog.stream(row, n) if n in names else None
            if st is not None:
                smp = self.catalog.samples(st)
                streams[n] = _Stream(st, smp, [int(s["timestamp"]) for s in smp])
        rec = _Recording(row, streams, radar)
        with self._lock:
            self._cache[key] = rec
            while len(self._cache) > RECORDING_CACHE:
                self._cache.popitem(last=False)
        return rec

    def _pick(self, rec: _Recording, stream: str, t: int) -> dict[str, Any] | None:
        """The sample nearest to ``t`` within the link window; on a tie the earlier one (``dataset.nearest``)."""
        s = rec.streams.get(stream)
        if s is None or not s.times:
            return None
        i = bisect.bisect_left(s.times, t)
        near = [j for j in (i - 1, i) if 0 <= j < len(s.times)]
        best = min(near, key=lambda j: (abs(s.times[j] - t), s.times[j]))
        return s.samples[best] if abs(s.times[best] - t) <= dataset.SYNC_WINDOW_NS else None

    # ------------------------------------------------------------------------------------------------ one frame
    def camera_ids(self, key: str, t: int) -> list[str]:
        rec = self._recording(key)
        return [cid for cid, s in dataset.CAMERAS if self._pick(rec, s, t) is not None and s in rec.streams]

    def calibration(self, key: str, t: int) -> list[dict[str, Any]]:
        """``cameras`` entries of the frame (``dataset.camera_frame_entry``) with ``image`` None and ``offset_ms``."""
        rec = self._recording(key)
        out = []
        for cid, s in dataset.CAMERAS:
            smp = self._pick(rec, s, t)
            if smp is None or s not in rec.streams:
                continue
            entry = dataset.camera_frame_entry(cid, dataset.camera_calibration(rec.streams[s].row), smp, None)
            entry["offset_ms"] = (int(smp["timestamp"]) - t) / 1e6
            out.append(entry)
        return out

    def image(self, key: str, t: int, camera: str) -> bytes:
        rec = self._recording(key)
        stream = dict(dataset.CAMERAS).get(camera)
        smp = self._pick(rec, stream, t) if stream else None
        if smp is None:
            raise SceneError(f"no image of camera {camera!r} within {dataset.SYNC_WINDOW_NS // 1_000_000} ms of this frame")
        data = read_bytes(self.catalog.datum_path(smp["image"]))
        if data[:3] != b"\xff\xd8\xff":
            raise SceneError("the image file is not a JPEG")
        return data

    def points(self, key: str, t: int, sensor: str) -> dict[str, Any] | None:
        """``{"columns": {name: sequence}, "total": n, "cut": n, "offset_ms": ms, "kind": ...}`` or None (no sample).
        Lidar: x, y, z, intensity after the loader's cut; radar: every field of the cloud."""
        rec = self._recording(key)
        if sensor not in ("lidar", "radar"):
            raise SceneError(f"unknown point sensor {sensor!r} (use lidar or radar)")
        name = dataset.LIDAR_STREAM if sensor == "lidar" else rec.radar_stream
        smp = self._pick(rec, name, t) if name else None
        if smp is None:
            return None
        offset = (int(smp["timestamp"]) - t) / 1e6
        if pcd_np.available():
            fast = _fast_points(self.catalog.datum_path(smp["point_cloud"]), sensor)
            if fast is not None:
                return {"kind": sensor, **fast, "offset_ms": offset}
        cloud = dataset.load_points(self.catalog, smp)
        if sensor == "radar":
            return {"kind": "radar", "columns": {f: cloud.columns[f] for f in cloud.fields}, "total": cloud.num_points, "cut": 0, "offset_ms": offset}
        keep = dataset.lidar_keep(cloud)
        whole = len(keep) == cloud.num_points
        cols = {}
        for f in LIDAR_FIELDS:
            if f in cloud.columns:
                col = cloud.columns[f]
                cols[f] = col if whole else [col[i] for i in keep]
        return {"kind": "lidar", "columns": cols, "total": cloud.num_points, "cut": cloud.num_points - len(keep), "offset_ms": offset}

    # ------------------------------------------------------------------------------------------------ labels and ego motion
    def frame(self, key: str, t: int) -> dict[str, Any]:
        """The labels, the ego motion and the cameras of one frame, as an exported bundle has them (see the module notes)."""
        rec = self._recording(key)
        with self._frame_lock:                               # the small track numbers follow the whole recording: one pass, once
            if rec.frames is None:
                rec.frames = self._frames(rec)
        f = rec.frames.get(t)
        if f is None:
            raise SceneError("this recording has no labels at the time of this frame")
        dt = {n: round((int(s["timestamp"]) - t) / 1e6, 3) for n in rec.streams if (s := self._pick(rec, n, t)) is not None}
        return {**f, "cameras": self.calibration(key, t), "loomy": {"stream_dt_ms": dt, "radar_stream": rec.radar_stream}}

    def _frames(self, rec: _Recording) -> dict[int, dict[str, Any]]:
        labels = rec.streams.get(dataset.label_stream_of(rec.row) or "")
        manual = dataset.recording_label_type(rec.row) == "manual"
        tracks: dict[str, int] = {}
        first: list[list[float]] | None = None
        out: dict[int, dict[str, Any]] = {}
        for smp in labels.samples if labels else []:
            t = int(smp["timestamp"])
            res = dataset.parse_label(dataset.load_label(self.catalog, smp), manual=manual, track_ids=tracks, bev_filter=False)
            f: dict[str, Any] = {"gt": res.gt}
            odo = self._pick(rec, dataset.ODOM_STREAM, t)
            if odo is not None:
                v = dataset.odometry_values(odo)
                first = first if first is not None else _inverse(v["pose"])
                f["ego_pose"] = [[sum(a * b for a, b in zip(row, col, strict=True)) for col in zip(*v["pose"], strict=True)] for row in first]
                f["ego_motion"] = {"velocity": v["velocity"], "yaw_rate": v["angular_rates"][2], "angular_rates": v["angular_rates"],
                                   "speed": math.sqrt(sum(x * x for x in v["velocity"])), "source": "original odometry",
                                   "timestamp_ns": v["timestamp_ns"], "measurement_index": 0}
            out[t] = f
        return out


def _inverse(T: list[list[float]]) -> list[list[float]]:
    """Inverse of a rigid 4 x 4 pose."""
    R = [[T[j][i] for j in range(3)] for i in range(3)]
    return [[*R[i], -sum(R[i][k] * T[k][3] for k in range(3))] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def _fast_points(path: str, sensor: str) -> dict[str, Any] | None:
    """``columns`` (float32 arrays), ``total`` and ``cut`` of a cloud, None when the fast reader does not cover the file."""
    try:
        cols, n = pcd_np.read_columns(path, LIDAR_FIELDS if sensor == "lidar" else None)
    except NotImplementedError:
        return None
    if sensor == "radar":
        return {"columns": cols, "total": n, "cut": 0}
    np = pcd_np.np
    with np.errstate(invalid="ignore"):                      # the cut of ``dataset.lidar_keep`` (NaN and infinity fail the comparison)
        keep = (np.abs(cols["x"]) < dataset.LIDAR_XY_LIMIT) & (np.abs(cols["y"]) < dataset.LIDAR_XY_LIMIT)
    if not bool(keep.all()):
        cols = {f: c[keep] for f, c in cols.items()}
    cols = {f: c[:dataset.LIDAR_MAX_POINTS] for f, c in cols.items()}
    return {"columns": cols, "total": n, "cut": n - len(cols["x"])}
