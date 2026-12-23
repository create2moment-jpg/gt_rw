"""The `loomy` dataset reader: a local Loomy folder (Delta tables, JSON labels, PCD point clouds), read-only.

This is the only module that knows Loomy's names. It returns the reader-neutral records of ``sensor_state.core.model``
and never returns personal data: metadata is copied from an allow-list, the recording name and file names are not read.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from sensor_state.core.model import (
    Calibration,
    CameraCalibration,
    DatasetInfo,
    EgoState,
    FrameInfo,
    LabelBox,
    PointSet,
    RecordingInfo,
    RecordingMetadata,
    SceneSecond,
    SceneSeconds,
)
from sensor_state.core.spec import LinkConfig

from sensor_state_loomy import pcd
from sensor_state_loomy.catalog import Catalog
from sensor_state_loomy.paths import read_bytes

VERSION = "2"
CAMERA_TARGETS = ("image_fc1_l2_cnn_wide_v03_a", "image_fc1_l1_wide_v03_a", "image_tv_front_l0_label_v01_a")
# Cameras with a rectified image and its calibration (the names gt_rw uses for the same streams).
CAMERA_STREAMS = (("fc1", "image_fc1_l1_wide_v03_a"), ("tv_front", "image_tv_front_l0_label_v01_a"),
                  ("tv_left", "image_tv_left_l0_label_v01_a"), ("tv_rear", "image_tv_rear_l0_label_v01_a"),
                  ("tv_right", "image_tv_right_l0_label_v01_a"))
_CAMERA_MODELS = {"cylinder": "cylinder", "deformed_cylinder": "deformed_cylinder", "pinhole": "pinhole"}
# sensor axes of the dataset (x forward, y left, z up) -> camera axes (x right, y down, z forward), as columns
_SENSOR_FROM_CAMERA = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
LIDAR_STREAM = "lidar_motion_compensated_ref_center"
RADAR_STREAMS = (("gen7", "radar_combined_gen7"), ("gen5", "radar_combined_gen5"))  # gen7 wins when both exist
ODOMETRY_STREAM = "gt_odometry"
# Streams with labelled objects -> the task name of their intervals. The first one a dataset has is the one to use.
LABEL_TASKS = {"label_dyo_ground_truth": "dyo_ground_truth", "label_dyo": "dyo"}
SCENE_STREAM = "scene_metadata"  # one sample per second, times are Unix (the frames are on TAI)
# Fields of a scene sample that are read (scene_map field -> name of the fact). Everything else, above all the position, street and
# city of the same sample, is never read.
_SCENE_FLAGS = {"on_highway": "is_highway", "on_ramp": "is_ramp", "in_tunnel": "is_tunnel", "at_intersection": "is_intersection",
                "on_roundabout": "is_roundabout"}
_MIN_SIZE_M = 0.05
_HASH = re.compile(r"^[0-9a-f]{64}$")
_LIDAR_FIELDS = {"x_m": "x", "y_m": "y", "z_m": "z"}
_RADAR_FIELDS = {"x_m": "x", "y_m": "y", "z_m": "z", "dt_s": "delta_t", "rcs_dbsm": "rcs",
                 "snr": "signal_to_noise_ratio", "sensor_id": "device_role", "radial_speed_m_s": "radial_velocity_over_ground"}
# Metadata that is copied (everything else, e.g. place, street, vehicle, file names, is never read).
_MAP_KEYS = ("has_lane_change", "has_traffic_signal", "has_traffic_signs", "has_traffic_signs_row", "has_traffic_signs_sl",
             "has_transition_area", "is_railway", "has_limited_access", "has_public_access",
             "is_bridge", "is_building", "is_controlled_access", "is_highway", "is_multi_digitized",
             "is_one_way", "is_parking_area", "is_paved", "is_pedestrian", "is_priority_road", "is_private", "is_ramp",
             "is_rural", "is_urban", "road_divider", "road_functional_class", "road_lane_count", "lane_widths",
             "overpass_underpass")
_EGO_KEYS = ("accel_long_avg", "accel_long_min", "accel_long_max", "accel_lat_avg", "accel_lat_min", "accel_lat_max",
             "yaw_rate_avg", "yaw_rate_min", "yaw_rate_max", "steering_angle_avg", "steering_angle_min",
             "steering_angle_max", "speed_avg", "speed_min", "speed_max", "direction")


def _own_ids(boxes: list[LabelBox]) -> tuple[list[LabelBox], int, int]:
    """Labels of one frame, each with an id of its own: (labels, exact copies dropped, labels that shared an id). Two different boxes with one id
    (several ignore regions of one track, a labelling slip) are both real: the first keeps the id and the track, the next ones are named
    ``<id>#2``, ``#3`` and have no track, because a track cannot be in two places at once."""
    seen: dict[tuple[str, str], list[LabelBox]] = {}
    out: list[LabelBox] = []
    twice = shared = 0
    for b in boxes:
        name = str(b.track_id if b.track_id is not None else b.instance_id)
        same = seen.setdefault((b.kind, name), [])
        if any(replace(b, instance_id=o.instance_id) == o for o in same):
            twice += 1
            continue
        same.append(b)
        if len(same) > 1:
            shared += 1
            b = replace(b, track_id=None, instance_id=f"{name}#{len(same)}")
        out.append(b)
    return out, twice, shared


def _safe(v: Any) -> Any:
    """JSON-safe copy: NaN and infinity become None."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, list | tuple):
        return [_safe(x) for x in v]
    return v


def _quat_matrix(q: dict[str, float]) -> np.ndarray:
    x, y, z, w = (float(q[k]) for k in ("x", "y", "z", "w"))
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class _Frame:
    time_ns: int
    labelled: bool
    camera: dict[str, Any] | None
    label: dict[str, Any] | None
    samples: dict[str, dict[str, Any] | None]  # radar, lidar, ego


@dataclass
class _Recording:
    row: dict[str, Any]
    frames: list[_Frame]
    lidar_origin: tuple[float, float, float] | None


def _file(sample: dict[str, Any] | None, field: str) -> tuple[Any, ...] | None:
    """Time and content of the file of a sample: its digest; without one everything the catalogue says about the file."""
    if sample is None:
        return None
    datum = sample[field]
    return int(sample["timestamp"]), datum.get("data_type"), datum.get("digest") or json.dumps(datum, sort_keys=True, default=str)


def _nearest(times: np.ndarray, t: int, window_ns: int) -> int | None:
    """Index of the sample nearest to t within the window; on a tie the earlier one."""
    if times.size == 0:
        return None
    i = int(np.searchsorted(times, t))
    cands = [j for j in (i - 1, i) if 0 <= j < times.size]
    best = min(cands, key=lambda j: (abs(int(times[j]) - t), int(times[j])))
    return best if abs(int(times[best]) - t) <= window_ns else None


def _camera(row: dict[str, Any]) -> CameraCalibration | None:
    """Calibration of one rectified camera stream; None when it is incomplete or its model is not known (unknown, not
    guessed). Pose: the calibration of the rectified image, the refined one first."""
    for prefix in ("xcalib_rectified", "rectified", "syscal"):
        q, t = row.get(prefix + "_rotation"), row.get(prefix + "_translation")
        if q and t:
            break
    else:
        return None
    intr = json.loads(row["rectified_intrinsics"]) if row.get("rectified_intrinsics") else {}
    model = _CAMERA_MODELS.get(intr.get("model_type", ""))
    if model is None:
        return None
    f, c, size = intr["focal_length"], intr["principal_point"], intr["size"]
    return CameraCalibration((int(size["width"]), int(size["height"])), (float(f["x"]), float(f["y"])),
                             (float(c["x"]), float(c["y"])), _quat_matrix(q) @ _SENSOR_FROM_CAMERA,
                             np.array([t["x"], t["y"], t["z"]], dtype=float), model,
                             math.radians(float(intr.get("cut_angle_lower") or 0.0)) if model == "deformed_cylinder" else 0.0)


class LoomyReader:
    scene_stream_name = SCENE_STREAM  # for the doctor: is the stream there (see ``streams``)

    def __init__(self, data: str, split: str, link: LinkConfig, label_stream: str = "label_dyo_ground_truth",
                 task: str = "dyo_ground_truth", dataset_name: str = "", catalog_name: str = "",
                 catalog_version: int = 0, lake_dir: str = "", path_map: str = "") -> None:
        self._cat = Catalog(data, split, catalog_name, catalog_version, lake_dir, path_map)
        self._split = split
        self._label_stream = label_stream
        self._task = task = LABEL_TASKS.get(label_stream, task) if task in LABEL_TASKS.values() else task  # the task that belongs to the stream
        self._dataset_name = dataset_name or f"{task}_{split}"
        self._window = int(link.max_offset_ms * 1e6)
        self._rows = self._cat.recordings()
        self._by_key: dict[str, dict[str, Any]] = {}
        for i, r in enumerate(self._rows):
            key = r.get("split_hash")
            if not isinstance(key, str) or not _HASH.match(key):
                raise ValueError(f"recording number {i} has no valid split hash and is refused")
            if key not in self._by_key or (not self._labelled(self._by_key[key]) and self._labelled(r)):
                self._by_key[key] = r  # a multi-task dataset has a row per task for the same drive: the one with object labels counts
        # rows without object labels count once per drive; two labelled rows with one key stay and are reported by recordings()
        self._rows = [r for r in self._rows if self._labelled(r) or r is self._by_key[r["split_hash"]]]
        self._cache: OrderedDict[str, _Recording] = OrderedDict()
        self._issues: dict[tuple[str, int], tuple[int, int, int, int]] = {}  # (recording, frame) -> (left out, size raised, same label twice, shared id)

    # -- reader interface --------------------------------------------------------------------------------------
    def describe(self) -> DatasetInfo:
        digest = hashlib.sha256()
        for r in self._rows:
            digest.update(f"{r.get('split_hash')}|{r.get('recording_hash')}\n".encode())
        digest.update(self._cat.fingerprint().encode())  # new table versions (e.g. corrected labels) change the version
        return DatasetInfo(self._dataset_name, digest.hexdigest()[:16], "loomy", VERSION,
                           ("camera", "radar", "lidar", "ego"), label_set=self._label_set(), frame_clock=self._label_stream)

    def _label_set(self) -> str:
        """Label stream and the version of its processor; ``mixed`` when the recordings differ."""
        versions = {str((r.get("streams_info") or {}).get(self._label_stream, {}).get("processor_hash", ""))[:8]
                    for r in self._rows}
        return f"{self._label_stream}:{versions.pop() if len(versions) == 1 else 'mixed'}"

    def fingerprint(self, recording_key: str) -> str:
        """Content of one recording: its catalogue row and the samples (with their content digests) of every stream read."""
        rec = self._load(recording_key)
        digest = hashlib.sha256(json.dumps(rec.row, sort_keys=True, default=str).encode())
        for name, cam in sorted(self.calibration(recording_key).cameras.items()):
            digest.update(repr((name, cam.image_size_px, cam.focal_px, cam.principal_px, cam.rotation.tolist(),
                                cam.translation.tolist(), cam.model, cam.cut_angle_rad)).encode())
        for f in rec.frames:
            digest.update(json.dumps([f.time_ns, f.label, f.camera, f.samples], sort_keys=True, default=str).encode())
        if SCENE_STREAM in (rec.row.get("streams_info") or {}):  # only when there is a stream: other fingerprints stay as they were
            try:
                digest.update(repr(self.scene_seconds(recording_key)).encode())
            except Exception:  # the build reports it; the fingerprint must not stop the recording
                digest.update(b"scene-unreadable")
        return digest.hexdigest()[:32]

    def content_fingerprint(self, recording_key: str) -> str:
        """What the facts read of the recording and nothing else: the records this reader returns, and for labels and point clouds the
        digest of the file. Unlike ``fingerprint`` it has no bookkeeping of the catalogue (creation date, commit, partition, stored
        path), which is new for every recording when a dataset version is written again; and it has the lidar position and the image times."""
        rec = self._load(recording_key)
        info, meta = self._info(rec.row), self.metadata(recording_key)
        digest = hashlib.sha256(repr((info.label_kind, info.radar_generation, rec.lidar_origin)).encode())
        digest.update(json.dumps([dict(meta.fields), dict(meta.extra)], sort_keys=True, default=str).encode())
        for name, cam in sorted(self.calibration(recording_key).cameras.items()):
            digest.update(repr((name, cam.image_size_px, cam.focal_px, cam.principal_px, cam.rotation.tolist(),
                                cam.translation.tolist(), cam.model, cam.cut_angle_rad)).encode())
        for f in rec.frames:
            sample = f.samples["ego"]
            ego = self._ego(sample)
            digest.update(repr((f.time_ns, f.labelled, _file(f.label, "annotation"), f.camera and int(f.camera["timestamp"]),
                                _file(f.samples["radar"], "point_cloud"), _file(f.samples["lidar"], "point_cloud"),
                                sample and ego and (int(sample["timestamp"]), ego.speed_m_s, ego.accel_m_s2, ego.yaw_rate_deg_s,
                                         ego.rotation.tolist(), ego.translation.tolist()))).encode())
        for read in (self.scene_seconds, self.camera_offsets):
            try:
                digest.update(repr(read(recording_key)).encode())
            except Exception:  # the build reports it; the fingerprint must not stop the recording
                digest.update(b"unreadable")
        return digest.hexdigest()[:32]

    def recordings(self) -> list[RecordingInfo]:
        return [self._info(r) for r in self._rows]

    def _info(self, r: dict[str, Any]) -> RecordingInfo:
        kind = next((iv.get("task_info") for iv in r.get("intervals") or [] if iv.get("task") == self._task), None)
        gen = next((g for g, s in RADAR_STREAMS if s in (r.get("streams_info") or {})), None)
        return RecordingInfo(r["split_hash"], kind, gen)

    def _labelled(self, row: dict[str, Any]) -> bool:
        return self._label_stream in (row.get("streams_info") or {})

    def labelled_recordings(self) -> dict[str, list[str]]:
        """Label stream of objects -> keys of the recordings that have it (by time), for every stream of ``LABEL_TASKS`` (for the drivers: which
        stream to use, and which recordings of a multi-task dataset have labelled objects at all). A recording that has the stream but does
        not belong to the task (``tasks``, when the dataset has that list) is left out: the project never evaluates it."""
        rows = self._cat.recordings()

        def owned(row: dict[str, Any], task: str) -> bool:
            return row.get("tasks") is None or task in row["tasks"]

        return {s: list(dict.fromkeys(r["split_hash"] for r in rows if s in (r.get("streams_info") or {}) and owned(r, task)))
                for s, task in LABEL_TASKS.items()}

    def streams(self) -> dict[str, int]:
        """Stream name -> number of recordings that have it (for ``doctor`` and the trial: is the label stream there, is
        ``scene_metadata``?). Names of streams only; nothing that identifies a recording."""
        counts: dict[str, int] = {}
        for r in self._rows:
            for name in (r.get("streams_info") or {}):
                counts[str(name)] = counts.get(str(name), 0) + 1
        return counts

    def metadata(self, recording_key: str) -> RecordingMetadata:
        r = self._by_key[recording_key]
        weather, mp, ego = r.get("weather") or {}, r.get("map") or {}, r.get("ego") or {}
        units = mp.get("road_speed_unit") or []
        fields = {
            "time_of_day": r.get("time_of_day") or [],
            "precipitation": weather.get("precipitation") or [],
            "sky": weather.get("sky") or [],
            "atmosphere": weather.get("atmospheric_condition") or [],
            "road_type": mp.get("road_type") or [],
            "speed_limit_kmh": (mp.get("road_speed_limit") or []) if units and all(u == "km/h" for u in units) else [],
            "is_tunnel": mp.get("is_tunnel") or [],
            "is_intersection": mp.get("is_intersection") or [],
            "is_roundabout": mp.get("is_roundabout") or [],
        }
        extra: dict[str, Any] = {
            "map": {k: _safe(mp[k]) for k in _MAP_KEYS if k in mp},
            "ego": {k.replace("_lat_", "_lateral_"): _safe(ego[k]) for k in _EGO_KEYS if k in ego},
        }
        if mp.get("geo_iso_country_code_alpha2"):
            extra["country_code"] = _safe(mp["geo_iso_country_code_alpha2"])  # a country is allowed, nothing finer
        return RecordingMetadata(fields, extra)

    def scene_seconds(self, recording_key: str) -> SceneSeconds | None:
        """The scene stream of the recording (one row per second), allowed fields only: flags, road type and the ego speed (the speed
        only to check the clock). None when the recording has no such stream. The times are Unix, the frames are on another clock, so
        ``same_clock`` is False and the fact finds the shift."""
        row = self._by_key[recording_key]
        if SCENE_STREAM not in (row.get("streams_info") or {}):
            return None
        stream = self._cat.stream(row, SCENE_STREAM)
        if stream is None:
            return None
        out = []
        for s in self._cat.samples(stream):
            mp = s.get("scene_map") or {}
            flags = {k: (mp.get(v) if isinstance(mp.get(v), bool) else None) for k, v in _SCENE_FLAGS.items()}
            road = mp.get("road_type")
            speed = (s.get("ego") or {}).get("speed")
            out.append(SceneSecond(int(s["timestamp"]), road_type=road if isinstance(road, str) else None,
                                   ego_speed=float(speed) if isinstance(speed, int | float) and math.isfinite(speed) else None, **flags))
        return SceneSeconds(tuple(out), same_clock=False)

    def calibration(self, recording_key: str) -> Calibration:
        rec = self._load(recording_key)
        names = rec.row.get("streams_info") or {}
        cams = {}
        for name, stream in CAMERA_STREAMS:
            row = self._cat.stream(rec.row, stream) if stream in names else None
            cam = _camera(row) if row else None
            if cam is not None:
                cams[name] = cam
        return Calibration(rec.lidar_origin, cams)

    def camera_offsets(self, recording_key: str) -> dict[str, list[float | None]]:
        """Per camera stream of the recording: image time minus frame time in ms for each frame, None = no image within the window. From
        the sample times only; no image is opened. (Not part of ``fingerprint``: that would compute every other fact again.)"""
        rec = self._load(recording_key)
        names = rec.row.get("streams_info") or {}
        out: dict[str, list[float | None]] = {}
        for name, stream_name in CAMERA_STREAMS:
            stream = self._cat.stream(rec.row, stream_name) if stream_name in names else None
            if stream is None:
                continue
            times = self._cat.sample_times(stream)
            near = [_nearest(times, f.time_ns, self._window) for f in rec.frames]
            out[name] = [None if i is None else (int(times[i]) - f.time_ns) / 1e6 for i, f in zip(near, rec.frames, strict=True)]
        return out

    def frames(self, recording_key: str) -> list[FrameInfo]:
        rec = self._load(recording_key)
        out = []
        for i, f in enumerate(rec.frames):
            offsets: dict[str, float | None] = {
                "camera": None if f.camera is None else (int(f.camera["timestamp"]) - f.time_ns) / 1e6
            }
            for sensor, s in f.samples.items():
                offsets[sensor] = None if s is None else (int(s["timestamp"]) - f.time_ns) / 1e6
            n = {s: None if (d := f.samples[s]) is None else pcd.count_points(str(self._cat.datum_path(d["point_cloud"])))
                 for s in ("radar", "lidar")}
            out.append(FrameInfo(i, f.time_ns, f.labelled, offsets, self._ego(f.samples["ego"]), n))
        return out

    def labels(self, recording_key: str, frame_index: int) -> list[LabelBox]:
        f = self._load(recording_key).frames[frame_index]
        if f.label is None:
            return []
        doc = json.loads(read_bytes(self._cat.datum_path(f.label["annotation"])).decode("utf-8"))
        return self._boxes(doc, recording_key, frame_index)

    def _boxes(self, doc: dict[str, Any], recording_key: str, frame_index: int) -> list[LabelBox]:
        o = doc.get("common_world_annotation_object") or {}
        out: list[LabelBox] = []
        left_out = raised = 0
        for kind, key in (("object", "boxes3d"), ("ignore", "ignore_regions")):
            for n, b in enumerate(o.get(key) or []):
                box = self._box(b, kind, n)
                if box is None:
                    left_out += 1  # no matrix or no dimensions: the box cannot be placed
                else:
                    out.append(box)
                    raised += any(abs(float(d)) < _MIN_SIZE_M for d in b["dimensions"][:3])
        out, twice, shared = _own_ids(out)
        self._issues[(recording_key, frame_index)] = (left_out, raised, twice, shared)  # per frame: reading twice does not count twice
        return out

    def data_issues(self, recording_key: str) -> list[tuple[str, str]]:
        """Labels left out and sizes raised in the frames read so far (reported by the build as problems)."""
        left_out, raised, twice, shared = (sum(v[i] for k, v in self._issues.items() if k[0] == recording_key) for i in range(4))
        out = []
        if left_out:
            out.append(("LABELS_LEFT_OUT", f"{left_out} label(s) have no position matrix or no dimensions and are not in the tables"))
        if raised:
            out.append(("LABEL_SIZE_RAISED", f"{raised} label(s) have a side shorter than {_MIN_SIZE_M} m; it was set to {_MIN_SIZE_M} m"))
        if twice:
            out.append(("LABEL_TWICE", f"{twice} label(s) are in their frame twice, exactly alike; one of each is kept"))
        if shared:
            out.append(("LABEL_ID_SHARED", f"{shared} label(s) have the id of another label of their frame; they are kept, with an id of their own and without the track"))
        return out

    def points(self, recording_key: str, frame_index: int, sensor: str) -> PointSet | None:
        f = self._load(recording_key).frames[frame_index]
        s = f.samples.get(sensor) if sensor in ("radar", "lidar") else None
        if s is None:
            return None
        fields = _LIDAR_FIELDS if sensor == "lidar" else _RADAR_FIELDS
        cloud = pcd.read_pcd(str(self._cat.datum_path(s["point_cloud"])), list(fields.values()))  # only these columns
        return PointSet({k: cloud.columns[v].astype(np.float64) for k, v in fields.items()})

    # -- internals ---------------------------------------------------------------------------------------------
    @staticmethod
    def _ego(s: dict[str, Any] | None) -> EgoState | None:
        if s is None:
            return None
        v, a, acc = s["ego_velocity"], s["ego_angular_rate"], s["ego_acceleration"]
        t = s["ego_translation"]
        return EgoState(math.hypot(v["x"], v["y"]), float(acc["x"]), math.degrees(a["z"]), _quat_matrix(s["ego_rotation"]),
                        np.array([t["x"], t["y"], t["z"]], dtype=float))

    @staticmethod
    def _box(b: dict[str, Any], kind: str, n: int) -> LabelBox | None:
        m = (b.get("iso_vehicle_T_iso_box") or {}).get("internal_matrix")
        if not m or not b.get("dimensions"):
            return None
        vel = b.get("velocity")
        tid = b.get("per_sequence_track_id")
        return LabelBox(
            kind=kind,
            label_class=b.get("label"),
            source_class=b.get("source_label"),
            instance_id=str(b["instance_id"]) if b.get("instance_id") is not None else f"{kind}-{n}",
            track_id=int(tid) if tid is not None else None,
            center=(float(m[0][3]), float(m[1][3]), float(m[2][3])),
            size=tuple(max(abs(float(d)), _MIN_SIZE_M) for d in b["dimensions"][:3]),  # type: ignore[arg-type]
            yaw_rad=math.atan2(float(m[1][0]), float(m[0][0])),
            velocity=(float(vel[0]), float(vel[1])) if isinstance(vel, list) and len(vel) >= 2 else None,
            occlusion=b.get("occlusion"),
            truncation=b.get("truncation"),
            brake_light=b.get("brake_light_status"),
            turn_left=b.get("left_turn_signal_appearance"),
            turn_right=b.get("right_turn_signal_appearance"),
        )

    def _load(self, key: str) -> _Recording:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        row = self._by_key[key]
        names = row.get("streams_info") or {}
        radar = next((s for _, s in RADAR_STREAMS if s in names), None)
        stream = {n: self._cat.stream(row, n) for n in (self._label_stream, LIDAR_STREAM, ODOMETRY_STREAM, radar) if n and n in names}
        target = next((t for t in CAMERA_TARGETS if t in names), None)
        cam_stream = self._cat.stream(row, target) if target else None
        samples = {n: self._cat.samples(s) for n, s in stream.items() if s}
        times = {n: np.array([int(x["timestamp"]) for x in v], dtype=np.int64) for n, v in samples.items()}
        cam = self._cat.samples(cam_stream) if cam_stream else []
        cam_t = np.array([int(x["timestamp"]) for x in cam], dtype=np.int64)

        def pick(name: str | None, t: int) -> dict[str, Any] | None:
            i = _nearest(times[name], t, self._window) if name in times else None
            return None if i is None else samples[name][i]

        frames: list[_Frame] = []
        label_t = times.get(self._label_stream, np.array([], dtype=np.int64))
        for t, lab in zip(label_t.tolist(), samples.get(self._label_stream, []), strict=True):
            ci = _nearest(cam_t, t, self._window)
            frames.append(_Frame(t, True, None if ci is None else cam[ci], lab, {}))
        frames.sort(key=lambda f: f.time_ns)
        for f in frames:
            f.samples = {"radar": pick(radar, f.time_ns), "lidar": pick(LIDAR_STREAM, f.time_ns),
                         "ego": pick(ODOMETRY_STREAM, f.time_ns)}
        lid = stream.get(LIDAR_STREAM) or {}
        tr = lid.get("rectified_translation") or lid.get("syscal_translation")
        origin = (float(tr["x"]), float(tr["y"]), float(tr["z"])) if tr else None
        rec = _Recording(row, frames, origin)
        self._cache[key] = rec
        while len(self._cache) > 2:
            self._cache.popitem(last=False)
        return rec
