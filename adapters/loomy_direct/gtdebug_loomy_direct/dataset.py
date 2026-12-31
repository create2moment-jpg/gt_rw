"""Loomy DYO ground-truth test data, read directly (no Loomy runtime): recordings, streams, samples and GT frames.

GT ONLY: the stream selection below is the lidar GT config's (5 cameras + reference lidar + radar + label_dyo_ground_truth,
"5v5r1l"). It is not the 1v5r selection (1 camera + 5 radars, no lidar); ``export.check_config_name`` refuses other configs.

Every interpretation below cites the reference (read-only; R = the reference checkout configured in config/reference_project.toml).
The full list with discussion is features/real_test_data.md.

Joins
- recording -> stream: ``recording.streams_info[name] = {stream_type, schema_hash, processor_hash}``; the stream row
  is the one in table ``stream_<stream_type>_<schema_hash>`` with that ``processor_hash``
  (R/loomy/src/loomy/meta_data_indices/parquet_meta_data_index.py:312-331).
- stream -> samples: table ``sample_<stream.sample_type>_<stream.sample_schema_hash>`` rows with
  ``processor_hash == stream.processor_hash`` (R/loomy/src/loomy/core/catalogs/query_types.py:35-44), sorted by
  timestamp (strictly increasing per stream, R/loomy/src/loomy/core/stream.py ``add_sample``).
- datum -> file: ``<split_root>/data_lake/<digest>.<ext>`` (R/loomy/src/loomy/data_lakes/filesystem_data_lake.py:60,90).

Frames (GT config, 5 cameras + reference lidar + radar, "5v5r1l")
- target stream: first of IMAGE_FC1_L2_CNN_WIDE_V03_A / IMAGE_FC1_L1_WIDE_V03_A / IMAGE_TV_FRONT_L0_LABEL_V01_A that
  the config requests (R/xtorch_common/src/xtorch_common/datasets/loomy/multimodal_dataset.py:1322-1331) ->
  ``image_fc1_l1_wide_v03_a``; one frame per target sample.
- every other stream: nearest sample within +-50 ms (config/data_module.py:82), ties -> previous sample
  (R/loomy/src/loomy/core/basic_elements/synchronization.py:215-226).
- a frame needs labels + all 5 images + lidar + radar + odometry (multimodal_dataset.py:1107-1140, 1252-1281).
- legacy stream aliases are mapped to the stored names (datasets/loomy/definitions.py:99-109): image_fc1 ->
  image_fc1_l1_wide_v03_a, image_tv_X -> image_tv_X_l0_label_v01_a, lidar_motion_compensated_center ->
  lidar_motion_compensated_ref_center, radar -> radar_combined_gen7 if present else _gen5
  (multimodal_dataset.py:660-688).
- recordings per usage: label types ``intervals[].task_info`` per usage (GT config data_filters.py:26-33, 323-354):
  test -> manual only; train / val / calibration / visu / quantization_check -> manual + auto. ``tiny_test``
  (Usage.TINY_VAL, datasets/loomy/definitions.py:95) is not listed there; we keep manual + auto (documented).
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from . import delta, pcd
from .paths import is_dir, lexists, listdir, read_bytes, resolve_link

TABLE_RE = re.compile(r"^(recording|sample|stream)_([A-Za-z0-9]+)_([0-9a-f]{64})$")
EXT = {"JpegImageData": "jpeg", "PngImageData": "png", "PointCloudData": "pcd", "JsonData": "json"}

# GT config camera order: CAMERA_TV = [front, left, right, rear] (datasets/loomy/config/input.py:67-89), then FC1
# (input.py:102-118); stored names via TRIFOCAL_V03_MAPPING (datasets/loomy/definitions.py:99-109).
CAMERAS: tuple[tuple[str, str], ...] = (
    ("tv_front", "image_tv_front_l0_label_v01_a"),
    ("tv_left", "image_tv_left_l0_label_v01_a"),
    ("tv_right", "image_tv_right_l0_label_v01_a"),
    ("tv_rear", "image_tv_rear_l0_label_v01_a"),
    ("fc1", "image_fc1_l1_wide_v03_a"),
)
# The three crops of the front camera that a trifocal model gets. Only to look at: a recording without them stays complete, and an export has none.
FC1_VIEWS: tuple[tuple[str, str], ...] = (
    ("fc1_wide", "image_fc1_l2_cnn_wide_v03_a"),
    ("fc1_mid", "image_fc1_l1_cnn_mid_v03_a"),
    ("fc1_far", "image_fc1_l0_cnn_far_v03_a"),
)
TARGET_CANDIDATES = ("image_fc1_l2_cnn_wide_v03_a", "image_fc1_l1_wide_v03_a", "image_tv_front_l0_label_v01_a")
LIDAR_STREAM = "lidar_motion_compensated_ref_center"
RADAR_STREAMS = ("radar_combined_gen5", "radar_combined_gen7")  # gen7 wins when both exist
ODOM_STREAM = "gt_odometry"
LABEL_STREAM = "label_dyo_ground_truth"
# Every stream with labelled objects -> the task name of its intervals (the release dataset uses label_dyo); the first one present counts.
LABEL_TASKS = {LABEL_STREAM: "dyo_ground_truth", "label_dyo": "dyo"}
SYNC_WINDOW_NS = 50_000_000

# 5-class label set boxes_generic_extended_vru_veh_only_5class 1.0.2 (combined/definitions.py:16,23-27); parent
# order Label, PassengerCar, LargeVehicle, RidableVehicle, Pedestrian (multimodal/common/data/dyo_label_utils.py:16-
# 32, the model shifts ids so PassengerCar = 0). Animal's id lives in the external label_set package: appended last.
CLASSES: tuple[str, ...] = ("PassengerCar", "LargeVehicle", "RidableVehicle", "Pedestrian", "Animal")
LABEL_TYPES_PER_SPLIT = {"test": ("manual",), "train": ("manual", "auto"), "val": ("manual", "auto"),
                         "calibration": ("manual", "auto"), "visu": ("manual", "auto"),
                         "quantization_check": ("manual", "auto"), "tiny_test": ("manual", "auto")}
# GROUND_TRUTH_BEV_LAYOUT (multimodal/configs/geometry.py:124-131): boxes whose centre is outside are dropped by the
# loader (datasets/common/bev_box3d_loader.py:467-477); at most 250 boxes (tasks/sparse_detection/definitions.py:30)
BEV_RANGE = {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]}
MAX_BOX_COUNT = 250
MIN_DIMENSION = 0.05  # bev_box3d_loader.py:49,463-464
# lidar loader: |x|, |y| < MAX_POINT_CLOUD_DEPTH + 4 = 304 m, first 460800 points (alliance/loader/lidar.py:237-252)
LIDAR_XY_LIMIT = 304.0
LIDAR_MAX_POINTS = 460_800
RADAR_MAX_POINTS = 100_000  # alliance/loader/radar.py:136-171


class DatasetError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------------------------


def quat_to_matrix(x: float, y: float, z: float, w: float) -> list[list[float]]:
    """Active rotation of a unit quaternion given scalar-last (x, y, z, w), as scipy ``from_quat``
    (schema/types/pose.py:15; ada/processors/lidar_processor.py:56-60)."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        raise DatasetError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


# ISO camera axes (x forward, y left, z up) -> workbench / OpenCV camera axes (x right, y down, z forward):
# columns are the CV axes expressed in ISO camera coordinates (the model multiplies by Camera.ISO_T_CV,
# common/multiview.py:204-220).
ISO_T_CV = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]


def matmul3(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def pose4(rot: dict, trans: dict) -> list[list[float]]:
    R = quat_to_matrix(rot["x"], rot["y"], rot["z"], rot["w"])
    t = [trans["x"], trans["y"], trans["z"]]
    return [[*R[0], t[0]], [*R[1], t[1]], [*R[2], t[2]], [0.0, 0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------------------------------------------


def _dataset_folder(parent: str, split: str) -> str:
    """The folder ``<name>_<split>_v<N>`` to read: ``dyo_ground_truth_<split>_v1`` when it is there, else the newest version of the
    only dataset name; several names are refused (nothing is guessed)."""
    first = f"dyo_ground_truth_{split}_v1"
    if lexists(os.path.join(parent, first)):
        return first
    found: dict[str, int] = {}
    for name in listdir(parent) if is_dir(parent) else []:
        m = re.match(rf"^(.+)_{re.escape(split)}_v(\d+)$", name)
        if m:
            found[m.group(1)] = max(int(m.group(2)), found.get(m.group(1), 0))
    if len(found) != 1:
        raise DatasetError(f"no dataset folder for split '{split}'" if not found else f"several datasets for split '{split}': {', '.join(sorted(found))}")
    name, version = next(iter(found.items()))
    return f"{name}_{split}_v{version}"


@dataclass
class SplitLayout:
    data_root: str
    split: str
    split_root: str
    dataset_dir: str
    data_lake: str
    notes: list[str] = field(default_factory=list)

    @classmethod
    def resolve(cls, data_root: str, split: str) -> SplitLayout:
        notes = []
        raw = os.path.join(data_root, split)
        split_root = str(resolve_link(raw))
        if os.path.normcase(os.path.abspath(split_root)) != os.path.normcase(os.path.abspath(raw)):
            notes.append(f"split '{split}' is a link to '{os.path.basename(split_root)}' (same files)")
        ds_raw = os.path.join(split_root, "dataset", _dataset_folder(os.path.join(split_root, "dataset"), split))
        ds = str(resolve_link(ds_raw))
        if os.path.basename(ds) != os.path.basename(ds_raw):
            notes.append(f"dataset folder {os.path.basename(ds_raw)} links to {os.path.basename(ds)}")
        lake = os.path.join(split_root, "data_lake")
        if not is_dir(lake):
            raise DatasetError(f"no data_lake in {split_root}")
        return cls(data_root, split, split_root, ds, lake, notes)


class Catalog:
    """Delta tables of one split, keyed by (group, type_name, schema_hash); rows cached."""

    def __init__(self, layout: SplitLayout) -> None:
        self.layout = layout
        self.tables: dict[tuple[str, str, str], str] = {}
        self.skipped: list[str] = []
        for name in listdir(layout.dataset_dir):
            m = TABLE_RE.match(name)
            path = os.path.join(layout.dataset_dir, name)
            if not m:
                continue
            if not is_dir(os.path.join(path, "_delta_log")):
                self.skipped.append(f"{m.group(1)}_{m.group(2)} (no _delta_log; legacy table, ignored)")
                continue
            self.tables[(m.group(1), m.group(2), m.group(3))] = path
        self._rows: dict[str, list[dict]] = {}

    def rows(self, group: str, type_name: str, schema_hash: str) -> list[dict]:
        path = self.tables.get((group, type_name, schema_hash))
        if path is None:
            raise DatasetError(f"table {group}_{type_name}_{schema_hash[:12]}... not found")
        if path not in self._rows:
            self._rows[path] = delta.read_rows(path)
        return self._rows[path]

    def recordings(self) -> list[dict]:
        out = []
        for (g, t, h) in sorted(self.tables):
            if g == "recording":
                out.extend(self.rows(g, t, h))
        return sorted(out, key=lambda r: (r.get("start_timestamp") or 0, r.get("partition_id") or 0))

    def stream(self, recording: dict, name: str) -> dict | None:
        info = (recording.get("streams_info") or {}).get(name)
        if not info:
            return None
        rows = [r for r in self.rows("stream", info["stream_type"], info["schema_hash"])
                if r["processor_hash"] == info["processor_hash"]]
        return rows[0] if rows else None

    def samples(self, stream: dict) -> list[dict]:
        rows = [r for r in self.rows("sample", stream["sample_type"], stream["sample_schema_hash"])
                if r["processor_hash"] == stream["processor_hash"]]
        return sorted(rows, key=lambda r: r["timestamp"])

    def datum_path(self, datum: dict) -> str:
        ext = EXT.get(datum.get("data_type") or "")
        if ext is None:
            raise DatasetError(f"unknown data_type {datum.get('data_type')}")
        p = os.path.join(self.layout.data_lake, f"{datum['digest']}.{ext}")
        return p


# ---------------------------------------------------------------------------------------------------------------
# synchronisation
# ---------------------------------------------------------------------------------------------------------------


def nearest(samples: Sequence[dict], ts: int, window_ns: int = SYNC_WINDOW_NS) -> dict | None:
    """Nearest sample within +-window; equal distance -> the previous one (synchronization.py:215-226)."""
    best = None
    best_d = None
    for s in samples:
        d = abs(int(s["timestamp"]) - ts)
        if d > window_ns:
            continue
        if best_d is None or d < best_d or (best is not None and d == best_d and int(s["timestamp"]) < int(best["timestamp"])):
            best, best_d = s, d
    return best


@dataclass
class FrameRef:
    recording: dict
    index: int
    timestamp_ns: int
    images: dict[str, dict]  # camera id -> sample
    lidar: dict
    radar: dict
    odometry: dict
    label: dict
    dt_ns: dict[str, int]  # stream -> sample ts - frame ts


@dataclass
class RecordingFrames:
    recording: dict
    streams: dict[str, dict]
    frames: list[FrameRef]
    rejected: int
    radar_stream: str
    target_stream: str


def label_types_for_split(split: str) -> tuple[str, ...]:
    return LABEL_TYPES_PER_SPLIT.get(split, ("manual", "auto"))


def label_stream_of(rec: dict) -> str | None:
    """The stream with the labelled objects of a recording, None when it has none (it is labelled for other tasks only)."""
    return next((s for s in LABEL_TASKS if s in (rec.get("streams_info") or {})), None)


def recording_label_type(rec: dict) -> str | None:
    task = LABEL_TASKS[label_stream_of(rec) or LABEL_STREAM]
    for iv in rec.get("intervals") or []:
        if iv.get("task") == task:
            return iv.get("task_info")
    return None


def build_frames(cat: Catalog, rec: dict) -> RecordingFrames:
    names = rec.get("streams_info") or {}
    radar_stream = next((n for n in reversed(RADAR_STREAMS) if n in names), None)
    requested = [s for _, s in CAMERAS] + [LIDAR_STREAM, ODOM_STREAM, LABEL_STREAM] + ([radar_stream] if radar_stream else [])
    target = next((t for t in TARGET_CANDIDATES if t in requested and t in names), None)
    if target is None:
        raise DatasetError(f"recording {rec.get('name')}: no target stream")
    streams = {n: cat.stream(rec, n) for n in requested if n in names}
    missing = [n for n in requested if streams.get(n) is None]
    samples = {n: cat.samples(s) for n, s in streams.items() if s is not None}
    frames: list[FrameRef] = []
    rejected = 0
    for t in samples.get(target, []):
        ts = int(t["timestamp"])
        picked = {n: (t if n == target else nearest(samples.get(n, []), ts)) for n in requested}
        found = {n: v for n, v in picked.items() if v is not None}
        if missing or len(found) != len(picked):
            rejected += 1
            continue
        frames.append(FrameRef(
            recording=rec, index=len(frames), timestamp_ns=ts,
            images={cid: found[s] for cid, s in CAMERAS},
            lidar=found[LIDAR_STREAM], radar=found[radar_stream], odometry=found[ODOM_STREAM],
            label=found[LABEL_STREAM],
            dt_ns={n: int(v["timestamp"]) - ts for n, v in found.items()}))
    return RecordingFrames(rec, {k: v for k, v in streams.items() if v}, frames, rejected, radar_stream or "",
                           target)


# ---------------------------------------------------------------------------------------------------------------
# calibration, labels, odometry, points
# ---------------------------------------------------------------------------------------------------------------


def camera_calibration(stream: dict) -> dict:
    """Workbench frame camera dict from an AdaImageStreamV5 row.

    Extrinsics: ``camera_rotation/translation`` = xcalib_rectified_* or rectified_* or syscal_*
    (ada/schema/streams/image.py:284-302), composed as iso_vehicle_T_iso_sensor (multimodal_dataset.py:1461-1479);
    the workbench R (camera->vehicle, columns = x right, y down, z forward) = R_iso @ ISO_T_CV.
    Intrinsics: ``rectified_intrinsics`` JSON (image.py:261-276); deformed cylinder cut angle = radians(cut_angle_lower)
    (multimodal_dataset.py:1455-1459).
    """
    rot = stream.get("xcalib_rectified_rotation") or stream.get("rectified_rotation") or stream["syscal_rotation"]
    tr = stream.get("xcalib_rectified_translation") or stream.get("rectified_translation") or stream["syscal_translation"]
    src = ("xcalib_rectified" if stream.get("xcalib_rectified_rotation") else
           "rectified" if stream.get("rectified_rotation") else "syscal")
    R_iso = quat_to_matrix(rot["x"], rot["y"], rot["z"], rot["w"])
    intr = json.loads(stream["rectified_intrinsics"]) if stream.get("rectified_intrinsics") else None
    if intr is None:
        raise DatasetError(f"{stream['name']}: no rectified_intrinsics")
    mt = intr.get("model_type")
    model = {"cylinder": "cylindrical", "deformed_cylinder": "deformed_cylinder"}.get(mt)
    if model is None:
        raise DatasetError(f"{stream['name']}: camera model {mt!r} not supported by the workbench")
    intrinsics = {"fu": float(intr["focal_length"]["x"]), "fv": float(intr["focal_length"]["y"]),
                  "u0": float(intr["principal_point"]["x"]), "v0": float(intr["principal_point"]["y"])}
    if model == "deformed_cylinder":
        intrinsics["cut_angle"] = math.radians(float(intr.get("cut_angle_lower", 0.0)))
    return {"model": model, "image_size": [int(intr["size"]["width"]), int(intr["size"]["height"])],
            "intrinsics": intrinsics, "R": matmul3(R_iso, ISO_T_CV), "t": [tr["x"], tr["y"], tr["z"]],
            "extrinsics_source": src, "sensor_name": stream.get("sensor_name"), "stream": stream["name"]}


def camera_frame_entry(cid: str, calib: dict, sample: dict, image: str | None) -> dict:
    """The ``cameras`` entry of a frame (schema 1.x) for one camera: its calibration and the image sample used. ``image`` is the
    bundle-relative file name, or None when the image is read from the dataset on demand (no copy)."""
    entry = {"id": cid, "image": image, "image_size": calib["image_size"], "model": calib["model"],
             "intrinsics": calib["intrinsics"], "R": calib["R"], "t": calib["t"],
             "extrinsics_source": calib["extrinsics_source"], "image_timestamp_ns": int(sample["timestamp"])}
    return entry


def lidar_keep(lid: pcd.PointCloud) -> list[int]:
    """Indices of the lidar points the GT loader keeps: finite, |x| and |y| below the loader's limit, at most the first
    ``LIDAR_MAX_POINTS`` (alliance/loader/lidar.py:237-252). The same cut for the bundle export and for the on-demand view."""
    xs, ys = lid.columns["x"], lid.columns["y"]
    return [i for i in range(lid.num_points)
            if abs(xs[i]) < LIDAR_XY_LIMIT and abs(ys[i]) < LIDAR_XY_LIMIT
            and math.isfinite(xs[i]) and math.isfinite(ys[i])][:LIDAR_MAX_POINTS]


@dataclass
class LabelResult:
    gt: list[dict]
    dropped_outside_bev: int = 0
    dropped_unknown: int = 0
    dropped_cap: int = 0
    ignore: int = 0
    label_timestamp_ms: int | None = None
    variant: str = ""


def parse_label(doc: dict, *, manual: bool, track_ids: dict[str, int], bev_filter: bool = True) -> LabelResult:
    """GT boxes as the GT loader sees them (datasets/common/bev_box3d_loader.py).

    - centre = translation of ``iso_vehicle_T_iso_box`` (3x4 box->vehicle, vehicle = ISO rear axle on the ground at
      the label time), box middle; size = |dimensions| [l, w, h] clamped >= 0.05; yaw = atan2(R10, R00) (:461-466,
      :743-777).
    - ``ignore_regions`` -> ignore boxes (class -1, never matched, :478-497); boxes whose label is not a class (e.g.
      ``Label``) are painted out of the mask and dropped (:486-496).
    - centre outside the GT BEV -> dropped (:467-477); at most 250 boxes.
    - track id: ``per_sequence_track_id`` (int64) remapped to a small per-sequence id (``source_track_id`` keeps it).
    """
    o = doc.get("common_world_annotation_object") or {}
    res = LabelResult(gt=[], label_timestamp_ms=o.get("timestamp_ms"),
                      variant="1.2.0" if doc.get("format_version") else "legacy")

    def box(b: dict, ignore: bool) -> dict | None:
        m = (b.get("iso_vehicle_T_iso_box") or {}).get("internal_matrix")
        if not m:
            return None
        cx, cy, cz = float(m[0][3]), float(m[1][3]), float(m[2][3])
        if bev_filter and not (BEV_RANGE["x"][0] <= cx < BEV_RANGE["x"][1] and BEV_RANGE["y"][0] <= cy < BEV_RANGE["y"][1]):
            res.dropped_outside_bev += 1
            return None
        size = [max(abs(float(d)), MIN_DIMENSION) for d in b["dimensions"]]
        yaw = math.atan2(float(m[1][0]), float(m[0][0]))
        src_tid = b.get("per_sequence_track_id")
        g: dict[str, Any] = {"center": [cx, cy, cz], "size": size, "yaw": yaw, "ignore": ignore, "manual": manual,
                             "label": b.get("label"), "source_label": b.get("source_label")}
        if ignore:
            # the reference stores class -1 (bev_box3d_loader.py:478-483); the workbench schema needs a class index
            # in [0, K): ignore boxes get 0 and are recognised by "ignore": true (never matched, matching.py)
            g.update(cls=0, track_id=-1, ignore_class=-1)
        else:
            g["cls"] = CLASSES.index(b["label"])
            key = str(src_tid) if src_tid else f"inst:{b.get('instance_id')}"
            g["track_id"] = track_ids.setdefault(key, len(track_ids))
            g["source_track_id"] = str(src_tid) if src_tid is not None else None
        vel = b.get("velocity")
        if isinstance(vel, list) and len(vel) >= 2 and b.get("acceleration") is not None and b.get("yaw_rate") is not None:
            g["velocity"] = [float(vel[0]), float(vel[1])]  # motion GT only when all three exist (:431-443)
        for k in ("occlusion", "truncation", "score", "instance_id"):
            if b.get(k) is not None:
                g[k] = b[k]
        return g

    for b in o.get("ignore_regions") or []:
        g = box(b, True)
        if g is not None:
            res.gt.append(g)
            res.ignore += 1
    for b in o.get("boxes3d") or []:
        if b.get("label") not in CLASSES:
            res.dropped_unknown += 1
            continue
        if sum(1 for g in res.gt if not g["ignore"]) >= MAX_BOX_COUNT:
            res.dropped_cap += 1
            continue
        g = box(b, False)
        if g is not None:
            res.gt.append(g)
    for i, g in enumerate(res.gt):
        g["id"] = i
    return res


def load_label(cat: Catalog, sample: dict) -> dict:
    return json.loads(read_bytes(cat.datum_path(sample["annotation"])).decode("utf-8"))


def odometry_values(sample: dict) -> dict:
    """EgoMotionData-equivalent of an AdaOdometrySampleV2 (alliance/loader/odometry.py:181-227): pose = vehicle ->
    inertial [R(q_xyzw) | t]; velocity m/s at the rear axle (vehicle axes); angular rates (roll, pitch, yaw) rad/s."""
    v, a = sample["ego_velocity"], sample["ego_angular_rate"]
    return {"pose": pose4(sample["ego_rotation"], sample["ego_translation"]), "timestamp_ns": int(sample["timestamp"]),
            "velocity": [v["x"], v["y"], v["z"]], "angular_rates": [a["x"], a["y"], a["z"]], "index": 0,
            "num_measurements": 1}


def load_points(cat: Catalog, sample: dict) -> pcd.PointCloud:
    return pcd.read_pcd(cat.datum_path(sample["point_cloud"]))
