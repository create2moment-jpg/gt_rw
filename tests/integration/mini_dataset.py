"""A tiny recording in the format of the reference dataset (Delta tables, PCD, JSON labels, JPEG), made from numbers: one car behind another
one, a pedestrian, a car on the crossing road; three frames, ego drives 5 m per frame. No real data."""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
if str(WS / "adapters" / "loomy_direct") not in sys.path:
    sys.path.insert(0, str(WS / "adapters" / "loomy_direct"))

KEY = "ab" * 32
H = "0" * 64
NS = 500_000_000
T0 = 1_000_000_000_000
STREAMS = {"label_dyo_ground_truth": "annotation", "lidar_motion_compensated_ref_center": "point_cloud", "radar_combined_gen5": "point_cloud",
           "image_fc1_l1_wide_v03_a": "image", "gt_odometry": None}
# class, track, x, y (in the car's axes at frame 0), yaw, speed forward
CARS = [("PassengerCar", 11, 15.0, 0.0, 0.0, 10.0), ("PassengerCar", 22, 30.0, 0.0, 0.0, 10.0), ("Pedestrian", 33, 7.0, -6.0, 0.0, 0.0), ("PassengerCar", 44, 24.0, -9.0, math.pi / 2, 0.0)]
SIZE = {"PassengerCar": (4.4, 1.9, 1.5), "Pedestrian": (0.6, 0.6, 1.8)}
JPEG = b"\xff\xd8\xff\xc0" + struct.pack(">HBHHB", 11, 8, 540, 960, 1) + b"\x01\x11\x00" + b"\xff\xd9"


def _table(root: Path, name: str, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from gtdebug_loomy_direct.paths import long_path
    folder = Path(long_path(root / name))                     # the table names carry a hash: too long for plain Windows paths
    (folder / "_delta_log").mkdir(parents=True)
    with open(folder / "part-0.parquet", "wb") as fh:
        pq.write_table(pa.Table.from_pylist(rows), fh, compression="snappy")
    log = [{"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}}, {"metaData": {"id": "x", "partitionColumns": [], "schemaString": "{}"}},
           {"add": {"path": "part-0.parquet", "partitionValues": {}, "size": 1, "dataChange": True}}]
    (folder / "_delta_log" / f"{0:020d}.json").write_text("\n".join(json.dumps(x) for x in log), "utf-8")


def write(folder: Path, split: str = "train") -> Path:
    """The dataset folder (its split below it)."""
    from gtdebug_loomy_direct import pcd
    rnd = random.Random(1)
    lake = folder / split / "data_lake"
    tables = folder / split / "dataset" / f"dyo_ground_truth_{split}_v1"
    lake.mkdir(parents=True)

    def datum(data: bytes, kind: str, ext: str) -> dict:
        d = hashlib.sha256(data).hexdigest()
        (lake / f"{d}.{ext}").write_bytes(data)
        return {"digest": d, "data_type": kind}

    q = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    samples = []
    for i in range(3):
        t, moved = T0 + i * NS, 5.0 * i
        boxes, lidar, radar = [], [], []
        for cls, tid, x, y, yaw, v in CARS:
            cx, (length, w, h) = x + v * i * 0.5 - moved, SIZE[cls]
            c, s = math.cos(yaw), math.sin(yaw)
            boxes.append({"label": cls, "source_label": cls, "per_sequence_track_id": tid, "instance_id": f"i{tid}", "dimensions": [length, w, h],
                          "iso_vehicle_T_iso_box": {"internal_matrix": [[c, -s, 0, cx], [s, c, 0, y], [0, 0, 1, h / 2]]}})
            for _ in range(40):
                u, k = (rnd.random() - 0.5) * length * 0.9, (rnd.random() - 0.5) * w * 0.9
                p = [cx + c * u - s * k, y + s * u + c * k, 0.3 + rnd.random() * (h - 0.4)]
                lidar.append([*p, rnd.randrange(255), t])
                if len(radar) % 4 == 0 or cls == "Pedestrian":
                    radar.append([p[0], p[1], p[2], v, 3.0, 0.0, 1, 5, v, 12.0])
                else:
                    radar.append([rnd.uniform(-40, 60), rnd.uniform(-30, 30), 0.5, 0.0, 1.0, 0.0, 1, 5, -10.0, 9.0])
        lidar += [[r * math.cos(a / 60), r * math.sin(a / 60), 0.0, 20, t] for r in (6, 10, 16, 25) for a in range(377)]
        cloud = [("x", "F", 4), ("y", "F", 4), ("z", "F", 4), ("intensity", "U", 4), ("timestamp", "U", 8)]
        rf = [(n, "F", 4) for n in ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model", "radial_velocity", "signal_to_noise_ratio")]
        label = {"common_world_annotation_object": {"timestamp_ms": t // 1_000_000, "boxes3d": boxes, "ignore_regions": []}}
        ego = {"ego_rotation": q, "ego_translation": {"x": moved, "y": 0.0, "z": 0.0}, "ego_velocity": {"x": 10.0, "y": 0.0, "z": 0.0}, "ego_angular_rate": zero, "ego_acceleration": zero}
        none = dict.fromkeys(ego)
        for name, field in STREAMS.items():
            row = {"processor_hash": name, "timestamp": t + (4_000_000 if field == "image" else 0), "annotation": None, "point_cloud": None, "image": None, **none}
            if field == "annotation":
                row[field] = datum(json.dumps(label).encode(), "JsonData", "json")
            elif field == "image":
                row[field] = datum(JPEG + bytes([i]), "JpegImageData", "jpeg")
            elif name.startswith("lidar"):
                row["point_cloud"] = datum(pcd.write_pcd(cloud, lidar), "PointCloudData", "pcd")
            elif field:
                row["point_cloud"] = datum(pcd.write_pcd(rf, radar), "PointCloudData", "pcd")
            else:
                row.update(ego)
            samples.append(row)
    intr = {"model_type": "cylinder", "focal_length": {"x": 500.0, "y": 500.0}, "principal_point": {"x": 480.0, "y": 270.0}, "size": {"width": 960, "height": 540}}
    _table(tables, f"sample_S_{H}", samples)
    _table(tables, f"stream_T_{H}", [{"name": n, "processor_hash": n, "sample_type": "S", "sample_schema_hash": H, "sensor_name": n, "rectified_intrinsics": json.dumps(intr),
                                      "syscal_rotation": q, "syscal_translation": {"x": 1.5, "y": 0.0, "z": 1.4}} for n in STREAMS])
    _table(tables, f"recording_R_{H}", [{"name": "synthetic", "split_hash": KEY, "recording_hash": KEY, "start_timestamp": T0, "partition_id": 0,
                                         "streams_info": {n: {"stream_type": "T", "schema_hash": H, "processor_hash": n} for n in STREAMS},
                                         "intervals": [{"task": "dyo_ground_truth", "task_info": "manual"}]}])
    return folder
