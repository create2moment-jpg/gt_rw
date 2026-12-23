"""A small SYNTHETIC dataset in the layout of a local Loomy folder (Delta tables, JSON labels in a nested data lake), made from
nothing: no real recording, no real name. The ego drives straight at 10 m/s, three cars stand ahead (two in our lane, one in the
next lane). Used to test the trial and the nested data lake; nothing here is real data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

NS = 1_000_000_000
H = "ab" * 32  # a 64-character hash for the table names
LABEL_STREAM, ODO_STREAM, SCENE_STREAM = "label_dyo_ground_truth", "gt_odometry", "scene_metadata"
CARS = ((15.0, 0.0), (30.0, 0.0), (20.0, 3.5))


def _delta(root: Path, table: pa.Table) -> None:
    root.mkdir(parents=True)
    pq.write_table(table, root / "part-0.parquet")
    log = root / "_delta_log"
    log.mkdir()
    lines = [{"protocol": {"minReaderVersion": 1}}, {"metaData": {"partitionColumns": [], "schemaString": json.dumps({"fields": []})}},
             {"add": {"path": "part-0.parquet", "partitionValues": {}, "size": 10, "modificationTime": 1}}]
    (log / f"{0:020d}.json").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")


def _label_doc() -> dict:
    boxes = []
    for n, (x, y) in enumerate(CARS):
        boxes.append({"iso_vehicle_T_iso_box": {"internal_matrix": [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0.75], [0, 0, 0, 1]]},
                      "dimensions": [4.0, 2.0, 1.5], "label": "PassengerCar", "source_label": "PassengerCar", "per_sequence_track_id": n + 1,
                      "instance_id": f"i{n + 1}"})
    return {"common_world_annotation_object": {"boxes3d": boxes, "ignore_regions": []}}


def write_dataset(root: Path, recordings: int = 3, frames: int = 8, split: str = "train", scene: bool = False) -> list[str]:
    """Write the folder ``root`` (usage folder ``split``); returns the split hashes (the recording keys). ``scene``: also a stream
    ``scene_metadata`` in the documented schema (one sample per second on a Unix clock; ``ego``, ``scene_map`` with the flags, the road
    type and, as bait, a street and a position that must never be read), a roundabout in the second second of each recording."""
    usage = root / split
    ds = usage / "dataset" / f"synth_{split}_v1"
    ds.mkdir(parents=True)
    (usage / "dataset_index").mkdir()
    lake = usage / "data_lake"
    lake.mkdir()
    keys: list[str] = []
    rec_rows, label_rows, odo_rows = [], [], []
    for r in range(recordings):
        key = hashlib.sha256(f"synthetic-recording-{r}".encode()).hexdigest()
        keys.append(key)
        info = {LABEL_STREAM: {"stream_type": "LabelStream", "schema_hash": H, "processor_hash": f"p1_{r}"},
                ODO_STREAM: {"stream_type": "OdoStream", "schema_hash": H, "processor_hash": f"p2_{r}"}}
        if scene:
            info[SCENE_STREAM] = {"stream_type": "SceneStream", "schema_hash": H, "processor_hash": f"p3_{r}"}
        rec_rows.append({"split_hash": key, "recording_hash": f"rh{r}", "start_timestamp": r, "streams_info": list(info.items()),
                         "intervals": [{"task": "dyo_ground_truth", "task_info": "manual"}], "time_of_day": ["Night" if r % 2 else "Day"],
                         "map": {"road_type": ["highway" if r % 2 == 0 else "urban"], "is_highway": [r % 2 == 0]}})
        for f in range(frames):
            t = NS * (r + 1) + f * NS // 2
            text = json.dumps(_label_doc(), sort_keys=True)
            digest = hashlib.sha256((key + text + str(f)).encode()).hexdigest()
            where = lake.joinpath(*digest[:4])  # nested like the offline conversion makes it
            where.mkdir(parents=True, exist_ok=True)
            (where / f"{digest}.json").write_text(text, encoding="utf-8")
            label_rows.append({"name": f"{r}-{f}", "timestamp": str(t), "processor_hash": f"p1_{r}", "annotation": {
                "storage_location": json.dumps({"file_path": f"somewhere/else/{digest}.json"}), "data_type": "JsonData", "digest": digest}})
            odo_rows.append({"name": "", "timestamp": str(t), "processor_hash": f"p2_{r}",
                             "ego_rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                             "ego_translation": {"x": 10.0 * (t - NS) / NS, "y": 0.0, "z": 0.0},
                             "ego_velocity": {"x": 10.0, "y": 0.0, "z": 0.0}, "ego_angular_rate": {"x": 0.0, "y": 0.0, "z": 0.0},
                             "ego_acceleration": {"x": 0.0, "y": 0.0, "z": 0.0}})
    scene_rows = [{"name": "", "timestamp": str(NS * (r + 1) + 37 * NS + k * NS), "processor_hash": f"p3_{r}", "ego": {"speed": 36.0},
                   "scene_map": {"is_roundabout": k == 1, "is_highway": False, "is_ramp": None, "is_tunnel": False, "is_intersection": False,
                                 "road_type": "urban", "geo_street": "Bait Street", "loc_lat": 12.5, "loc_lon": 45.5}}
                  for r in range(recordings) for k in range(4)] if scene else []
    vec = pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64())])
    stream_info = pa.struct([("stream_type", pa.string()), ("schema_hash", pa.string()), ("processor_hash", pa.string())])
    _delta(ds / f"recording_Rec_{H}", pa.table({
        "split_hash": [r["split_hash"] for r in rec_rows], "recording_hash": [r["recording_hash"] for r in rec_rows],
        "start_timestamp": pa.array([r["start_timestamp"] for r in rec_rows], pa.int64()),
        "streams_info": pa.array([r["streams_info"] for r in rec_rows], pa.map_(pa.string(), stream_info)),
        "intervals": pa.array([r["intervals"] for r in rec_rows], pa.list_(pa.struct([("task", pa.string()), ("task_info", pa.string())]))),
        "time_of_day": pa.array([r["time_of_day"] for r in rec_rows], pa.list_(pa.string())),
        "map": pa.array([r["map"] for r in rec_rows], pa.struct([("road_type", pa.list_(pa.string())), ("is_highway", pa.list_(pa.bool_()))]))}))
    n = recordings
    _delta(ds / f"stream_LabelStream_{H}", pa.table({"name": [LABEL_STREAM] * n, "sample_type": ["LabelSample"] * n, "sample_schema_hash": [H] * n,
                                                    "processor_hash": [f"p1_{r}" for r in range(n)], "stream_type": ["LabelStream"] * n}))
    _delta(ds / f"stream_OdoStream_{H}", pa.table({"name": [ODO_STREAM] * n, "sample_type": ["OdoSample"] * n, "sample_schema_hash": [H] * n,
                                                  "processor_hash": [f"p2_{r}" for r in range(n)], "stream_type": ["OdoStream"] * n}))
    ann = pa.struct([("storage_location", pa.string()), ("data_type", pa.string()), ("digest", pa.string())])
    _delta(ds / f"sample_LabelSample_{H}", pa.table({
        "name": [r["name"] for r in label_rows], "timestamp": [r["timestamp"] for r in label_rows],
        "processor_hash": [r["processor_hash"] for r in label_rows], "annotation": pa.array([r["annotation"] for r in label_rows], ann)}))
    _delta(ds / f"sample_OdoSample_{H}", pa.table({
        "name": [r["name"] for r in odo_rows], "timestamp": [r["timestamp"] for r in odo_rows], "processor_hash": [r["processor_hash"] for r in odo_rows],
        "ego_rotation": pa.array([{**r["ego_rotation"]} for r in odo_rows], pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64()), ("w", pa.float64())])),
        "ego_translation": pa.array([r["ego_translation"] for r in odo_rows], vec), "ego_velocity": pa.array([r["ego_velocity"] for r in odo_rows], vec),
        "ego_angular_rate": pa.array([r["ego_angular_rate"] for r in odo_rows], vec),
        "ego_acceleration": pa.array([r["ego_acceleration"] for r in odo_rows], vec)}))
    if scene:
        n = recordings
        _delta(ds / f"stream_SceneStream_{H}", pa.table({"name": [SCENE_STREAM] * n, "sample_type": ["SceneSample"] * n, "sample_schema_hash": [H] * n,
                                                        "processor_hash": [f"p3_{r}" for r in range(n)], "stream_type": ["SceneStream"] * n}))
        map_t = pa.struct([("is_roundabout", pa.bool_()), ("is_highway", pa.bool_()), ("is_ramp", pa.bool_()), ("is_tunnel", pa.bool_()),
                           ("is_intersection", pa.bool_()), ("road_type", pa.string()), ("geo_street", pa.string()), ("loc_lat", pa.float64()),
                           ("loc_lon", pa.float64())])
        _delta(ds / f"sample_SceneSample_{H}", pa.table({
            "name": [x["name"] for x in scene_rows], "timestamp": [x["timestamp"] for x in scene_rows],
            "processor_hash": [x["processor_hash"] for x in scene_rows],
            "ego": pa.array([x["ego"] for x in scene_rows], pa.struct([("speed", pa.float64())])),
            "scene_map": pa.array([x["scene_map"] for x in scene_rows], map_t)}))
    return keys


def write_next_version(root: Path, change: dict[str, tuple[float, float]] | None = None, new: str | None = None, split: str = "train") -> None:
    """Version 2 of the dataset of ``write_dataset`` beside version 1, as a new run of the data pipeline writes it: every catalogue row has new
    bookkeeping (``creation_timestamp``) and other stored paths, the content is the same. ``change``: recording key -> (x, y) that is added to
    every label of it. ``new``: key a recording gets instead of its own (one gone, one new)."""
    usage = root / split
    old, ds = usage / "dataset" / f"synth_{split}_v1", usage / "dataset" / f"synth_{split}_v2"
    keys = {r["split_hash"]: dict(r["streams_info"])[LABEL_STREAM]["processor_hash"] for r in pq.read_table(old / f"recording_Rec_{H}" / "part-0.parquet").to_pylist()}
    moved = {keys[k]: v for k, v in (change or {}).items()}
    for folder in sorted(old.iterdir()):
        table = pq.read_table(folder / "part-0.parquet")
        table = table.append_column("creation_timestamp", pa.array(["written again"] * table.num_rows))
        if folder.name.startswith("recording_") and new is not None:
            i = table.column_names.index("split_hash")
            table = table.set_column(i, "split_hash", pa.array([new, *table.column("split_hash").to_pylist()[1:]]))
        if folder.name.startswith("sample_LabelSample_"):
            i = table.column_names.index("annotation")
            out = []
            for proc, a in zip(table.column("processor_hash").to_pylist(), table.column("annotation").to_pylist(), strict=True):
                digest = a["digest"]
                if proc in moved:
                    doc = json.loads(usage.joinpath("data_lake", *digest[:4], f"{digest}.json").read_text(encoding="utf-8"))
                    for b in doc["common_world_annotation_object"]["boxes3d"]:
                        for axis in (0, 1):
                            b["iso_vehicle_T_iso_box"]["internal_matrix"][axis][3] += moved[proc][axis]
                    digest = hashlib.sha256((digest + "moved").encode()).hexdigest()
                    where = usage.joinpath("data_lake", *digest[:4])
                    where.mkdir(parents=True, exist_ok=True)
                    (where / f"{digest}.json").write_text(json.dumps(doc), encoding="utf-8")
                out.append({**a, "digest": digest, "storage_location": json.dumps({"file_path": f"another/place/{digest}.json"})})
            table = table.set_column(i, "annotation", pa.array(out, table.schema.field("annotation").type))
        _delta(ds / folder.name, table)
