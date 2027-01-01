"""Fixture writer for the saver's folder (``project_parquet``): exactly the columns, types and files the project's saver
writes (see the format description in ``sensor_state.runs.readers.project_parquet``). Nothing here is a real recording."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from helpers import reader_of

import sensor_state
from sensor_state.readers.synthetic import SceneRecording
from sensor_state.runs import readers
from sensor_state.runs.options import build_params

NS = 1_000_000_000
H1, H2 = "a" * 64, "b" * 64  # recording keys
PRED_SCHEMA = pa.schema([
    ("sequence_id", pa.string()), ("frame_id", pa.int64()), ("frame_number", pa.int64()), ("prediction_id", pa.int64()),
    ("class_name", pa.string()), ("class_id", pa.int64()), ("subset", pa.string()),
    *[(n, pa.float64()) for n in ("x", "y", "z", "length", "width", "height", "qx", "qy", "qz", "qw", "vel_x", "vel_y", "acc_x",
                                  "acc_y", "yaw_rate", "confidence")]])
FRAME_SCHEMA = pa.schema([("sequence_id", pa.string()), ("frame_number", pa.int64()), ("frame_id", pa.int64())])
CLASS_MAPPING = {"PassengerCar": 0, "LargeVehicle": 1, "RidableVehicle": 2, "Pedestrian": 3}


def pbox(x: float, y: float, score: float, *, yaw_deg: float = 0.0, track: int = 1, cls: str = "PassengerCar", length: float = 4.0,
         width: float = 2.0, vx: float = 0.0, vy: float = 0.0, z: float = 0.75) -> dict[str, Any]:
    half = math.radians(yaw_deg) / 2.0
    return {"x": x, "y": y, "z": z, "length": length, "width": width, "height": 1.5, "qx": 0.0, "qy": 0.0, "qz": math.sin(half),
            "qw": math.cos(half), "vel_x": vx, "vel_y": vy, "confidence": score, "prediction_id": track, "class_name": cls}


def write_saver_folder(folder: Path, sequences: Mapping[str, Sequence[tuple[int, Sequence[dict[str, Any]] | None]]], *,
                       threshold: float = 0.05, with_frames: bool = True, total_override: int | None = None,
                       schema_version: str = "4.0") -> Path:
    """``sequences``: sequence id -> frames of (time_ns, boxes); the frame number is the position. ``boxes`` may be empty (an
    evaluated frame without a box above the threshold: the saver lists it in frames.parquet); a frame left out of the list is
    one the model never evaluated. Boxes with ``confidence <= threshold`` are not written (the saver's strict test)."""
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    for seq, listing in sorted(sequences.items()):
        for number, (t, boxes) in enumerate(listing):
            if boxes is None:  # not evaluated: neither frame nor box
                continue
            frames.append({"sequence_id": seq, "frame_number": number, "frame_id": t})
            for b in boxes:
                if b["confidence"] <= threshold:
                    continue
                rows.append({"sequence_id": seq, "frame_id": t, "frame_number": number, "class_id": CLASS_MAPPING.get(b["class_name"], 0) + 1,
                             "subset": "alliance", "acc_x": 0.0, "acc_y": 0.0, "yaw_rate": 0.0, **b})
    rows.sort(key=lambda r: (r["sequence_id"], r["frame_number"]))
    pq.write_table(pa.Table.from_pylist(rows, schema=PRED_SCHEMA), folder / "predictions.parquet")
    if with_frames:
        pq.write_table(pa.Table.from_pylist(frames, schema=FRAME_SCHEMA), folder / "frames.parquet")
    pq.write_table(pa.table({"sequence_id": pa.array(sorted(sequences), pa.string()), "sequence_name": pa.array(sorted(sequences), pa.string())}),
                   folder / "sequences.parquet")
    pq.write_table(pa.table({"sequence_id": pa.array([], pa.string())}), folder / "ground_truth.parquet")
    manifest = {"version": "1.0", "stage": "test", "total_predictions": len(rows) if total_override is None else total_override,
                "total_sequences": len(sequences), "total_frames": len(frames), "schema_version": schema_version,
                "configuration": {"confidence_threshold": threshold, "class_mapping": CLASS_MAPPING}}
    (folder / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def project_reader(folder: Path, *options: str):
    spec = readers.discover()["project_parquet"]
    return spec.factory(str(folder), build_params(spec.params, list(options)))


def build_store(tmp_path: Path, *scenes: SceneRecording) -> str:
    store = str(tmp_path / "store")
    res = sensor_state.build(out=store, reader=reader_of(*scenes))
    assert res.exit_code == 0, res.problems
    return store
