"""Prediction reader `project_parquet`: the folder written by the project's own prediction saver.

The format is established from the saver's code, never guessed (file:line in the reference project,
``callbacks/savers/bbox3d_prediction_saver.py`` of the evaluation package = ``SAVER``):

* Files: ``predictions.parquet``, ``ground_truth.parquet``, ``sequences.parquet``, ``frames.parquet`` and
  ``dataset_manifest.json`` (SAVER:526-536, 573-575; ``_manifest_name`` SAVER:98; the class docstring SAVER:61 calls it
  ``manifest.json``, the code writes ``dataset_manifest.json``). ``ground_truth.parquet`` is always written, empty unless
  ``dump_ground_truth`` was on (SAVER:534-536). It is not read: facts and labels come from the dataset.
* One row per box (SAVER:444-468): ``sequence_id`` (str), ``frame_id`` (int64 ns, the timestamp of the batch element;
  SAVER:378-384), ``frame_number`` (int64), ``prediction_id`` (int64, the number of the model's track, NOT unique),
  ``class_name`` (str), ``class_id`` (int64, 1-based), ``subset`` (str), ``x y z`` (centre), ``length width height``,
  ``qx qy qz qw`` (quaternion, order xyzw), ``vel_x vel_y`` (absolute velocity), ``acc_x acc_y``, ``yaw_rate``,
  ``confidence`` (the box's objectness). Types SAVER:618-651. Sorted by ``sequence_id``, ``frame_number`` (SAVER:654).
* Frame: boxes are in the vehicle ISO frame (x forward, y left, z up; ``TrackedBox3dInferenceDecoding`` comment,
  ``nn/heads/object_detection/box3d.py:199-204`` of the model package); the manifest only says "BEV coordinates" (SAVER:566).
* Quaternion: yaw only, ``[0, 0, z, w]`` (box3d.py:203); yaw is taken with the project's own formula
  ``atan2(2 (w z - x y), 1 - 2 (y^2 + z^2))`` of a unit quaternion (``geometry/transformation/quaternion.py:287-288``).
* Empty frames: ``frames.parquet`` lists every frame of a batch, also those without a box above the threshold: the frame
  is recorded before the threshold test (SAVER:386-393 then ``continue`` at SAVER:419-420). It is REQUIRED here: without
  it an evaluated frame without a box could not be told from a frame that was never evaluated, and its labels would
  silently not count as misses.
* Score limit: only boxes with ``objectness > confidence_threshold`` are saved (SAVER:417-418); the threshold is in the
  manifest (``configuration.confidence_threshold``, SAVER:558-561) and becomes the run's ``score_min``.
* Classes: ``configuration.class_mapping`` (name -> 0-based id; the model's ids are 1-based, SAVER:104-110).
  A model with subclasses gives them numbers after these; the saver writes ``unknown_9`` for them (SAVER:497). They count
  as their main class, as in the project's own metric (``runs.class_names``, DR-50).
* NOT in the files, therefore unknown unless given with ``add-run --limit``: the most boxes per frame (the project's
  head default is 224, ``tasks/sparse_detection/fusion_head.py:66``, but the saver does not store it) and the supported
  range. The checkpoint and config name are not stored either.
* Sequence name: the project's sequence name is ``<split_hash>_<recording_id>`` (MODULE_INTERFACE section 2, from the
  dataset side, not re-read from the project here). The reader takes the first 64 hex characters; a name that does not
  start with a split hash is a recording name and is REFUSED, never logged.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sensor_state.core.errors import UsageError
from sensor_state.runs.class_names import main_class, own_name
from sensor_state.runs.model import PredictionBoxes, PredictionFrames, RunLimits, SourceInfo
from sensor_state.runs.port import PredictionReaderSpec

VERSION = "1"
SUPPORTED_SCHEMA_MAJOR = "4"  # saver SAVER:562, schema_version "4.0"
MANIFEST = "dataset_manifest.json"
_HASH = re.compile(r"^([0-9a-f]{64})(?:_.*)?$", re.IGNORECASE)
_PRED_COLUMNS = ("sequence_id", "frame_id", "frame_number", "prediction_id", "class_name", "x", "y", "z", "length", "width",
                 "height", "qx", "qy", "qz", "qw", "vel_x", "vel_y", "confidence")
_FRAME_COLUMNS = ("sequence_id", "frame_number", "frame_id")


@dataclass(frozen=True)
class Params:
    class_map: list[str] = field(default_factory=list)  # "ProjectName=ModuleName"; a class not listed keeps its name


def split_hash(sequence_id: str) -> str | None:
    """The split hash at the start of a sequence name, or None when it is a recording name."""
    m = _HASH.match(sequence_id)
    return m.group(1).lower() if m else None


def parse_class_map(entries: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in entries:
        left, sep, right = e.partition("=")
        if not sep or not left.strip() or not right.strip():
            raise UsageError(f"class map entry '{e}' is not ProjectName=ModuleName")
        if left.strip() in out and out[left.strip()] != right.strip():
            raise UsageError(f"class map names '{left.strip()}' twice")
        out[left.strip()] = right.strip()
    return out


def yaw_deg_from_quaternion(qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray) -> np.ndarray:
    """Yaw in degrees of quaternions (xyzw) with the project's formula; NaN for a quaternion without length."""
    norm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    yaw = np.degrees(np.arctan2(2.0 * (w * z - x * y), 1.0 - 2.0 * (y**2 + z**2)))
    return np.where(norm > 1e-9, yaw, np.nan)


class ProjectParquetReader:
    def __init__(self, folder: str, class_map: dict[str, str]) -> None:
        self._dir = Path(folder)
        if not self._dir.is_dir():
            raise UsageError("the prediction folder does not exist")
        for name in ("predictions.parquet", "frames.parquet"):
            if not (self._dir / name).is_file():
                raise UsageError(f"the prediction folder has no {name}"
                                 + (" (needed: without it empty frames cannot be told from frames never evaluated)"
                                    if name == "frames.parquet" else ""))
        self._class_map = class_map
        self._manifest = self._read_manifest()
        self._issues: list[tuple[str, str]] = []
        self._frames_table = pq.read_table(self._dir / "frames.parquet", columns=list(_FRAME_COLUMNS))
        self._frame_seq = np.asarray(self._frames_table.column("sequence_id").to_pylist(), dtype=object)
        self._file = pq.ParquetFile(self._dir / "predictions.parquet")
        missing = [c for c in (*_PRED_COLUMNS, "class_id") if c not in self._file.schema_arrow.names]
        if missing:
            raise UsageError(f"predictions.parquet has no column {missing[0]}: not the format of the project's saver")
        groups = self._file.metadata
        self._group_start = np.concatenate([[0], np.cumsum([groups.row_group(g).num_rows for g in range(groups.num_row_groups)])])
        self._unmapped: set[str] = set()
        self._dropped = 0
        self._counted: set[str] = set()
        self._cache: tuple[tuple[int, int], pa.Table] | None = None
        self._memo: tuple[str, PredictionFrames, PredictionBoxes] | None = None
        self._index = self._build_index()

    # -- manifest ----------------------------------------------------------------------------------------------
    def _read_manifest(self) -> dict[str, Any]:
        path = self._dir / MANIFEST
        if not path.is_file():
            return {}
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UsageError(f"{MANIFEST} cannot be read: {type(exc).__name__}") from exc
        major = str(doc.get("schema_version", "")).split(".")[0]
        if major != SUPPORTED_SCHEMA_MAJOR:
            raise UsageError(f"{MANIFEST} has schema_version '{doc.get('schema_version')}', this reader knows {SUPPORTED_SCHEMA_MAJOR}.x")
        return doc

    # -- index: recording key -> sequence name and the rows of its boxes ----------------------------------------
    def _build_index(self) -> dict[str, dict[str, Any]]:
        """The file is sorted by sequence (SAVER:654): every sequence is one block of rows."""
        seq_col = self._file.read(columns=["sequence_id"]).column("sequence_id").combine_chunks()
        n = len(seq_col)
        blocks: dict[str, list[tuple[int, int]]] = {}
        if n:
            enc = seq_col.dictionary_encode()
            codes = enc.indices.to_numpy(zero_copy_only=False)
            labels = enc.dictionary.to_pylist()
            starts = np.concatenate([[0], np.flatnonzero(np.diff(codes)) + 1])
            ends = np.concatenate([starts[1:], [n]])
            for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
                blocks.setdefault(labels[int(codes[a])], []).append((a, b))
        framed = list(dict.fromkeys(self._frames_table.column("sequence_id").to_pylist()))
        refused = sum(1 for s in {*framed, *blocks} if split_hash(s) is None)
        index: dict[str, dict[str, Any]] = {}
        for s in framed:
            h = split_hash(s)
            if h is None:
                continue
            if h in index:
                self._issues.append(("DUPLICATE_SPLIT_HASH", "two sequences have the same split hash; the second is left out"))
                continue
            index[h] = {"sequence": s, "ranges": blocks.get(s, [])}
            if len(blocks.get(s, [])) > 1:
                self._issues.append(("NOT_SORTED", "predictions.parquet is not sorted by sequence: a recording's rows are in "
                                                  "several blocks; only its first block is used"))
        unframed = [s for s in blocks if split_hash(s) is not None and s not in index and s not in framed]
        if refused:
            self._issues.append(("RECORDING_NAME_REFUSED", f"{refused} sequence name(s) do not start with a split hash "
                                 "(they are recording names): left out, names not shown"))
        if unframed:
            self._issues.append(("NO_FRAMES", f"{len(unframed)} sequence(s) have boxes but no entry in frames.parquet: left out"))
        total = self._manifest.get("total_predictions")
        if isinstance(total, int) and total != n:
            self._issues.append(("ROW_COUNT", f"the manifest says {total} predictions, predictions.parquet has {n}: the file may be cut"))
        return index

    # -- port ---------------------------------------------------------------------------------------------------
    def describe(self) -> SourceInfo:
        conf = self._manifest.get("configuration") or {}
        threshold = conf.get("confidence_threshold")
        mapping = conf.get("class_mapping")
        classes = tuple(sorted({self._class_map.get(n, n) for n in mapping})) if isinstance(mapping, dict) else None
        notes = [
            "boxes are in the vehicle frame of the project (x forward, y left); the manifest only says 'BEV coordinates'",
            "the saver keeps boxes with a score strictly above confidence_threshold",
        ]
        if not self._manifest:
            notes.append(f"{MANIFEST} is missing: the score limit and the classes are unknown; give --limit score_min=...")
        limits = RunLimits(score_min=float(threshold) if isinstance(threshold, int | float) else None, classes=classes)
        return SourceInfo("project_parquet", VERSION, "project_parquet", limits,
                          {"class_map": dict(sorted(self._class_map.items())), "schema_version": self._manifest.get("schema_version"),
                           "stage": self._manifest.get("stage")}, {}, tuple(notes))

    def recordings(self) -> list[str]:
        return sorted(self._index)

    def issues(self) -> list[tuple[str, str]]:
        extra = []
        if self._unmapped:
            extra.append(("UNMAPPED_CLASS", f"{len(self._unmapped)} class name(s) are not in the class map and keep their own name"))
        if self._dropped:
            extra.append(("NONFINITE_ROWS", f"{self._dropped} box(es) with a missing score or position, or in a frame that "
                                            "frames.parquet does not list, were left out"))
        return [*self._issues, *extra]

    def frames(self, recording_key: str) -> PredictionFrames:
        return self._load(recording_key)[0]

    def boxes(self, recording_key: str) -> PredictionBoxes:
        return self._load(recording_key)[1]

    def _frames(self, recording_key: str) -> PredictionFrames:
        t = self._frames_table.filter(pa.array(self._frame_seq == self._index[recording_key]["sequence"]))
        number = t.column("frame_number").to_numpy(zero_copy_only=False).astype(np.int64)
        time_ns = t.column("frame_id").to_numpy(zero_copy_only=False).astype(np.int64)
        order = np.lexsort((number, time_ns))
        time_ns, number = time_ns[order], number[order]
        first = np.concatenate([[True], np.diff(number) != 0]) if number.size else np.zeros(0, dtype=bool)  # sorted by time; numbers are unique
        return PredictionFrames(time_ns[first], number[first])

    def _rows(self, recording_key: str) -> pa.Table:
        ranges = self._index[recording_key]["ranges"]
        if not ranges:
            return self._file.schema_arrow.empty_table().select([*_PRED_COLUMNS, "class_id"])
        a, b = ranges[0]
        first = int(np.searchsorted(self._group_start, a, side="right")) - 1
        last = int(np.searchsorted(self._group_start, b - 1, side="right")) - 1
        if self._cache is None or self._cache[0] != (first, last):  # the recordings come in file order: one decode per group
            self._cache = ((first, last), self._file.read_row_groups(list(range(first, last + 1)), columns=[*_PRED_COLUMNS, "class_id"]))
        return self._cache[1].slice(a - int(self._group_start[first]), b - a)

    def _load(self, recording_key: str) -> tuple[PredictionFrames, PredictionBoxes]:
        if self._memo is not None and self._memo[0] == recording_key:
            return self._memo[1], self._memo[2]
        frames, boxes = self._frames(recording_key), self._read_boxes(recording_key)
        # frame numbers -> position in the frame list (every box must belong to a listed frame)
        self._memo = (recording_key, frames, boxes)
        return frames, boxes

    def _read_boxes(self, recording_key: str) -> PredictionBoxes:
        t, frames = self._rows(recording_key), self._frames(recording_key)
        n = t.num_rows

        def num(c: str) -> np.ndarray:
            return t.column(c).to_numpy(zero_copy_only=False).astype(np.float64)

        score, x, y, z = num("confidence"), num("x"), num("y"), num("z")
        number = t.column("frame_number").to_numpy(zero_copy_only=False).astype(np.int64)
        pos = np.searchsorted(frames.number, number) if frames.n else np.zeros(n, dtype=np.int64)
        listed = (frames.number[np.minimum(pos, frames.n - 1)] == number) if frames.n else np.zeros(n, dtype=bool)
        keep = np.isfinite(score) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & listed
        if recording_key not in self._counted:
            self._counted.add(recording_key)
            self._dropped += int((~keep).sum())
        source = np.asarray(t.column("class_name").to_pylist(), dtype=object)
        mapped = np.asarray([self._class_map.get(s) or main_class(s) for s in source.tolist()], dtype=object)
        if self._class_map:
            self._unmapped |= {s for s in set(source[keep].tolist()) if s not in self._class_map and main_class(s) == s}
        source = np.asarray([own_name(s) for s in source.tolist()], dtype=object)
        vx, vy = num("vel_x"), num("vel_y")
        return PredictionBoxes(
            frame_index=pos[keep].astype(np.int64), score=score[keep], x_m=x[keep], y_m=y[keep], z_m=z[keep],
            length_m=num("length")[keep], width_m=num("width")[keep], height_m=num("height")[keep],
            yaw_deg=yaw_deg_from_quaternion(num("qx"), num("qy"), num("qz"), num("qw"))[keep],
            vx_m_s=np.where(np.isfinite(vx), vx, np.nan)[keep], vy_m_s=np.where(np.isfinite(vy), vy, np.nan)[keep],
            track_id=t.column("prediction_id").to_numpy(zero_copy_only=False).astype(np.int64)[keep],
            has_track=np.ones(int(keep.sum()), dtype=bool), pred_class=mapped[keep], source_class=source[keep])

    def fingerprint(self, recording_key: str) -> str:
        h = hashlib.sha256(f"{VERSION}|{sorted(self._class_map.items())}".encode())
        f, b = self._load(recording_key)
        for arr in (f.time_ns, f.number, b.frame_index, b.score, b.x_m, b.y_m, b.z_m, b.length_m, b.width_m, b.height_m,
                    b.yaw_deg, b.vx_m_s, b.vy_m_s, b.track_id):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update("|".join(b.source_class.tolist()).encode())
        return h.hexdigest()[:32]


def _factory(data: str, params: Params) -> ProjectParquetReader:
    return ProjectParquetReader(data, parse_class_map(params.class_map))


READER = PredictionReaderSpec(
    name="project_parquet",
    version=VERSION,
    description="Folder written by the project's prediction saver (predictions, frames, manifest); classes by a class map.",
    factory=_factory,
    params=Params,
)
