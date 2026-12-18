"""Prediction exchange format ``gtbench.predictions`` (JSONL): read, validate, write.

Line 1 is the header, then one line per frame. Boxes use the bundle convention (schemas/README.md): ego frame of the
current frame, x forward, y left, z up, metres; yaw about +z in radians; ``center`` is the geometric centre; ``size``
is [length, width, height]. Classes are names, never indices. Unknown extra fields are ignored (minor versions only
add optional fields). The same box validator is used for bundle detections, so both inputs behave identically.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..evidence.domain import canonical_json
from . import FORMAT_VERSION, BenchError

SCHEMA = "gtbench.predictions"
EGO_FRAME = "ego_current"
PRODUCER_KEYS = ("repo", "commit", "checkpoint_sha256", "env_digest")
MAX_LINE_CHARS = 8 * 1024 * 1024   # a frame of 300 detections is below 100 kB; the file is untrusted input

FrameKey = tuple[str, int]


@dataclass(frozen=True)
class Detection:
    """One predicted box. Units: metres, radians, m/s; score in [0, 1]."""

    cls_name: str
    score: float
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float
    velocity: tuple[float, float] | None = None
    track_id: int | None = None

    def sort_key(self) -> tuple:
        """Canonical order inside a frame: descending score, then content, so input order never matters."""
        return (-self.score, self.cls_name, self.center, self.size, self.yaw, self.velocity or ())

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cls_name": self.cls_name, "score": self.score, "center": list(self.center),
                               "size": list(self.size), "yaw": self.yaw}
        if self.velocity is not None:
            out["velocity"] = list(self.velocity)
        if self.track_id is not None:
            out["track_id"] = self.track_id
        return out


@dataclass(frozen=True)
class PredictionFrame:
    seq_id: str
    index: int
    timestamp_ns: int | None
    detections: tuple[Detection, ...]

    @property
    def key(self) -> FrameKey:
        return (self.seq_id, self.index)


@dataclass(frozen=True)
class Predictions:
    header: dict[str, Any]
    frames: dict[FrameKey, PredictionFrame]


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchError(f"{where}: expected a number, got {value!r}")
    try:
        out = float(value)
    except OverflowError:
        raise BenchError(f"{where}: number too large") from None
    if not math.isfinite(out):
        raise BenchError(f"{where}: non-finite value {value!r}")
    return out


def _vector(value: Any, n: int, where: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise BenchError(f"{where}: expected {n} numbers, got {value!r}")
    return tuple(_number(v, f"{where}[{i}]") for i, v in enumerate(value))


def parse_detection(obj: Any, where: str) -> Detection:
    """Validate one detection object (class membership is checked separately, against the contract)."""
    if not isinstance(obj, Mapping):
        raise BenchError(f"{where}: expected an object")
    missing = [k for k in ("cls_name", "score", "center", "size", "yaw") if k not in obj]
    if missing:
        raise BenchError(f"{where}: missing {', '.join(missing)}")
    cls_name = obj["cls_name"]
    if not isinstance(cls_name, str) or not cls_name:
        raise BenchError(f"{where}.cls_name: expected a non-empty string")
    score = _number(obj["score"], f"{where}.score")
    if not 0.0 <= score <= 1.0:
        raise BenchError(f"{where}.score: {score} outside [0, 1]")
    c = _vector(obj["center"], 3, f"{where}.center")
    s = _vector(obj["size"], 3, f"{where}.size")
    if min(s) <= 0.0:
        raise BenchError(f"{where}.size: every extent must be > 0, got {list(s)}")
    velocity = None
    if obj.get("velocity") is not None:
        v = _vector(obj["velocity"], 2, f"{where}.velocity")
        velocity = (v[0], v[1])
    track_id = obj.get("track_id")
    if track_id is not None and (isinstance(track_id, bool) or not isinstance(track_id, int)):
        raise BenchError(f"{where}.track_id: expected an integer")
    return Detection(cls_name, score, (c[0], c[1], c[2]), (s[0], s[1], s[2]), _number(obj["yaw"], f"{where}.yaw"),
                     velocity, track_id)


def parse_header(obj: Any, where: str = "header") -> dict[str, Any]:
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA:
        raise BenchError(f"{where}: not a {SCHEMA} header")
    version = obj.get("version")
    if not isinstance(version, str) or version.split(".")[0] != FORMAT_VERSION.split(".")[0]:
        raise BenchError(f"{where}.version: {version!r} is not supported (reader is {FORMAT_VERSION})")
    for key in ("model_id", "contract"):
        if not isinstance(obj.get(key), str) or not obj[key]:
            raise BenchError(f"{where}.{key}: expected a non-empty string")
    if obj.get("frame") != EGO_FRAME:
        raise BenchError(f"{where}.frame: expected {EGO_FRAME!r}, got {obj.get('frame')!r}")
    producer = obj.get("producer")
    if not isinstance(producer, dict) or any(k not in producer for k in PRODUCER_KEYS):
        raise BenchError(f"{where}.producer: expected an object with {', '.join(PRODUCER_KEYS)} (null if unknown)")
    return obj


def make_header(model_id: str, contract: str, producer: Mapping[str, Any] | None = None) -> dict[str, Any]:
    given = dict(producer or {})
    return {"schema": SCHEMA, "version": FORMAT_VERSION, "model_id": model_id, "contract": contract,
            "frame": EGO_FRAME, "producer": {k: given.get(k) for k in PRODUCER_KEYS}}


def _parse_frame(obj: Any, where: str) -> PredictionFrame:
    if not isinstance(obj, dict):
        raise BenchError(f"{where}: expected an object")
    seq, index, ts, dets = obj.get("seq_id"), obj.get("index"), obj.get("timestamp_ns"), obj.get("detections")
    if not isinstance(seq, str) or not seq:
        raise BenchError(f"{where}.seq_id: expected a non-empty string")
    if isinstance(index, bool) or not isinstance(index, int):
        raise BenchError(f"{where}.index: expected an integer")
    if ts is not None and (isinstance(ts, bool) or not isinstance(ts, int)):
        raise BenchError(f"{where}.timestamp_ns: expected an integer")
    if not isinstance(dets, list):
        raise BenchError(f"{where}.detections: expected a list")
    return PredictionFrame(seq, index, ts,
                           tuple(parse_detection(d, f"{where}.detections[{i}]") for i, d in enumerate(dets)))


def read_predictions(path: str | os.PathLike[str]) -> Predictions:
    """Read and validate a predictions file on its own (see `check_against` for the contract-dependent rules)."""
    header: dict[str, Any] | None = None
    frames: dict[FrameKey, PredictionFrame] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            number = 0
            while line := fh.readline(MAX_LINE_CHARS + 1):
                number += 1
                where = f"{os.path.basename(path)}:{number}"
                if len(line) > MAX_LINE_CHARS:
                    raise BenchError(f"{where}: line longer than {MAX_LINE_CHARS} characters")
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except (ValueError, RecursionError) as e:   # also oversized integers and absurd nesting
                    raise BenchError(f"{where}: invalid JSON: {e}") from e
                if header is None:
                    header = parse_header(obj, where)
                    continue
                frame = _parse_frame(obj, where)
                if frame.key in frames:
                    raise BenchError(f"{where}: duplicate frame {frame.seq_id}/{frame.index}")
                frames[frame.key] = frame
    except (OSError, UnicodeDecodeError) as e:
        raise BenchError(f"cannot read predictions {os.fspath(path)!r}: {e}") from e
    if header is None:
        raise BenchError(f"{os.fspath(path)!r}: empty file (no header)")
    return Predictions(header, frames)


def check_against(predictions: Predictions, timestamps: Mapping[FrameKey, int | None], classes: Iterable[str],
                  allow_partial: bool = False) -> list[FrameKey]:
    """Check predictions against the contract's frames and classes. Returns the missing frames.

    `timestamps` is {(seq_id, index): timestamp_ns} of the GT. Raises BenchError for an unknown class, a frame that
    is not in the contract, a different timestamp, or (without `allow_partial`) a missing frame.
    """
    known = set(classes)
    for key, frame in predictions.frames.items():
        name = f"{frame.seq_id}/{frame.index}"
        if key not in timestamps:
            raise BenchError(f"frame {name} is not in the contract")
        if frame.timestamp_ns != timestamps[key]:
            raise BenchError(f"frame {name}: timestamp_ns {frame.timestamp_ns} differs from GT {timestamps[key]}")
        unknown = sorted({d.cls_name for d in frame.detections} - known)
        if unknown:
            raise BenchError(f"frame {name}: unknown class {', '.join(unknown)} (known: {', '.join(sorted(known))})")
    missing = sorted(set(timestamps) - set(predictions.frames))
    if missing and not allow_partial:
        raise BenchError(f"{len(missing)} frame(s) have no predictions line, first {missing[0][0]}/{missing[0][1]} "
                         "(an empty detections list is a valid line; --allow-partial evaluates without them)")
    return missing


def write_predictions(path: str | os.PathLike[str], header: Mapping[str, Any],
                      frames: Iterable[PredictionFrame]) -> None:
    """Write a predictions file atomically (frames in (seq_id, index) order)."""
    parse_header(dict(header))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(part, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical_json(dict(header)) + "\n")
        for f in sorted(frames, key=lambda x: x.key):
            fh.write(canonical_json({"seq_id": f.seq_id, "index": f.index, "timestamp_ns": f.timestamp_ns,
                                     "detections": [d.to_json() for d in f.detections]}) + "\n")
    os.replace(part, target)
